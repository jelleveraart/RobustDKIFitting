# Derived from RobustDKIFitting.m, Copyright (c) 2021 New York University.
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at http://mozilla.org/MPL/2.0/
"""dki_core.py - tensor helpers, DKI metrics and voxel-wise fitters."""
import numpy as np
from itertools import combinations_with_replacement
from math import factorial
from scipy.optimize import least_squares, minimize

EPS = np.finfo(float).eps


def tensor_order(order):
    """Unique index combinations + multiplicities (same order as MATLAB)."""
    ind = np.array(list(combinations_with_replacement(range(3), order)))
    cnt = np.array([factorial(order) / np.prod([factorial(int(np.sum(r == k))) for k in range(3)]) for r in ind])
    return ind, cnt


D_IND, D_CNT = tensor_order(2)
W_IND, W_CNT = tensor_order(4)


def tensor_basis(dirs, ind, cnt):
    """dirs (..., 3) -> (..., len(ind)); works batched."""
    return cnt * np.prod(dirs[..., ind], axis=-1)


def bmatrix(grad):
    g, b = grad[:, :3], grad[:, 3:4]
    return np.hstack([np.ones_like(b), -b * tensor_basis(g, D_IND, D_CNT), b**2 / 6 * tensor_basis(g, W_IND, W_CNT)])


def w2k(p):
    """(21, nvox) [D; MD^2*W] -> [D; W]."""
    out = p.copy()
    md = p[[0, 3, 5]].mean(axis=0)
    out[6:] = p[6:] / md**2
    return out


def compute_akc(dt, dirs):
    Td = tensor_basis(dirs, D_IND, D_CNT)
    Tk = tensor_basis(dirs, W_IND, W_CNT)
    adc = Td @ dt[:6]
    md = dt[[0, 3, 5]].mean(axis=0)
    akc = (Tk @ dt[6:21]) * md**2 / adc**2
    return akc, Td, Tk


def _dir_k(n, D, W, md):
    """Directional kurtosis for directions n (nvox, k, 3)."""
    adc = np.einsum('vkj,jv->vk', tensor_basis(n, D_IND, D_CNT), D)
    w = np.einsum('vkj,jv->vk', tensor_basis(n, W_IND, W_CNT), W)
    return md[:, None]**2 * w / adc**2


def dki_metrics(dt, dirs, n_perp=10):
    """MD, FA, MK, AK, RK from dt (21, nvox) in [D; W] form."""
    D, W = dt[:6], dt[6:21]
    nvox = dt.shape[1]
    md = D[[0, 3, 5]].mean(axis=0)
    akc, _, _ = compute_akc(dt, dirs)
    T = np.empty((nvox, 3, 3))
    T[:, 0, 0], T[:, 0, 1], T[:, 0, 2] = D[0], D[1], D[2]
    T[:, 1, 1], T[:, 1, 2], T[:, 2, 2] = D[3], D[4], D[5]
    T[:, 1, 0], T[:, 2, 0], T[:, 2, 1] = D[1], D[2], D[4]
    ok = np.all(np.isfinite(T), axis=(1, 2))
    ev = np.full((nvox, 3), np.nan)
    vec = np.full((nvox, 3, 3), np.nan)
    if ok.any():
        ev[ok], vec[ok] = np.linalg.eigh(T[ok])
    with np.errstate(invalid='ignore', divide='ignore'):
        fa = np.sqrt(1.5 * np.sum((ev - md[:, None])**2, 1) / np.sum(ev**2, 1))
        e1, e2, e3 = vec[:, :, 2], vec[:, :, 1], vec[:, :, 0]
        ak = _dir_k(e1[:, None, :], D, W, md)[:, 0]
        th = np.linspace(0, np.pi, n_perp, endpoint=False)
        perp = np.cos(th)[None, :, None] * e2[:, None, :] + np.sin(th)[None, :, None] * e3[:, None, :]
        rk = _dir_k(perp, D, W, md).mean(axis=1)
    return dict(md=md, fa=fa, mk=akc.mean(axis=0), ak=ak, rk=rk, akc=akc)


def fibonacci_sphere(n, hemisphere=False):
    m = 2 * n if hemisphere else n
    i = np.arange(m) + 0.5
    z = 1 - 2 * i / m
    phi = np.pi * (1 + 5**0.5) * i
    r = np.sqrt(1 - z**2)
    d = np.column_stack([r * np.cos(phi), r * np.sin(phi), z])
    return d[d[:, 2] > 0] if hemisphere else d


def constraint_matrix(dirs):
    """C @ x >= 0  <=>  MD^2 * W(n) >= 0 in each direction."""
    return np.hstack([np.zeros((len(dirs), 7)), tensor_basis(dirs, W_IND, W_CNT)])


def fit_nls(B, y, x0):
    fun = lambda x: np.exp(B @ x) - y
    jac = lambda x: np.exp(B @ x)[:, None] * B
    return least_squares(fun, x0, jac=jac, method='trf', ftol=1e-8, xtol=1e-8, max_nfev=10000).x


def reg_objective(x, B, y, mk_target, Td, Tk, alpha, md_target=None, beta=0.0):
    """Data fidelity + alpha*(mk_target - mean AKC)^2, analytic gradient."""
    S = np.exp(np.clip(B @ x, -50, 50))
    r = y - S
    n = y.size
    E1 = r @ r / n
    J1 = (-2 * r * S) @ B / n
    g = Td @ x[1:7]
    f = Tk @ x[7:22]
    nd = g.size
    mw = np.mean(f / g**2)
    dmw = np.concatenate([[0.0], (-2 * f / g**3) @ Td / nd, (1 / g**2) @ Tk / nd])
    E2 = (mk_target - mw)**2
    J2 = -2 * (mk_target - mw) * dmw
    E, J = E1 + alpha * E2, J1 + alpha * J2
    if beta and md_target is not None and np.isfinite(md_target):
        md = (x[1] + x[4] + x[6]) / 3
        J3 = np.zeros_like(J)
        J3[[1, 4, 6]] = -2 * (md_target - md) / 3
        E, J = E + beta * (md_target - md)**2, J + beta * J3
    return E, J


def _lincons(C):
    return {'type': 'ineq', 'fun': lambda x: C @ x, 'jac': lambda x: C}


def constrained_lls(B, logy, C, x0):
    obj = lambda x: (0.5 * np.sum((B @ x - logy)**2), B.T @ (B @ x - logy))
    return minimize(obj, x0, jac=True, method='SLSQP', constraints=[_lincons(C)], options={'maxiter': 10000, 'ftol': 1e-12}).x


def refit_voxel(B, y, logy, x0_lls, mk_target, Td, Tk, alpha, C, constrained=True, md_target=None, beta=0.0):
    """Constrained-LLS start, then regularized fit. Returns (start, x)."""
    try:
        start = constrained_lls(B, logy, C, x0_lls)
        args = (B, y, mk_target, Td, Tk, alpha, md_target, beta)
        if constrained:
            res = minimize(reg_objective, start, jac=True, method='SLSQP', args=args, constraints=[_lincons(C)], options={'maxiter': 10000, 'ftol': 1e-12})
        else:
            res = minimize(reg_objective, start, jac=True, method='BFGS', args=args, options={'maxiter': 10000, 'gtol': 1e-8})
        return start, res.x
    except Exception:
        nan = np.full(B.shape[1], np.nan)
        return nan, nan


def parallel_map(f, items, n_jobs=1):
    items = list(items)
    if n_jobs == 1:
        return [f(i) for i in items]
    from joblib import Parallel, delayed
    return Parallel(n_jobs=n_jobs)(delayed(f)(i) for i in items)
