# Derived from RobustDKIFitting.m, Copyright (c) 2021 New York University.
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at http://mozilla.org/MPL/2.0/
"""b0_bounds.py - box constraint on x[0] = ln(S0): the fitted S0 stays within +/- tol of the measured b0."""
import numpy as np
from scipy.optimize import minimize
from dki_core import EPS, w2k, compute_akc, reg_objective, _lincons
from dki_fast import _scaled, _outer_rows, _chunks, _solve_batched, fit_ols, LOG_CLIP


def b0_bounds(y, bval, tol=0.1, sigma2=None, adaptive=True, k_sigma=2.0, max_rel=0.5):
    """Returns (lo, hi) for x[0]: ln(s0*(1-r)) <= x[0] <= ln(s0*(1+r)), with r >= tol per voxel.
    s0 = mean measured b0. adaptive=True widens r where s0 itself is uncertain (k_sigma standard errors),
    using the noise map (sigma2) if given, otherwise the spread of repeated b0 volumes."""
    b0m = bval <= 0.05 * bval.max()
    n0 = int(b0m.sum())
    if n0 == 0:
        raise ValueError("no b = 0 volumes: cannot bound S0")
    s0 = np.maximum(y[b0m].mean(0), EPS)
    r = np.full(s0.shape, float(tol))
    se = None
    if adaptive and sigma2 is not None:
        se = np.sqrt(np.asarray(sigma2, float) / n0)
    elif adaptive and n0 > 2:
        se = y[b0m].std(0, ddof=1) / np.sqrt(n0)
    if se is not None:
        r = np.maximum(r, k_sigma * np.nan_to_num(se) / s0)
    r = np.minimum(r, max_rel)
    return np.log(s0 * (1 - r)), np.log(s0 * (1 + r))


def _fix_x0(A, rhs, v0, idx):
    """Solve A v = rhs with v[0] fixed to v0 for the systems in idx (returns v[1:])."""
    Ar = A[idx][:, 1:, 1:]
    gr = rhs[idx][:, 1:] - A[idx][:, 1:, 0] * v0[:, None]
    return _solve_batched(Ar, gr)


def fit_wlls_bounded(B, y, lo, hi, x0=None, n_iter=2, chunk=20000):
    """Batched WLLS/IRLS with lo <= x[0] <= hi (exact for a single box-bounded parameter)."""
    Bs, c = _scaled(B)
    p, BB = B.shape[1], _outer_rows(Bs)
    logy = np.log(np.maximum(y, EPS))
    x = fit_ols(B, y) if x0 is None else x0.copy()
    x[0] = np.clip(x[0], lo, hi)
    for _ in range(n_iter):
        for sl in _chunks(y.shape[1], chunk):
            lw = 2 * np.clip(B @ x[:, sl], *LOG_CLIP)
            w = np.exp(lw - lw.max(0))
            A = (w.T @ BB).reshape(-1, p, p)
            g = (w * logy[:, sl]).T @ Bs
            z = _solve_batched(A, g)
            zl, zh = lo[sl] * c[0], hi[sl] * c[0]
            out = (z[:, 0] < zl) | (z[:, 0] > zh)
            if out.any():
                z0 = np.clip(z[out, 0], zl[out], zh[out])
                z[out, 1:] = _fix_x0(A, g, z0, out)
                z[out, 0] = z0
            x[:, sl] = (z / c).T
    return x


def fit_nls_bounded(B, y, x0, lo, hi, max_iter=100, ftol=1e-8, xtol=1e-8, lam0=1e-3, chunk=20000):
    """Batched Levenberg-Marquardt for min ||exp(Bx) - y||^2 with lo <= x[0] <= hi.
    If a step would leave the bounds, x[0] is put on the bound and the other parameters are re-solved."""
    Bs, c = _scaled(B)
    p, BB = B.shape[1], _outer_rows(Bs)
    out = x0.copy()
    for sl in _chunks(y.shape[1], chunk):
        zl, zh = lo[sl] * c[0], hi[sl] * c[0]
        z = x0[:, sl] * c[:, None]
        z[0] = np.clip(z[0], zl, zh)
        yc = y[:, sl]
        S = np.exp(np.clip(Bs @ z, *LOG_CLIP))
        r = S - yc
        cost = np.sum(r**2, 0)
        lam = np.full(z.shape[1], lam0)
        act = np.flatnonzero(np.isfinite(cost))
        for _ in range(max_iter):
            if act.size == 0:
                break
            Sa, ra = S[:, act], r[:, act]
            A = ((Sa**2).T @ BB).reshape(-1, p, p)
            g = (Sa * ra).T @ Bs
            d = np.diagonal(A, axis1=1, axis2=2)
            A = A + lam[act, None, None] * (d[:, :, None] * np.eye(p))
            dz = -_solve_batched(A, g)
            z0n = np.clip(z[0, act] + dz[:, 0], zl[act], zh[act])
            cl = z0n != z[0, act] + dz[:, 0]
            if cl.any():
                d0 = z0n[cl] - z[0, act][cl]
                dz[cl, 1:] = _fix_x0(A, -g, d0, cl)
                dz[cl, 0] = d0
            zn = z[:, act] + dz.T
            Sn = np.exp(np.clip(Bs @ zn, *LOG_CLIP))
            rn = Sn - yc[:, act]
            cn = np.sum(rn**2, 0)
            better = np.isfinite(cn) & (cn < cost[act])
            ib = act[better]
            rel = (cost[ib] - cn[better]) / np.maximum(cost[ib], EPS)
            step = np.linalg.norm(dz[better], axis=1) / (np.linalg.norm(z[:, ib], axis=0) + xtol)
            z[:, ib] = zn[:, better]
            S[:, ib] = Sn[:, better]
            r[:, ib] = rn[:, better]
            cost[ib] = cn[better]
            lam[ib] = np.maximum(lam[ib] / 10, 1e-12)
            lam[act[~better]] *= 10
            done = np.zeros(act.size, bool)
            done[better] = (rel < ftol) | (step < xtol)
            done |= lam[act] > 1e10
            act = act[~done]
        out[:, sl] = z / c[:, None]
    return out


def fit_dki_bounded(B, y, lo, hi, method='wlls', n_irls=2, refine='all', dirs=None, chunk=20000, n_jobs=1):
    """Bounded counterpart of dki_fast.fit_dki (methods 'wlls' and 'wlls+nls')."""
    if method not in ('wlls', 'wlls+nls'):
        raise ValueError("b0_scope='all' supports fit_method 'wlls' or 'wlls+nls'")
    x_ols = fit_ols(B, y)
    x = fit_wlls_bounded(B, y, lo, hi, x_ols, n_irls, chunk)
    info = dict(method=method, b0_bounded=True)
    if method == 'wlls+nls':
        sel = np.arange(y.shape[1])
        if refine == 'bad':
            sel = np.flatnonzero(np.any(compute_akc(w2k(x[1:]), dirs)[0] < 0, 0))
        if sel.size:
            x[:, sel] = fit_nls_bounded(B, y[:, sel], x[:, sel], lo[sel], hi[sel], chunk=chunk)
            info.update(refined=sel)
    return x, x_ols, info


def refit_voxel_bounded(B, y, logy, x0_lls, mk_target, Td, Tk, alpha, C, b0_lim, constrained=True, md_target=None, beta=0.0):
    """As dki_core.refit_voxel, with b0_lim = (lo, hi) on x[0] in the constrained-LLS start and the regularized fit."""
    bounds = [tuple(float(v) for v in b0_lim)] + [(None, None)] * (B.shape[1] - 1)
    try:
        x0 = np.array(x0_lls, float)
        x0[0] = np.clip(x0[0], *bounds[0])
        obj = lambda x: (0.5 * np.sum((B @ x - logy)**2), B.T @ (B @ x - logy))
        opt = {'maxiter': 10000, 'ftol': 1e-12}
        start = minimize(obj, x0, jac=True, method='SLSQP', bounds=bounds, constraints=[_lincons(C)], options=opt).x
        args = (B, y, mk_target, Td, Tk, alpha, md_target, beta)
        if constrained:
            res = minimize(reg_objective, start, jac=True, method='SLSQP', args=args, bounds=bounds, constraints=[_lincons(C)], options=opt)
        else:
            res = minimize(reg_objective, start, jac=True, method='L-BFGS-B', args=args, bounds=bounds, options={'maxiter': 10000, 'gtol': 1e-8})
        return start, res.x
    except Exception:
        nan = np.full(B.shape[1], np.nan)
        return nan, nan
