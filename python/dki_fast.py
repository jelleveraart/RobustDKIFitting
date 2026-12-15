# Derived from RobustDKIFitting.m, Copyright (c) 2021 New York University.
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at http://mozilla.org/MPL/2.0/
"""dki_fast.py - batched (vectorized) DKI estimators: OLS, WLLS/IRLS, LM-NLS.
WLLS: Veraart et al., NeuroImage 2013 (weights = predicted signal^2)."""
import numpy as np
from dki_core import EPS, w2k, compute_akc, fit_nls, parallel_map

LOG_CLIP = (-50.0, 50.0)


def _scaled(B):
    c = np.linalg.norm(B, axis=0)
    c[c == 0] = 1.0
    return B / c, c


def _outer_rows(Bs):
    """(n, p) -> (n, p*p) row-wise outer products, so A = (w.T @ BB)."""
    return (Bs[:, :, None] * Bs[:, None, :]).reshape(len(Bs), -1)


def _chunks(n, size):
    for s in range(0, n, size):
        yield slice(s, min(s + size, n))


def _solve_batched(A, g, ridge=1e-12):
    """Solve stacked SPD systems A (v,p,p) x = g (v,p) with a tiny relative ridge."""
    p = A.shape[-1]
    tr = np.trace(A, axis1=1, axis2=2) / p
    A = A + (ridge * np.maximum(tr, EPS))[:, None, None] * np.eye(p)
    try:
        return np.linalg.solve(A, g[..., None])[..., 0]
    except np.linalg.LinAlgError:
        return np.einsum('vij,vj->vi', np.linalg.pinv(A), g)


def fit_ols(B, y):
    return np.linalg.lstsq(B, np.log(np.maximum(y, EPS)), rcond=None)[0]


def fit_wlls(B, y, x0=None, n_iter=2, chunk=20000):
    """Weighted linear LS on log-signal, weights w = S_hat^2.
    n_iter=1: classic WLLS (weights from OLS); n_iter>1: IRLS."""
    Bs, c = _scaled(B)
    p, BB = B.shape[1], _outer_rows(Bs)
    logy = np.log(np.maximum(y, EPS))
    x = fit_ols(B, y) if x0 is None else x0.copy()
    for _ in range(n_iter):
        for sl in _chunks(y.shape[1], chunk):
            lw = 2 * np.clip(B @ x[:, sl], *LOG_CLIP)
            w = np.exp(lw - lw.max(0))
            A = (w.T @ BB).reshape(-1, p, p)
            g = (w * logy[:, sl]).T @ Bs
            x[:, sl] = (_solve_batched(A, g) / c).T
    return x


def fit_nls_batched(B, y, x0, max_iter=100, ftol=1e-8, xtol=1e-8, lam0=1e-3, chunk=20000):
    """Levenberg-Marquardt for min ||exp(Bx) - y||^2, vectorized over voxels.
    Same objective as the original lsqnonlin/ObjF fit."""
    Bs, c = _scaled(B)
    p, BB = B.shape[1], _outer_rows(Bs)
    out = x0.copy()
    n_iter = np.zeros(y.shape[1], int)
    for sl in _chunks(y.shape[1], chunk):
        z = x0[:, sl] * c[:, None]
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
            dz = -_solve_batched(A, g).T
            zn = z[:, act] + dz
            Sn = np.exp(np.clip(Bs @ zn, *LOG_CLIP))
            rn = Sn - yc[:, act]
            cn = np.sum(rn**2, 0)
            better = np.isfinite(cn) & (cn < cost[act])
            ib = act[better]
            rel = (cost[ib] - cn[better]) / np.maximum(cost[ib], EPS)
            step = np.linalg.norm(dz[:, better], axis=0) / (np.linalg.norm(z[:, ib], axis=0) + xtol)
            z[:, ib] = zn[:, better]
            S[:, ib] = Sn[:, better]
            r[:, ib] = rn[:, better]
            cost[ib] = cn[better]
            lam[ib] = np.maximum(lam[ib] / 10, 1e-12)
            lam[act[~better]] *= 10
            n_iter[sl.start + act] += 1
            done = np.zeros(act.size, bool)
            done[better] = (rel < ftol) | (step < xtol)
            done |= lam[act] > 1e10
            act = act[~done]
        out[:, sl] = z / c[:, None]
    return out, n_iter


def fit_dki(B, y, method='wlls', n_irls=2, refine='all', dirs=None, chunk=20000, n_jobs=1):
    """
    method : 'ols' | 'wlls' | 'wlls+nls' | 'nls' (original per-voxel scipy fit)
    refine : for 'wlls+nls': 'all', or 'bad' = only voxels with any AKC < 0 after WLLS (needs dirs)
    Returns x (22, nvox), x_ols (22, nvox), info.
    """
    x_ols = fit_ols(B, y)
    info = dict(method=method)
    if method == 'ols':
        return x_ols.copy(), x_ols, info
    if method == 'nls':
        x = np.column_stack(parallel_map(lambda i: fit_nls(B, y[:, i], x_ols[:, i]), range(y.shape[1]), n_jobs))
        return x, x_ols, info
    x = fit_wlls(B, y, x_ols, n_irls, chunk)
    if method == 'wlls':
        return x, x_ols, info
    if method != 'wlls+nls':
        raise ValueError(f"unknown method '{method}'")
    if refine == 'bad':
        if dirs is None:
            raise ValueError("refine='bad' needs dirs")
        sel = np.flatnonzero(np.any(compute_akc(w2k(x[1:]), dirs)[0] < 0, 0))
    else:
        sel = np.arange(y.shape[1])
    if sel.size:
        x[:, sel], nit = fit_nls_batched(B, y[:, sel], x[:, sel], chunk=chunk)
        info.update(refined=sel, nls_iter=nit)
    return x, x_ols, info
