# Derived from RobustDKIFitting.m, Copyright (c) 2021 New York University.
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at http://mozilla.org/MPL/2.0/
"""sh_mean.py - spherical mean per shell from a (robust) even-order SH fit: mean = c00 / sqrt(4 pi)."""
import numpy as np
from dki_core import EPS
from dki_fast import _outer_rows, _chunks, _solve_batched
from vqt_regression import real_sh_basis, n_sh_coeffs


def shell_lmax(nd, lmax_cap=6, min_dof=3):
    """Largest even l <= lmax_cap with n_coef(l) + min_dof <= nd (0 if none)."""
    return max([l for l in range(0, lmax_cap + 1, 2) if n_sh_coeffs(l) + min_dof <= nd], default=0)


def _irls(Y, ys, Lb, robust, n_huber=2, n_bisq=3, chunk=20000):
    """Batched (robust) regularized LS: per voxel min sum w (y - Y c)^2 + c' Lb c. Returns coef (p, nv), weights (n, nv)."""
    n, p = Y.shape
    YY = _outer_rows(Y)
    nv = ys.shape[1]
    coef = np.zeros((p, nv))
    W = np.ones((n, nv))
    dof_fac = np.sqrt(n / max(n - p, 1))
    iters = ['ls'] + ((['huber'] * n_huber + ['bisquare'] * n_bisq) if robust else [])
    for sl in _chunks(nv, chunk):
        yc = ys[:, sl]
        w = np.ones_like(yc)
        floor = 1e-3 * np.mean(np.abs(yc), 0) + EPS
        c = None
        for kind in iters:
            if kind != 'ls':
                r = yc - Y @ c
                med = np.median(r, 0)
                sc = np.maximum(1.4826 * np.median(np.abs(r - med), 0) * dof_fac, floor)
                u = np.abs(r) / sc
                if kind == 'huber':
                    w = np.minimum(1.0, 1.345 / np.maximum(u, EPS))
                else:
                    w = np.where(u < 4.685, (1 - (u / 4.685)**2)**2, 0.0)
                low = w.sum(0) < p + 1
                w[:, low] = 1.0
            A = (w.T @ YY).reshape(-1, p, p) + Lb[None]
            g = (w * yc).T @ Y
            c = _solve_batched(A, g).T
        coef[:, sl] = c
        W[:, sl] = w
    return coef, W


def spherical_means(y, grad, lmax_cap=6, robust=True, min_dof=3, lam=0.006, b0_tol=None, chunk=20000):
    """Returns s (nshell, nvox) with the lowest b first (as shell_means), bvals, and W (ndwi, nvox) robust weights (1 kept, 0 outlier).
    b = 0: (robust) location. b > 0: SH fit up to the largest even l <= lmax_cap leaving >= min_dof spare measurements.
    Robust down-weighting only where l >= 2 (anisotropy is modelled) or b = 0, so real anisotropy is not treated as outliers."""
    bval, g = grad[:, 3], grad[:, :3]
    b0_tol = 0.05 * bval.max() if b0_tol is None else b0_tol
    bvals = np.unique(bval)
    s = np.zeros((bvals.size, y.shape[1]))
    W = np.ones(y.shape)
    for j, b in enumerate(bvals):
        idx = bval == b
        nd = int(idx.sum())
        if b <= b0_tol:
            Y, ls, scale = np.ones((nd, 1)), np.array([0]), 1.0
            rob = robust and nd >= 3
        else:
            lmax = shell_lmax(nd, lmax_cap, min_dof)
            Y, ls = real_sh_basis(g[idx], lmax)
            scale = 1.0 / np.sqrt(4 * np.pi)
            rob = robust and lmax >= 2
        Lb = lam * np.diag((ls * (ls + 1.0))**2)
        c, w = _irls(Y, y[idx], Lb, rob, chunk=chunk)
        s[j] = c[0] * scale
        W[idx] = w
    return s, bvals, W
