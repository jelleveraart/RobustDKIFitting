# Derived from RobustDKIFitting.m, Copyright (c) 2021 New York University.
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at http://mozilla.org/MPL/2.0/
"""vqt_regression.py - per-shell rotation invariants + cross-validated ridge (with spatial block CV)."""
import numpy as np
from itertools import combinations_with_replacement
from math import factorial
from scipy.special import lpmv

EPS = np.finfo(float).eps


def n_sh_coeffs(lmax):
    return (lmax + 1) * (lmax + 2) // 2


def real_sh_basis(dirs, lmax):
    """Orthonormal real even-order SH basis. Returns (Y (n, ncoef), l per column)."""
    x, y, z = dirs.T
    theta = np.arccos(np.clip(z, -1, 1))
    phi = np.arctan2(y, x)
    cols, ls = [], []
    for l in range(0, lmax + 1, 2):
        for m in range(-l, l + 1):
            am = abs(m)
            N = np.sqrt((2 * l + 1) / (4 * np.pi) * factorial(l - am) / factorial(l + am))
            P = lpmv(am, l, np.cos(theta))
            if m == 0:
                Y = N * P
            elif m > 0:
                Y = np.sqrt(2) * N * P * np.cos(m * phi)
            else:
                Y = np.sqrt(2) * N * P * np.sin(am * phi)
            cols.append(Y)
            ls.append(l)
    return np.column_stack(cols), np.array(ls)


def shell_rotation_invariants(y, grad, lmax_cap=4, lam=0.006, b0_tol=None, min_dirs=15, norm='s0', p0_min_dirs=1):
    """Per-shell SH power invariants.
    norm='s0': P0/S0 for every shell b > 0 with >= p0_min_dirs directions; P2/S0 and P4/S0 for shells with >= min_dirs directions.
    norm='p0': previous behaviour, P2/P0 and P4/P0 for shells with >= min_dirs directions."""
    bval, g = grad[:, 3], grad[:, :3]
    b0_tol = 0.05 * bval.max() if b0_tol is None else b0_tol
    b0m = bval <= b0_tol
    if norm == 's0' and not b0m.any():
        raise ValueError("norm='s0' needs b = 0 volumes")
    s0 = np.maximum(y[b0m].mean(0), EPS) if b0m.any() else None
    feats, names = [], []
    for b in np.unique(bval[~b0m]):
        idx = bval == b
        nd = int(idx.sum())
        lmax = 0
        if nd >= min_dirs:
            lmax = max([l for l in range(2, lmax_cap + 1, 2) if n_sh_coeffs(l) <= nd], default=0)
        if norm != 's0' and lmax == 0:
            continue
        if norm == 's0' and lmax == 0 and nd < p0_min_dirs:
            continue
        Y, ls = real_sh_basis(g[idx], lmax)
        Lb = np.diag((ls * (ls + 1.0))**2)
        c = np.linalg.solve(Y.T @ Y + lam * Lb, Y.T) @ y[idx]
        p0 = np.abs(c[ls == 0][0])
        if norm == 's0' and nd >= p0_min_dirs:
            feats.append(p0 / s0)
            names.append(f'P0/S0_b{b:g}')
        for l in range(2, lmax + 1, 2):
            pl = np.linalg.norm(c[ls == l], axis=0)
            feats.append(pl / s0 if norm == 's0' else pl / (p0 + EPS))
            names.append(f'P{l}/S0_b{b:g}' if norm == 's0' else f'P{l}/P0_b{b:g}')
    F = np.column_stack(feats) if feats else np.empty((y.shape[1], 0))
    return F, names


def poly_features(Z, degree):
    """All monomials of degree 1..degree (no constant column)."""
    cols = [np.prod(Z[:, list(c)], axis=1) for d in range(1, degree + 1) for c in combinations_with_replacement(range(Z.shape[1]), d)]
    return np.column_stack(cols)


class RidgeCV:
    """Polynomial ridge regression; degree and lambda chosen by K-fold CV (one-SE rule).
    Penalty = lambda * n_train * ||coef||^2. groups: block ids for spatial CV."""

    def __init__(self, lambdas=None, degrees=(1, 2, 3), n_folds=5, one_se=True, max_cv_samples=50000, seed=0):
        self.lambdas = np.sort(np.asarray(np.logspace(-8, 1, 19) if lambdas is None else lambdas, float))
        self.degrees = tuple(sorted(degrees))
        self.n_folds, self.one_se = n_folds, one_se
        self.max_cv_samples, self.seed = max_cv_samples, seed

    def fit(self, X, y, groups=None):
        X, y = np.asarray(X, float), np.asarray(y, float)
        ok = np.all(np.isfinite(X), 1) & np.isfinite(y)
        X, y = X[ok], y[ok]
        g = None if groups is None else np.asarray(groups)[ok]
        self.mu_, self.sd_ = X.mean(0), X.std(0)
        self.sd_[self.sd_ == 0] = 1.0
        self.range_ = np.percentile(X, [0.5, 99.5], axis=0)
        Z = (X - self.mu_) / self.sd_
        rng = np.random.default_rng(self.seed)
        sub = rng.permutation(len(y))[:self.max_cv_samples]
        if g is None or np.unique(g[sub]).size < 2 * self.n_folds:
            folds = np.arange(len(sub)) % self.n_folds
        else:
            ug, inv = np.unique(g[sub], return_inverse=True)
            folds = (rng.permutation(ug.size) % self.n_folds)[np.ravel(inv)]
        errs = np.zeros((len(self.degrees), len(self.lambdas), self.n_folds))
        for di, deg in enumerate(self.degrees):
            Phi, ys = poly_features(Z[sub], deg), y[sub]
            for k in range(self.n_folds):
                tr, te = folds != k, folds == k
                pm, ym = Phi[tr].mean(0), ys[tr].mean()
                U, s, Vt = np.linalg.svd(Phi[tr] - pm, full_matrices=False)
                Uy = U.T @ (ys[tr] - ym)
                AV = (Phi[te] - pm) @ Vt.T
                for li, lam in enumerate(self.lambdas):
                    pred = AV @ (s / (s**2 + lam * tr.sum()) * Uy) + ym
                    errs[di, li, k] = np.mean((pred - ys[te])**2)
        mean = errs.mean(2)
        se = errs.std(2, ddof=1) / np.sqrt(self.n_folds)
        di, li = np.unravel_index(np.argmin(mean), mean.shape)
        if self.one_se:
            thr = mean[di, li] + se[di, li]
            for dj in range(len(self.degrees)):
                cand = np.flatnonzero(mean[dj] <= thr)
                if cand.size:
                    di, li = dj, cand.max()
                    break
        self.degree_, self.lambda_ = self.degrees[di], self.lambdas[li]
        self.cv_mse_, self.cv_rmse_ = mean, np.sqrt(mean[di, li])
        Phi = poly_features(Z, self.degree_)
        pm, ym = Phi.mean(0), y.mean()
        A = Phi - pm
        self.coef_ = np.linalg.solve(A.T @ A + self.lambda_ * len(y) * np.eye(A.shape[1]), A.T @ (y - ym))
        self.intercept_ = ym - pm @ self.coef_
        return self

    def predict(self, X):
        X = np.asarray(X, float)
        out = np.full(len(X), np.nan)
        ok = np.all(np.isfinite(X), 1)
        if ok.any():
            Z = (X[ok] - self.mu_) / self.sd_
            out[ok] = poly_features(Z, self.degree_) @ self.coef_ + self.intercept_
        return out

    def extrapolation_mask(self, X):
        """True where any feature is outside the 0.5-99.5 % training range."""
        X = np.asarray(X, float)
        lo, hi = self.range_
        return np.any((X < lo) | (X > hi), axis=1) | ~np.all(np.isfinite(X), 1)
