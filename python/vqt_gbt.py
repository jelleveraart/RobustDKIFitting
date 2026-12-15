# Derived from RobustDKIFitting.m, Copyright (c) 2021 New York University.
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at http://mozilla.org/MPL/2.0/
"""vqt_gbt.py - gradient-boosted trees for the VQT MK prior (drop-in replacement for RidgeCV)."""
import numpy as np

DEFAULT_GRID = (dict(learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=100), dict(learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=50), dict(learning_rate=0.05, max_leaf_nodes=63, min_samples_leaf=20))


class GBTCV:
    """HistGradientBoostingRegressor; tree size and number of iterations chosen by (spatial block) K-fold CV.
    Same interface as RidgeCV: fit(X, y, groups), predict(X), extrapolation_mask(X), degree_, lambda_, cv_rmse_."""

    def __init__(self, grid=None, n_folds=5, max_iter=500, loss='squared_error', l2_regularization=1.0, one_se=True, max_cv_samples=100000, seed=0):
        self.grid = tuple(DEFAULT_GRID if grid is None else grid)
        self.n_folds, self.max_iter, self.loss = n_folds, max_iter, loss
        self.l2, self.one_se = l2_regularization, one_se
        self.max_cv_samples, self.seed = max_cv_samples, seed

    def _make(self, cfg, n_iter):
        from sklearn.ensemble import HistGradientBoostingRegressor
        return HistGradientBoostingRegressor(loss=self.loss, max_iter=int(n_iter), early_stopping=False, l2_regularization=self.l2, random_state=self.seed, **cfg)

    def fit(self, X, y, groups=None):
        X, y = np.asarray(X, float), np.asarray(y, float)
        ok = np.isfinite(y) & np.any(np.isfinite(X), 1)
        X, y = X[ok], y[ok]
        g = None if groups is None else np.asarray(groups)[ok]
        self.range_ = np.nanpercentile(X, [0.5, 99.5], axis=0)
        rng = np.random.default_rng(self.seed)
        sub = rng.permutation(len(y))[:self.max_cv_samples]
        if g is None or np.unique(g[sub]).size < 2 * self.n_folds:
            folds = np.arange(len(sub)) % self.n_folds
        else:
            ug, inv = np.unique(g[sub], return_inverse=True)
            folds = (rng.permutation(ug.size) % self.n_folds)[np.ravel(inv)]
        Xs, ys = X[sub], y[sub]
        errs = np.full((len(self.grid), self.n_folds, self.max_iter), np.nan)
        for ci, cfg in enumerate(self.grid):
            for k in range(self.n_folds):
                tr, te = folds != k, folds == k
                m = self._make(cfg, self.max_iter).fit(Xs[tr], ys[tr])
                for it, p in enumerate(m.staged_predict(Xs[te])):
                    errs[ci, k, it] = np.mean((p - ys[te])**2)
        mean = np.nanmean(errs, 1)
        se = np.nanstd(errs, 1, ddof=1) / np.sqrt(self.n_folds)
        ci, it = np.unravel_index(np.nanargmin(mean), mean.shape)
        if self.one_se:
            thr = mean[ci, it] + se[ci, it]
            it = int(np.flatnonzero(mean[ci] <= thr)[0])
        self.config_, self.n_iter_ = dict(self.grid[ci]), int(it) + 1
        self.cv_mse_, self.cv_rmse_ = mean, float(np.sqrt(mean[ci, it]))
        self.model_ = self._make(self.config_, self.n_iter_).fit(X, y)
        self.degree_ = f"gbt(leaves={self.config_.get('max_leaf_nodes')}, iter={self.n_iter_})"
        self.lambda_ = float(self.config_.get('learning_rate', 0.1))
        return self

    def predict(self, X):
        X = np.asarray(X, float)
        out = np.full(len(X), np.nan)
        ok = np.any(np.isfinite(X), 1)
        if ok.any():
            out[ok] = self.model_.predict(X[ok])
        return out

    def extrapolation_mask(self, X):
        """True where any feature is outside the 0.5-99.5 % training range."""
        X = np.asarray(X, float)
        lo, hi = self.range_
        return np.any((X < lo) | (X > hi), axis=1) | ~np.all(np.isfinite(X), 1)
