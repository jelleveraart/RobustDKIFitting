# Derived from RobustDKIFitting.m, Copyright (c) 2021 New York University.
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at http://mozilla.org/MPL/2.0/
"""vqt_spatial.py - Step 5 with adaptive neighborhood features."""
import numpy as np
from vqt_regression import RidgeCV
from neighborhood import neighborhood_block


def spatial_groups(mask, block=8):
    """Block id per masked voxel (same order as dwi[mask]) for spatial CV."""
    if not block:
        return None
    c = np.argwhere(mask) // block
    return np.ravel_multi_index(c.T, c.max(0) + 1)


class HybridVQT:
    """Neighborhood model where enough similar donors exist, base model elsewhere."""

    def __init__(self, base, nb=None, min_neff=2.0):
        self.base, self.nb, self.min_neff = base, nb, min_neff

    def usable(self, X_nb):
        return np.all(np.isfinite(X_nb), 1) & (np.expm1(X_nb[:, -1]) >= self.min_neff)

    def predict(self, X, X_nb):
        p = self.base.predict(X)
        if self.nb is not None:
            ok = self.usable(X_nb) & np.all(np.isfinite(X), 1)
            if ok.any():
                p[ok] = self.nb.predict(np.hstack([X[ok], X_nb[ok]]))
        return p

    def extrapolation_mask(self, X, X_nb):
        out = self.base.extrapolation_mask(X)
        if self.nb is not None:
            ok = self.usable(X_nb)
            if ok.any():
                out[ok] = self.nb.extrapolation_mask(np.hstack([X[ok], X_nb[ok]]))
        return out


def spatial_vqt(y, grad, mask, X, mk_nls, iK, train, holdout, accept, bad, base_model, groups=None, nb_kwargs=None, desc_kwargs=None, nb_ridge_kwargs=None, augment=True, min_neff=2.0, seed=0, nb_model='ridge'):
    """All vector inputs are (nvox,) over the mask. Returns dict with hybrid model, features, predictions."""
    rng = np.random.default_rng(seed)
    donor = accept & ~holdout & np.isfinite(mk_nls) & np.isfinite(iK) & (iK >= 0)
    targets = {'mk': np.where(donor, mk_nls, np.nan), 'iK': np.where(donor, iK, np.nan)}
    hole_for = (train | holdout) if augment else np.zeros_like(train)
    X_nb, names, maps = neighborhood_block(y, grad, mask, donor, bad, train, targets, hole_for=hole_for, rng=rng, desc_kwargs=desc_kwargs, **(nb_kwargs or {}))
    model = HybridVQT(base_model, None, min_neff)
    tr_nb = train & model.usable(X_nb)
    if tr_nb.sum() >= 50:
        kw = dict(degrees=(2,))
        kw.update(nb_ridge_kwargs or {})
        from vqt_gbt import GBTCV
        model.nb = (GBTCV() if nb_model == 'gbt' else RidgeCV(**kw)).fit(np.hstack([X, X_nb])[tr_nb], mk_nls[tr_nb], groups=None if groups is None else groups[tr_nb])
    settings = dict(nb_kwargs=nb_kwargs or {}, desc_kwargs=desc_kwargs or {}, augment=augment, min_neff=min_neff, seed=seed)
    return dict(model=model, X_nb=X_nb, names=names, donor=donor, usable=model.usable(X_nb), hole_for=hole_for, nb_radius=maps['nb_radius'][mask], nb_neff=maps['nb_neff'][mask], mk_pred=model.predict(X, X_nb), settings=settings)
