# Derived from RobustDKIFitting.m, Copyright (c) 2021 New York University.
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at http://mozilla.org/MPL/2.0/
"""voxel_alpha.py - voxel-wise regularization weight (Steps 6-8).
alpha_v = alpha * clip[(sig2/sig2_ref) * (tau2_ref/tau2)]
Reduces to the original global alpha when noise and prior uncertainty are uniform."""
import numpy as np
from dki_core import EPS
from vqt_regression import RidgeCV


def _pv_features(X, X_nb=None, usable=None):
    F = [X]
    if X_nb is not None:
        u = np.asarray(usable, bool)
        F += [np.where(u[:, None], X_nb, 0.0), u[:, None].astype(float)]
    return np.hstack(F)


def predict_prior_variance(pv, X, X_nb=None, usable=None, extrap=None, extrap_inflate=4.0):
    if pv['has_nb'] != (X_nb is not None):
        raise ValueError("neighborhood features must match the fitted variance model")
    t = np.exp(np.clip(pv['model'].predict(_pv_features(X, X_nb, usable)), -30, 30))
    t[~np.isfinite(t)] = pv['t_med']
    tau2 = t * pv['scale']
    if extrap is not None:
        tau2[np.asarray(extrap, bool)] *= extrap_inflate
    return tau2


def prior_variance(X, mk_pred, mk_ref, train, X_nb=None, usable=None, extrap=None, extrap_inflate=4.0, groups=None, ridge_kwargs=None):
    """Heteroscedastic variance model for the MK prior.
    Returns tau2 (nvox,), median-calibrated, and pv (reusable model dict)."""
    F = _pv_features(X, X_nb, usable)
    r2 = (mk_pred - mk_ref)**2
    ok = train & np.isfinite(r2) & np.all(np.isfinite(F), 1)
    floor = 0.01 * np.median(r2[ok]) + EPS
    kw = dict(degrees=(1, 2))
    kw.update(ridge_kwargs or {})
    model = RidgeCV(**kw).fit(F[ok], np.log(r2[ok] + floor), groups=None if groups is None else groups[ok])
    t_tr = np.exp(np.clip(model.predict(F[ok]), -30, 30))
    pv = dict(model=model, t_med=np.median(t_tr), scale=np.median(r2[ok]) / np.median(t_tr), has_nb=X_nb is not None)
    return predict_prior_variance(pv, X, X_nb, usable, extrap, extrap_inflate), pv


def voxelwise_alpha(alpha, sig2, sig2_ref, tau2, tau2_ref, clip=(0.1, 10.0)):
    """alpha_v = alpha * clip[(sig2/sig2_ref) * (tau2_ref/tau2)]."""
    with np.errstate(divide='ignore', invalid='ignore'):
        ratio = (sig2 / sig2_ref) * (tau2_ref / tau2)
    ratio = np.where(np.isfinite(ratio), ratio, 1.0)
    return alpha * (np.clip(ratio, *clip) if clip is not None else ratio)
