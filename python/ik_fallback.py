# Derived from RobustDKIFitting.m, Copyright (c) 2021 New York University.
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at http://mozilla.org/MPL/2.0/
"""ik_fallback.py - adaptive, donor-only powder-kurtosis fallback (Step 4)."""
import numpy as np
from dki_core import EPS
from neighborhood import robust_descriptors, standardize, adaptive_neighborhood_features, _vol

IK_OWN, IK_ADAPTIVE, IK_GAUSSIAN, IK_UNRESOLVED = 0, 1, 2, 3


def _good(v):
    return np.isfinite(v) & (v >= 0)


def adaptive_ik_fallback(y, grad, mask, s, bvals, iK, powder_fn, smooth_fn=None, nb_kwargs=None, desc_kwargs=None, min_neff=2.0, exclude=None):
    """y (ndwi, nvox) signals; s (nshell, nvox) shell means, lowest b first.
    powder_fn: f(s, bvals) -> iK. smooth_fn: f(s) -> smoothed s (Gaussian fallback; None = skip).
    exclude: (nvox,) bool, voxels that may not act as donors.
    Returns iK (nvox,), code (nvox,) int8: 0 own, 1 adaptive, 2 Gaussian, 3 unresolved."""
    iK = iK.copy()
    code = np.full(iK.size, IK_OWN, np.int8)
    need = ~_good(iK)
    if not need.any():
        return iK, code
    donor = ~need if exclude is None else (~need & ~np.asarray(exclude, bool))
    desc, _ = robust_descriptors(y, grad, **(desc_kwargs or {}))
    Z = _vol(standardize(desc, donor & np.all(np.isfinite(desc), 1)), mask)
    ratio = s / np.maximum(s[:1], EPS)
    targets = {f'r{j}': _vol(np.where(donor, ratio[j], np.nan), mask) for j in range(1, len(bvals))}
    maps = adaptive_neighborhood_features(Z, mask, _vol(donor, mask), targets, **(nb_kwargs or {}))
    R = np.vstack([np.ones(iK.size)] + [maps[f'nb_r{j}'][mask] for j in range(1, len(bvals))])
    use = need & (maps['nb_neff'][mask] >= min_neff) & np.all(np.isfinite(R), 0)
    if use.any():
        iK[use] = powder_fn(s[0, use] * R[:, use], bvals)
        code[use] = IK_ADAPTIVE
    rest = need & ~_good(iK)
    if smooth_fn is not None and rest.any():
        iK[rest] = powder_fn(smooth_fn(s)[:, rest], bvals)
        code[rest] = IK_GAUSSIAN
    code[need & ~_good(iK)] = IK_UNRESOLVED
    return iK, code
