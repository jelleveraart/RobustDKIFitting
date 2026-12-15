# Derived from RobustDKIFitting.m, Copyright (c) 2021 New York University.
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at http://mozilla.org/MPL/2.0/
"""neighborhood.py - adaptive, similarity-gated neighborhood features."""
import numpy as np
from scipy.ndimage import uniform_filter, distance_transform_cdt
from dki_core import EPS, tensor_basis, D_IND, D_CNT


def robust_descriptors(y, grad, b_dti='all', max_b=None, dti_kurt_term=True):
    """Descriptors that stay reliable where DKI fails. y: (ndwi, nvox). Returns (nvox, nd), names.
    max_b: only use shells <= max_b for powder ADCs (e.g. exclude the highest shell)."""
    bval = grad[:, 3]
    b0m = bval <= 0.05 * bval.max()
    s0 = np.maximum(y[b0m].mean(0), EPS)
    shells = np.unique(bval[~b0m])
    max_b = shells.max() if max_b is None else max_b
    cols, names = [], []
    for b in shells[shells <= max_b * (1 + 1e-6)]:
        sb = np.maximum(y[bval == b].mean(0), EPS)
        cols.append(-np.log(sb / s0) / b)
        names.append(f'pADC_b{b:g}')
    b_dti = bval.max() if (b_dti is None or b_dti == 'all') else b_dti
    sel = bval <= b_dti * (1 + 1e-6)
    colsA = [np.ones(sel.sum()), -bval[sel, None] * tensor_basis(grad[sel, :3], D_IND, D_CNT)]
    if dti_kurt_term and np.unique(bval[sel & ~b0m]).size >= 2:
        colsA.append(bval[sel, None]**2 / 6)
    A = np.column_stack(colsA)
    d = np.linalg.lstsq(A, np.log(np.maximum(y[sel], EPS)), rcond=None)[0][1:7]
    T = np.stack([d[0], d[1], d[2], d[1], d[3], d[4], d[2], d[4], d[5]], -1)
    ev = np.linalg.eigvalsh(np.nan_to_num(T.reshape(-1, 3, 3)))
    md = ev.mean(1)
    fa = np.sqrt(1.5 * np.sum((ev - md[:, None])**2, 1) / np.maximum(np.sum(ev**2, 1), EPS))
    cols += [md, fa]
    names += ['dti_MD', 'dti_FA']
    return np.column_stack(cols), names


def standardize(Dsc, ref):
    """Robust z-score using reference (donor) voxels."""
    med = np.nanmedian(Dsc[ref], 0)
    mad = 1.4826 * np.nanmedian(np.abs(Dsc[ref] - med), 0)
    return (Dsc - med) / np.maximum(mad, EPS)


def _vol(v, mask, fill=np.nan):
    v = np.asarray(v)
    is_bool = v.dtype == bool
    out = np.full(mask.shape + v.shape[1:], False if is_bool else fill, dtype=bool if is_bool else float)
    out[mask] = v
    return out


def _shift(vol, o, fill):
    """out[v] = vol[v + o]; outside the FOV -> fill."""
    out = np.full_like(vol, fill)
    src = tuple(slice(max(oi, 0), vol.shape[a] + min(oi, 0)) for a, oi in enumerate(o))
    dst = tuple(slice(max(-oi, 0), vol.shape[a] + min(-oi, 0)) for a, oi in enumerate(o))
    out[dst] = vol[src]
    return out


def offsets_by_shell(r_max):
    r = np.arange(-r_max, r_max + 1)
    offs = np.stack(np.meshgrid(r, r, r, indexing='ij'), -1).reshape(-1, 3)
    offs = offs[np.any(offs != 0, 1)]
    cheb = np.abs(offs).max(1)
    return [offs[cheb == k] for k in range(1, r_max + 1)]


def adaptive_neighborhood_features(desc, mask, donor, targets, hole=None, r_max=3, k_min=6, patch_radius=1, h=1.0, w_min=0.05, sigma_s=None, min_pairs=3):
    """desc (X,Y,Z,nd) standardized descriptors; mask, donor (X,Y,Z) bool; targets {name: (X,Y,Z)}.
    hole: donors with Chebyshev distance <= hole are ignored (cluster dropout).
    Radius grows 1..r_max until n_eff >= k_min; candidates with similarity < w_min are rejected.
    Returns {nb_<t>, nb_<t>_sd, nb_neff, nb_radius} as (X,Y,Z) maps."""
    shape, nd = mask.shape, desc.shape[-1]
    dvalid = mask & np.all(np.isfinite(desc), -1)
    dz = np.where(dvalid[..., None], desc, 0.0)
    hole = np.zeros(shape, int) if hole is None else hole
    sigma_s = float(r_max) if sigma_s is None else sigma_s
    psize = 2 * patch_radius + 1
    tz = {n: np.where(donor & np.isfinite(t), t, 0.0) for n, t in targets.items()}
    sw, sw2 = np.zeros(shape), np.zeros(shape)
    acc = {n: np.zeros(shape) for n in targets}
    acc2 = {n: np.zeros(shape) for n in targets}
    active, radius = mask.copy(), np.full(shape, np.nan)
    for r, offs in enumerate(offsets_by_shell(r_max), start=1):
        for o in offs:
            both = (dvalid & _shift(dvalid, o, False)).astype(float)
            diff2 = np.sum((dz - _shift(dz, o, 0.0))**2, -1) * both
            if patch_radius > 0:
                num = uniform_filter(diff2, psize, mode='constant')
                den = uniform_filter(both, psize, mode='constant')
            else:
                num, den = diff2, both
            npairs = den * psize**3
            dpatch = num / np.maximum(den, EPS) / nd
            with np.errstate(divide='ignore', invalid='ignore'):
                sim = np.exp(-dpatch / h**2)
            sim = np.nan_to_num(sim, nan=1.0)
            ok = active & _shift(donor, o, False) & (r > hole) & (npairs >= min(min_pairs, psize**3)) & (sim >= w_min)
            w = np.where(ok, sim * np.exp(-np.sum(o**2) / (2 * sigma_s**2)), 0.0)
            sw += w
            sw2 += w**2
            for n in targets:
                t = _shift(tz[n], o, 0.0)
                acc[n] += w * t
                acc2[n] += w * t**2
        neff = sw**2 / np.maximum(sw2, EPS)
        done = active & (neff >= k_min)
        radius[done] = r
        active &= ~done
        if not active.any():
            break
    has = mask & (sw > 0)
    radius[active & has] = r_max + 1
    W = np.maximum(sw, EPS)
    out = {'nb_neff': np.where(mask, sw**2 / np.maximum(sw2, EPS), np.nan), 'nb_radius': radius}
    for n in targets:
        m = acc[n] / W
        out[f'nb_{n}'] = np.where(has, m, np.nan)
        out[f'nb_{n}_sd'] = np.where(has, np.sqrt(np.maximum(acc2[n] / W - m**2, 0)), np.nan)
    return out


def cluster_dropout_holes(donor, bad, apply_to, r_max, rng=None):
    """Hole radii for `apply_to` voxels, matched to the nearest-donor distance of real bad voxels."""
    rng = np.random.default_rng() if rng is None else rng
    hole = np.zeros(donor.shape, int)
    if not bad.any() or not apply_to.any():
        return hole
    dist = distance_transform_cdt(~donor, metric='chessboard')
    pool = np.clip(dist[bad] - 1, 0, r_max - 1)
    hole[apply_to] = rng.choice(pool, size=int(apply_to.sum()))
    return hole


def neighborhood_block(y, grad, mask, donor, bad, train, targets, hole_for=None, rng=None, desc_kwargs=None, **nb_kwargs):
    """Vectorized interface (all inputs (nvox,) over the mask). Returns X_nb (nvox, nf), names, maps."""
    desc, _ = robust_descriptors(y, grad, **(desc_kwargs or {}))
    Z = _vol(standardize(desc, donor & np.all(np.isfinite(desc), 1)), mask)
    D, B = _vol(donor, mask), _vol(bad, mask)
    r_max = nb_kwargs.get('r_max', 3)
    hole = cluster_dropout_holes(D, B, _vol(train if hole_for is None else hole_for, mask), r_max, rng)
    maps = adaptive_neighborhood_features(Z, mask, D, {n: _vol(t, mask) for n, t in targets.items()}, hole=hole, **nb_kwargs)
    names, cols = [], []
    for n in targets:
        names += [f'nb_{n}', f'nb_{n}_sd']
        cols += [maps[f'nb_{n}'][mask], maps[f'nb_{n}_sd'][mask]]
    names.append('nb_log_neff')
    cols.append(np.log1p(maps['nb_neff'][mask]))
    return np.column_stack(cols), names, maps
