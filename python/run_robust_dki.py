# Derived from RobustDKIFitting.m, Copyright (c) 2021 New York University.
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at http://mozilla.org/MPL/2.0/
"""run_robust_dki.py - run the robust DKI pipeline on a real data set."""
import os, re, time
import numpy as np
import nibabel as nib
from robust_dki import robust_dki_fitting
from dki_core import dki_metrics, fibonacci_sphere

# ------------------------------------------------ user settings
CODE = os.path.dirname(os.path.abspath(__file__))
DATA = os.environ.get('DKI_DATA', os.path.join(CODE, 'data'))
DWI = os.path.join(DATA, 'dwi.nii.gz')
BVEC = os.path.join(DATA, 'dwi.bvec')
BVAL = os.path.join(DATA, 'dwi.bval')
MASK = os.path.join(DATA, 'mask.nii')
SIGMA = None                  # optional MP-PCA noise map, e.g. os.path.join(DATA, 'sigma.nii.gz')
MFILE = next((q for q in (os.path.join(CODE, 'RobustDKIFitting.m'), os.path.join(CODE, '..', 'RobustDKIFitting.m')) if os.path.exists(q)), os.path.join(CODE, 'RobustDKIFitting.m'))
OUTDIR = os.path.join(DATA, 'dki_out')
SHELL_TOL = 100               # s/mm^2: b-values within this range form one shell
B0_THR = 50                   # s/mm^2: b-values below this are treated as b = 0
R_MAX = 5                     # neighbourhood search radius (voxels)
TEST_SLICES = None            # 'auto' = 4 central slices, (z0, z1) = custom, None = whole brain
VALIDATE = False              # True also needs validate_vqt.py, validate_spatial.py, validate_c3.py
N_JOBS = 1                    # parallel workers for the per-voxel refits (needs joblib if > 1)
MAX_B = 3000                  # s/mm^2: volumes with (shelled) b > MAX_B are excluded from all fits; None = keep all


def apply_bmax(dwi, grad, b, max_b=None):
    """Drop volumes with b > max_b (default MAX_B). Returns dwi, grad, b."""
    max_b = MAX_B if max_b is None else max_b
    if max_b is None:
        return dwi, grad, b
    keep = b <= max_b + 1e-6
    print(f"MAX_B = {max_b:g}: keeping {int(keep.sum())} of {b.size} volumes, shells {sorted(set(np.unique(b[keep]).astype(int).tolist()))}")
    return dwi[..., keep], grad[keep], b[keep]


def shell_bvals(bval, tol=SHELL_TOL, b0_thr=B0_THR):
    """Group b-values into shells; each shell gets its mean b (rounded to 10)."""
    b = np.where(bval < b0_thr, 0.0, bval.astype(float))
    out = np.zeros_like(b)
    nz = np.flatnonzero(b > 0)
    if nz.size == 0:
        return out
    order = nz[np.argsort(b[nz])]
    groups, cur = [], [order[0]]
    for j in order[1:]:
        if b[j] - b[cur[0]] > tol:
            groups.append(cur)
            cur = []
        cur.append(j)
    groups.append(cur)
    for g in groups:
        out[g] = np.round(b[g].mean(), -1)
    return out


def load_grad(bvec_file, bval_file, n):
    bvec, bval = np.loadtxt(bvec_file), np.loadtxt(bval_file).ravel()
    if bvec.shape == (3, n):
        bvec = bvec.T
    if bvec.shape != (n, 3) or bval.size != n:
        raise ValueError(f"bvec {bvec.shape} / bval {bval.size} don't match {n} volumes")
    b = shell_bvals(bval)
    return np.column_stack([bvec, b / 1000.0]), b


def load_matlab_dirs(path):
    """Parse the 60 constraint and 256 QC directions from RobustDKIFitting.m (read as text)."""
    if not path or not os.path.exists(path):
        print(f"{path} not found -> using Fibonacci directions")
        return None, None
    txt = open(path, encoding='utf-8', errors='ignore').read()
    num = r'[-+]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][-+]?\d+)?'
    arrs = []
    for blk in re.findall(r'dir\s*=\s*\[(.*?)\];', txt, flags=re.S):
        v = np.array(re.findall(num, blk), float)
        if v.size and v.size % 3 == 0:
            arrs.append(v.reshape(-1, 3))
    d60 = next((a for a in arrs if len(a) == 60), None)
    d256 = next((a for a in arrs if len(a) == 256), None)
    print(f"original direction tables: 60={d60 is not None}, 256={d256 is not None}")
    return d60, d256


def auto_slices(mask, n=4):
    z = np.flatnonzero(mask.any(axis=(0, 1)))
    c = (z[0] + z[-1]) // 2
    return (max(c - n // 2, 0), c + n // 2)


def bbox(mask, margin):
    idx = np.argwhere(mask)
    lo = np.maximum(idx.min(0) - margin, 0)
    hi = np.minimum(idx.max(0) + margin + 1, mask.shape)
    return tuple(slice(l, h) for l, h in zip(lo, hi))


def save(vol, name, sl, shape, affine, hdr):
    full = np.zeros(shape + vol.shape[3:], np.float32)
    full[sl] = np.nan_to_num(vol)
    h = hdr.copy()
    h.set_data_dtype(np.float32)
    nib.save(nib.Nifti1Image(full, affine, h), os.path.join(OUTDIR, f'{name}.nii.gz'))


def main():
    os.makedirs(OUTDIR, exist_ok=True)
    img = nib.load(DWI)
    dwi = np.asarray(img.dataobj, dtype=np.float32)
    mask = np.asarray(nib.load(MASK).dataobj) > 0
    if mask.ndim == 4:
        mask = mask[..., 0]
    if mask.shape != dwi.shape[:3]:
        raise ValueError(f"mask {mask.shape} and dwi {dwi.shape[:3]} dimensions differ")
    print(f"dwi {dwi.shape}, mask voxels {int(mask.sum())}")
    sl_test = auto_slices(mask) if TEST_SLICES == 'auto' else TEST_SLICES
    if sl_test:
        m = np.zeros_like(mask)
        m[..., slice(*sl_test)] = mask[..., slice(*sl_test)]
        mask = m
        print(f"TEST MODE: slices {sl_test[0]}-{sl_test[1] - 1} only")

    grad, b = load_grad(BVEC, BVAL, dwi.shape[3])
    dwi, grad, b = apply_bmax(dwi, grad, b)
    shells, counts = np.unique(b, return_counts=True)
    print("shells (s/mm^2: n):", dict(zip(shells.astype(int).tolist(), counts.tolist())))
    nz = shells[shells > 0]
    if nz.size < 2 or shells[0] != 0:
        raise ValueError("DKI needs b = 0 plus at least 2 non-zero shells")
    if counts[-1] < 15:
        print("warning: < 15 directions in the highest shell")
    max_b = (nz[-2] if nz.size > 2 else nz[0]) / 1000.0

    d60, d256 = load_matlab_dirs(MFILE)
    sl = bbox(mask, R_MAX + 3)
    dwi_c, mask_c = dwi[sl], mask[sl]
    sigma_c = None if SIGMA is None else np.asarray(nib.load(SIGMA).dataobj, float)[sl]
    print(f"{int(mask_c.sum())} voxels to fit, cropped volume {mask_c.shape}")

    t = time.time()
    dt, b0, mkpred, info = robust_dki_fitting(
        dwi_c, grad, mask_c, dirs256=d256, dirs60=d60,
        fit_method='wlls', constrained_only=True, spatial=True,
        ik_fallback='adaptive', voxel_alpha=True, sigma=sigma_c,
        desc_kwargs=dict(max_b=max_b), nb_kwargs=dict(r_max=R_MAX),
        holdout_frac=0.1 if VALIDATE else 0.0, keep_internals=VALIDATE, n_jobs=N_JOBS)
    print(f"fit: {time.time() - t:.0f} s | bad {info['remove'].mean():.2%} | not solved {info['notSolved'].mean():.3%} | ridge degree {info['ridge_degree']} (nb {info.get('nb_degree')}), lambda {info['ridge_lambda']:.1e} | alpha {info['alpha']:.3g}")
    print("features:", info['features'])
    if info.get('sm_outlier_frac') is not None:
        print(f"robust SH spherical mean: median {100 * np.median(info['sm_outlier_frac']):.1f} % of DWIs rejected per voxel, {100 * np.mean(info['sm_outlier_frac'] > 0.1):.2f} % of voxels with >10 % rejected")
    print(f"CV RMSE of MK prediction: base {info['ridge_cv_rmse']:.4f}, neighbourhood {info.get('nb_cv_rmse', float('nan')):.4f}")
    print(f"low MK prior: {info.get('n_lowprior', 0)} voxels flagged, {info.get('n_lowfix', 0)} got a neighbourhood prior and were refitted")
    print(f"soft refit (border outliers vs. prior): {info.get('n_soft', 0)} voxels")
    print(f"S0 outside the b0 bounds (refitted with bounds): {info.get('n_b0out', 0)} voxels")
    code = np.bincount(info['IK_fallback'], minlength=4)
    print(f"iK fallback [own, adaptive, gaussian, unresolved]: {code.tolist()}")

    D = dt[mask_c].T
    dirs = d256 if d256 is not None else fibonacci_sphere(256)
    maps = {k: np.full(D.shape[1], np.nan) for k in ('md', 'fa', 'mk', 'ak', 'rk')}
    for s in range(0, D.shape[1], 50000):
        m = dki_metrics(D[:, s:s + 50000], dirs)
        for k in maps:
            maps[k][s:s + 50000] = m[k]

    def vol(v):
        out = np.full(mask_c.shape, np.nan)
        out[mask_c] = v
        return out

    args = (sl, mask.shape, img.affine, img.header)
    save(dt, 'dt', *args)
    save(b0, 'b0', *args)
    save(mkpred, 'mkpred', *args)
    if info.get('md_pred') is not None:
        save(vol(info['md_pred']), 'mdpred', *args)
        print(f"MD prior: beta {info['beta']:.3g}, train RMSE of MD prediction {info.get('md_pred_rmse_train', float('nan')):.3g} um2/ms")
    for k, v in maps.items():
        save(vol(v), k, *args)
    qc = {'qc_bad': info['remove'], 'qc_notsolved': info['notSolved'], 'qc_ik_fallback': info.get('IK_fallback'), 'qc_extrapolated': info.get('extrapolated'), 'qc_nb_usable': info.get('nb_usable'), 'qc_sm_outliers': info.get('sm_outlier_frac'), 'qc_lowprior': info.get('low_prior'), 'qc_soft': info.get('soft'), 'qc_alpha_ratio': None if 'alpha_v' not in info else info['alpha_v'] / info['alpha']}
    for k, v in qc.items():
        if v is not None:
            save(vol(np.asarray(v, float)), k, *args)
    print(f"MK in mask: median {np.nanmedian(maps['mk']):.2f}, negative {np.mean(maps['mk'] < 0):.3%}")
    print(f"outputs written to {OUTDIR}/")

    if VALIDATE:
        import pandas as pd
        from validate_c3 import compare_estimators, validate_c3, print_c3_table
        print(pd.DataFrame(compare_estimators(info, max_vox=500, n_jobs=N_JOBS)).round(4).to_string())
        print_c3_table(validate_c3(info, placements=('blob',), max_vox=500, n_jobs=N_JOBS))


if __name__ == '__main__':
    main()
