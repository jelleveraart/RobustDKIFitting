# RobustDKIFitting – Python port

Python implementation and extension of `RobustDKIFitting.m` (Voxel Quality Transfer for robust diffusion kurtosis imaging). Powder kurtosis is used as a robust proxy of mean kurtosis: a regression trained on well-fitted ("good") voxels predicts MK in poorly fitted ("bad") voxels, and that prediction regularizes their refit.

Please cite: Henriques RN, Jespersen SN, Jones DK, Veraart J. Magn Reson Med 2021. doi:10.1002/mrm.28730

Status: experimental. Compare against the MATLAB version on your own data before relying on it.

## What it does
1. Batched WLLS fit of all voxels (optionally refined with Levenberg-Marquardt NLS).
2. Classification: a voxel is bad if any directional kurtosis over 256 directions is negative, or if the fit is implausible (e.g. S0 outside +/-10 % of the measured b0).
3. Powder kurtosis (iK) and diffusivity (iD) from robust spherical-harmonic spherical means; negative iK replaced from similar good neighbours.
4. Voxel Quality Transfer: ridge regression (spatial block cross-validation) from iK, MD, Dsum and per-shell SH invariants to MK, blended with an adaptive neighbourhood model.
5. Regularized, constrained refit of bad, border-outlier and low-MK-prior voxels with an MK prior and an MD prior (voxel-wise weights), kurtosis positivity in the 128 independent QC directions, and an S0 bound.
6. Good voxels keep their initial fit. All final maps come from the DKI fit; predictions are used only for regularization.

## Installation
```bash
cd python
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```
`RobustDKIFitting.m` must be in this folder or in the parent folder (repository root). The original 60 constraint and 256 QC direction tables are read from it as text; without it, Fibonacci directions are used.

## Input
Preprocessed data (denoising, Gibbs correction, motion and eddy-current correction recommended) in one folder:
- `dwi.nii.gz` – 4D DWI
- `dwi.bvec` – FSL format (3xN) or Nx3 (use the eddy-rotated vectors)
- `dwi.bval` – b-values in s/mm^2 (grouped into shells automatically)
- `mask.nii` – brain mask (a clean mask matters)

The protocol needs b = 0 plus at least two non-zero shells. Shells with >= 15 directions contribute SH anisotropy features.

## Usage
Edit the settings at the top of `run_robust_dki.py` if needed, then:
```bash
export DKI_DATA=/path/to/data      # default: python/data
python -u run_robust_dki.py
```
First test on a few slices with `TEST_SLICES = 'auto'`, then set it back to `None` (whole brain).

| Setting | Default | Meaning |
|---|---|---|
| `DWI`, `BVEC`, `BVAL`, `MASK` | files in `DATA` | Input files |
| `SIGMA` | `None` | Optional noise map (e.g. MP-PCA), same units as the DWI |
| `OUTDIR` | `DATA/dki_out` | Output folder |
| `SHELL_TOL` / `B0_THR` | 100 / 50 | s/mm^2: shell grouping tolerance / b = 0 threshold |
| `R_MAX` | see file | Maximum neighbourhood search radius (voxels); larger is slower |
| `TEST_SLICES` | `None` | `None`, `'auto'` (4 central slices) or `(z0, z1)` |
| `MAX_B` | see file | Exclude volumes with b > MAX_B (s/mm^2); `None` keeps all |
| `N_JOBS` | 1 | Parallel workers for per-voxel refits |
| `VALIDATE` | `False` | Holdout benchmarks (requires the validation modules, not included here) |

All pipeline options (e.g. `fit_method='wlls+nls'`, `alpha_scale`, `beta_scale`, `mk_floor`, `soft_z`, `b0_tol`) are documented in the signature of `robust_dki_fitting()` in `robust_dki.py` and can be added to its call in `run_robust_dki.py`.

## Output (`OUTDIR`)
| File | Contents |
|---|---|
| `dt.nii.gz` | 21 volumes: Dxx Dxy Dxz Dyy Dyz Dzz, Wxxxx Wxxxy Wxxxz Wxxyy Wxxyz Wxxzz Wxyyy Wxyyz Wxyzz Wxzzz Wyyyy Wyyyz Wyyzz Wyzzz Wzzzz |
| `b0.nii.gz` | Estimated non-diffusion-weighted signal |
| `md, fa, mk, ak, rk` | Scalar maps from the final DKI fit (MD in um^2/ms) |
| `mkpred.nii.gz` | MK predicted by Voxel Quality Transfer (not the estimated MK) |
| `mdpred.nii.gz` | MD prior from the powder fit |
| `qc_*.nii.gz` | QC maps: bad, notsolved, ik_fallback, extrapolated, nb_usable, soft, lowprior, sm_outliers, alpha_ratio |



## Notes
- Typical whole-brain runtime: a few minutes; it grows with `R_MAX`.
- Soft refits, `mk_floor` and neighbourhood priors deliberately trade some partial-volume signal for smoother maps; mention them in methods sections and check ROI analyses near tissue borders with them switched off.
- Closest to the original MATLAB method: `fit_method='nls'`, `ik_fallback='gaussian'`, `normalized_smoothing=False`, `sm_method='mean'`, `use_sh=False`, `spatial=False`, `voxel_alpha=False`, `alpha_scale=0.1`, `constrained_only=False`, `constrain_qc_dirs=False`, `b0_tol=None`, `md_reg=False`, `soft_z=None`, `mk_floor=None`, `mk_clip=None`.

## Licence
Derived from RobustDKIFitting.m, Copyright (c) 2021 New York University. This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0. If a copy of the MPL was not distributed with this file, you can obtain one at http://mozilla.org/MPL/2.0/. Distributed without any warranty.
