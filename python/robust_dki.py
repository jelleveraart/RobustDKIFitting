# Derived from RobustDKIFitting.m, Copyright (c) 2021 New York University.
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at http://mozilla.org/MPL/2.0/
"""robust_dki.py - Voxel Quality Transfer pipeline (all patches integrated).
Port + extensions of RobustDKIFitting.m (Henriques et al., MRM 2021, doi:10.1002/mrm.28730)."""
import numpy as np
from scipy.ndimage import gaussian_filter
from dki_core import EPS, bmatrix, w2k, compute_akc, fibonacci_sphere, constraint_matrix, refit_voxel, parallel_map
from dki_fast import fit_dki
from vqt_regression import shell_rotation_invariants, RidgeCV
from vqt_spatial import spatial_vqt, spatial_groups
from neighborhood import neighborhood_block
from ik_fallback import adaptive_ik_fallback
from voxel_alpha import prior_variance, voxelwise_alpha
from b0_bounds import b0_bounds, fit_dki_bounded, refit_voxel_bounded


def prepare_inputs(dwi, grad, mask=None):
    dwi = np.asarray(dwi, float).copy()
    grad = np.asarray(grad, float).copy()
    if dwi.ndim != 4 or grad.shape != (dwi.shape[3], 4):
        raise ValueError("dwi must be 4D and grad must be [ndwis x 4]")
    dwi[dwi <= 0] = EPS
    scale = 1000.0 / dwi.max()
    dwi *= scale
    nrm = np.linalg.norm(grad[:, :3], axis=1, keepdims=True)
    grad[:, :3] = np.divide(grad[:, :3], nrm, out=np.zeros_like(grad[:, :3]), where=nrm > 0)
    mask = np.ones(dwi.shape[:3], bool) if mask is None else np.asarray(mask, bool)
    return dwi[mask].T, grad, mask, scale


SM_CONFIG = dict(method='mean', lmax_cap=6, robust=True, min_dof=3)


def shell_means(y, bval_or_grad):
    """Spherical mean per shell. 1-D b-values -> arithmetic mean; 2-D grad -> SM_CONFIG['method'] ('sh' or 'mean')."""
    G = np.asarray(bval_or_grad)
    if G.ndim == 2 and SM_CONFIG.get('method') == 'sh':
        from sh_mean import spherical_means
        s, bvals, _ = spherical_means(y, G, lmax_cap=SM_CONFIG['lmax_cap'], robust=SM_CONFIG['robust'], min_dof=SM_CONFIG['min_dof'])
        return s, bvals
    bval = G[:, 3] if G.ndim == 2 else G
    bvals = np.unique(bval)
    return np.stack([y[bval == b].mean(0) for b in bvals]), bvals


def powder_kurtosis(s, bvals):
    if len(bvals) < 3:
        raise ValueError("Need >= 3 shells (incl. b=0) for powder kurtosis")
    iBp = np.linalg.pinv(np.column_stack([np.ones_like(bvals), -bvals, bvals**2 / 6]))
    p = iBp @ np.log(np.maximum(s, 1))
    with np.errstate(divide='ignore', invalid='ignore'):
        return p[2] / p[1]**2


def powder_diffusivity(s, bvals):
    """Powder-averaged diffusivity iD: first-order coefficient of the same powder fit used for iK."""
    iBp = np.linalg.pinv(np.column_stack([np.ones_like(bvals), -bvals, bvals**2 / 6]))
    return (iBp @ np.log(np.maximum(s, 1)))[1]


def smoothed_shell_means(s, mask, normalized=True):
    """5x5 in-plane Gaussian (FWHM 1.25 vox). normalized=True avoids the zero-padding drop at the mask edge."""
    S = np.zeros(mask.shape + (s.shape[0],))
    S[mask] = s.T
    sig = 1.25 / (2 * np.sqrt(2 * np.log(2)))
    kw = dict(sigma=(sig, sig, 0, 0), mode='constant', truncate=2 / sig)
    Ss = gaussian_filter(S, **kw)
    if normalized:
        w = gaussian_filter(mask.astype(float)[..., None], **kw)
        Ss = Ss / np.maximum(w, EPS)
    return Ss[mask].T


def tensor_invariants(dt):
    D = dt[:6]
    md = D[[0, 3, 5]].mean(0)
    dsum = D[0]**2 + D[3]**2 + D[5]**2 + 2 * (D[1]**2 + D[2]**2 + D[4]**2)
    return md, dsum


def vqt_features(y, grad, dt_nls, iK, use_sh=True, lmax_cap=4, use_ik=True):
    """Regression features: [iK, MD, Dsum] (+ per-shell P2/P0, P4/P0)."""
    md, dsum = tensor_invariants(dt_nls)
    X, names = ([iK, md, dsum], ['iK', 'MD', 'Dsum']) if use_ik else ([md, dsum], ['MD', 'Dsum'])
    if use_sh:
        F, n = shell_rotation_invariants(y, grad, lmax_cap=lmax_cap)
        X += list(F.T)
        names += n
    return np.column_stack(X), names


def unvec(v, mask):
    v = np.atleast_2d(v)
    out = np.full(mask.shape + (v.shape[0],), np.nan)
    out[mask] = v.T
    return out[..., 0] if v.shape[0] == 1 else out

def robust_dki_fitting(dwi, grad, mask=None, dirs256=None, dirs60=None,
                            fit_method='wlls', n_irls=2, nls_refine='all', chunk=20000,
                            extra_robustness=True, ik_fallback='adaptive', ik_min_neff=3.0, normalized_smoothing=True,
                            use_sh=True, lmax_cap=4, ridge_kwargs=None, holdout_frac=0.0, mk_clip=(0.0, 3.0),
                            spatial=True, nb_kwargs=None, desc_kwargs=None, nb_ridge_kwargs=None, augment=True,
                            min_neff=3.0, cv_block=8,
                            alpha_scale=0.3, voxel_alpha=True, sigma=None, alpha_clip=(0.1, 5.0), extrap_inflate=10.0,
                            constrained_only=True, b0_tol=0.1, b0_scope='refit', b0_adaptive=True, md_reg=True, md_pred_mode='regression', beta_scale=0.3, soft_z=3.0, soft_alpha_factor=0.3, soft_border_pct=80, mk_floor=0.2, md_csf=1.5, constrain_qc_dirs=True, vqt_model='ridge', gbt_kwargs=None, use_ik=True, sm_method='sh', sm_lmax=6, sm_robust=True, sm_min_dof=3, n_jobs=1, seed=0, keep_internals=False):
 
    """
    dwi  : (X,Y,Z,N) preprocessed DWI (denoised, Gibbs-, motion/eddy-corrected)
    grad : (N,4) [gx, gy, gz, b], shelled b (ms/um^2 recommended)
    mask : (X,Y,Z) bool
    sigma: optional (X,Y,Z) noise map in the units of dwi (e.g. MP-PCA)
    Returns dt (X,Y,Z,21) [D; W], b0 (X,Y,Z), mkpred (X,Y,Z), info (dict).
    Use holdout_frac=0.1 and keep_internals=True for the validate_* benchmarks.
    """
    # ---- Step 1: prepare
    y, grad, mask, scale = prepare_inputs(dwi, grad, mask)
    bval, logy, B = grad[:, 3], np.log(y), bmatrix(grad)
    nvox = y.shape[1]
    dirs256 = fibonacci_sphere(256) if dirs256 is None else np.asarray(dirs256, float)
    dirs60 = fibonacci_sphere(60, hemisphere=True) if dirs60 is None else np.asarray(dirs60, float)

    # ---- Step 2: initial fit (WLLS by default; batched)
    fit_kwargs = dict(method=fit_method, n_irls=n_irls, refine=nls_refine, dirs=dirs256, chunk=chunk, n_jobs=n_jobs)
    lo0 = hi0 = None
    if b0_tol:
        sig2_b0 = None if sigma is None else (np.asarray(sigma, float)[mask] * scale)**2
        lo0, hi0 = b0_bounds(y, bval, b0_tol, sigma2=sig2_b0, adaptive=b0_adaptive)
    if lo0 is not None and b0_scope == 'all':
        nls, start_lls, fit_info = fit_dki_bounded(B, y, lo0, hi0, **fit_kwargs)
    else:
        nls, start_lls, fit_info = fit_dki(B, y, **fit_kwargs)
    y_hat = np.exp(np.clip(B @ nls, -50, 50))
    badfit = ~np.all(np.isfinite(nls), 0) | (y_hat.max(0) > 10 * y.max(0) + 1)
    b0_out = np.zeros(nvox, bool) if lo0 is None else (nls[0] < lo0 - 1e-9) | (nls[0] > hi0 + 1e-9)
    badfit |= b0_out
    dt_nls = w2k(nls[1:])

    # ---- Step 3: classify voxels
    akc, Td, Tk = compute_akc(dt_nls, dirs256)
    mk_nls = akc.mean(0)
    info = dict(N=nvox, accept=np.all(akc > -EPS, 0) & ~badfit, remove=np.any(akc < 0, 0) | badfit, n_badfit=int(badfit.sum()), n_b0out=int(b0_out.sum()), MK_negative=mk_nls < 0, MK_outlier=mk_nls < -2, fit_method=fit_method, n_refined=len(fit_info.get('refined', [])))
    md_nls, dsum = tensor_invariants(dt_nls)
    del akc

    # ---- Step 4: powder kurtosis (+ adaptive / Gaussian fallback)
    SM_CONFIG.update(method=sm_method, lmax_cap=sm_lmax, robust=sm_robust, min_dof=sm_min_dof)
    sm_w = None
    if sm_method == 'sh':
        from sh_mean import spherical_means
        s, bvals, sm_w = spherical_means(y, grad, lmax_cap=sm_lmax, robust=sm_robust, min_dof=sm_min_dof)
    else:
        s, bvals = shell_means(y, bval)
    info['sm_outlier_frac'] = None if sm_w is None else np.mean(sm_w < 0.1, 0)
    iK = powder_kurtosis(s, bvals)
    ik_code = np.zeros(nvox, np.int8)
    neg = ~np.isfinite(iK) | (iK < 0)
    if extra_robustness and neg.any() and ik_fallback != 'none':
        smooth = lambda s_: smoothed_shell_means(s_, mask, normalized_smoothing)
        if ik_fallback == 'adaptive':
            iK, ik_code = adaptive_ik_fallback(y, grad, mask, s, bvals, iK, powder_kurtosis, smooth, nb_kwargs, desc_kwargs, ik_min_neff)
        else:
            iK[neg] = powder_kurtosis(smooth(s)[:, neg], bvals)
            ik_code[neg] = 2
    info.update(IK_negative=iK < 0, IK_outlier=iK < -2, IK_fallback=ik_code)
    iD = powder_diffusivity(s, bvals)

    # ---- Step 5: Voxel Quality Transfer (ridge CV [+ spatial])
    X, feat_names = vqt_features(y, grad, dt_nls, iK, use_sh, lmax_cap, use_ik)
    with np.errstate(divide='ignore', invalid='ignore'):
        psi = 0.4 * dsum / md_nls**2 - 1.2
        err = (mk_nls - iK) / mk_nls
    base = info['accept'] & ~info['IK_negative'] & (psi < 1) & np.all(np.isfinite(X), 1) & np.isfinite(err)
    if base.sum() < 50:
        raise RuntimeError(f"Only {base.sum()} candidate training voxels - check mask/data")
    lo, hi = np.percentile(err[base], [1, 99], method='hazen')
    eligible = base & (err > lo) & (err < hi)
    holdout = np.zeros(nvox, bool)
    cand = np.flatnonzero(eligible)
    n_hold = int(round(holdout_frac * cand.size))
    if n_hold > 0:
        holdout[np.random.default_rng(seed).choice(cand, n_hold, replace=False)] = True
    train = eligible & ~holdout
    if train.sum() < 50:
        raise RuntimeError(f"Only {train.sum()} training voxels - check mask/data")
    groups = spatial_groups(mask, cv_block)
    from vqt_gbt import GBTCV
    model = (GBTCV(**(gbt_kwargs or {})) if vqt_model == 'gbt' else RidgeCV(**{'degrees': (2, 3), **(ridge_kwargs or {})})).fit(X[train], mk_nls[train], groups=None if groups is None else groups[train])
    mk_pred = model.predict(X)
    extrap = model.extrapolation_mask(X)
    sp = None
    if spatial:
        sp = spatial_vqt(y, grad, mask, X, mk_nls, iK, train, holdout, info['accept'], info['remove'], model, groups, nb_kwargs, desc_kwargs, nb_ridge_kwargs, augment, min_neff, seed, nb_model=vqt_model)
        mk_pred = sp['mk_pred']
        extrap = sp['model'].extrapolation_mask(X, sp['X_nb'])
        nbm = sp['model'].nb
        info.update(nb_features=sp['names'], nb_usable=sp['usable'], nb_radius=sp['nb_radius'], nb_degree=getattr(nbm, 'degree_', None), nb_lambda=getattr(nbm, 'lambda_', None), nb_cv_rmse=getattr(nbm, 'cv_rmse_', np.nan))
    mk_pred[~np.isfinite(mk_pred)] = np.median(mk_nls[train])
    if mk_clip is not None:
        mk_pred = np.clip(mk_pred, *mk_clip)
    info.update(train=train, holdout=holdout, features=feat_names, ridge_degree=model.degree_, ridge_lambda=model.lambda_, ridge_cv_rmse=model.cv_rmse_, extrapolated=extrap)

    # ---- Step 6: regularization weight (global + voxel-wise)
    resid_mse = np.mean((y_hat - y)**2, 0)
    mse_nls = np.nanmedian(resid_mse)
    mse_mk = np.nanmedian((mk_pred[train] - mk_nls[train])**2)
    alpha = alpha_scale * mse_nls / max(mse_mk, EPS)
    alpha_v, tau2, pv, sig2, sig2_ref = np.full(nvox, alpha), None, None, None, mse_nls
    if voxel_alpha:
        if sigma is not None:
            sig2 = (np.asarray(sigma, float)[mask] * scale)**2
            sig2_ref = np.nanmedian(sig2)
        else:
            sig2 = resid_mse
        tau2, pv = prior_variance(X, mk_pred, mk_nls, train, X_nb=sp['X_nb'] if sp else None, usable=sp['usable'] if sp else None, extrap=extrap, extrap_inflate=extrap_inflate, groups=groups)
        alpha_v = voxelwise_alpha(alpha, sig2, sig2_ref, tau2, mse_mk, alpha_clip)
    info.update(alpha=alpha, alpha_v=alpha_v)
    md_pred, beta, beta_v = None, 0.0, np.zeros(nvox)
    if md_reg:
        if md_pred_mode == 'direct':
            md_pred = iD.copy()
        else:
            Xmd = np.column_stack([iD, iK])
            md_model = RidgeCV(degrees=(1, 2)).fit(Xmd[train], md_nls[train], groups=None if groups is None else groups[train])
            md_pred = md_model.predict(Xmd)
        fb = np.where(np.isfinite(iD) & (iD > 0), iD, np.median(md_nls[train]))
        md_pred = np.where(np.isfinite(md_pred) & (md_pred > 0), md_pred, fb)
        mse_md = np.nanmedian((md_pred[train] - md_nls[train])**2)
        beta = beta_scale * mse_nls / max(mse_md, EPS)
        ratio = np.ones(nvox) if sig2 is None else np.nan_to_num(sig2 / sig2_ref, nan=1.0, posinf=1.0)
        if alpha_clip is not None:
            ratio = np.clip(ratio, *alpha_clip)
        beta_v = beta * ratio
        info.update(md_pred_rmse_train=float(np.sqrt(mse_md)))
    info.update(beta=beta, md_pred=md_pred)

    # ---- Step 6b: low-prior voxels (MK_pred < mk_floor, not CSF) get a neighbourhood prior and a refit
    low_prior = np.zeros(nvox, bool)
    n_lowfix = 0
    if mk_floor:
        low_prior = np.isfinite(md_nls) & (mk_pred < mk_floor) & (md_nls < md_csf)
        if low_prior.any() and sp is not None:
            donor2 = sp['donor'] & ~low_prior
            tg = {'mk': np.where(donor2, mk_nls, np.nan)}
            Xl, _, _ = neighborhood_block(y, grad, mask, donor2, info['remove'] | low_prior, train, tg, hole_for=np.zeros(nvox, bool), desc_kwargs=desc_kwargs, **(nb_kwargs or {}))
            nb_ok = low_prior & np.isfinite(Xl[:, 0]) & (np.expm1(Xl[:, -1]) >= min_neff) & (Xl[:, 0] > mk_pred)
            new = Xl[:, 0] if mk_clip is None else np.clip(Xl[:, 0], *mk_clip)
            mk_pred = np.where(nb_ok, new, mk_pred)
            info['remove'] = info['remove'] | nb_ok
            n_lowfix = int(nb_ok.sum())
    info.update(low_prior=low_prior, n_lowprior=int(low_prior.sum()), n_lowfix=n_lowfix)

    # ---- Step 7: regularized refit of bad voxels
    C = constraint_matrix(dirs256[:128] if constrain_qc_dirs else dirs60)
    reg = nls.copy()

    def _refit(i, a, constrained):
        md_t, b_i = (None, 0.0) if md_pred is None else (md_pred[i], beta_v[i])
        if lo0 is None:
            return refit_voxel(B, y[:, i], logy[:, i], start_lls[:, i], mk_pred[i], Td, Tk, a, C, constrained, md_t, b_i)[1]
        return refit_voxel_bounded(B, y[:, i], logy[:, i], start_lls[:, i], mk_pred[i], Td, Tk, a, C, (lo0[i], hi0[i]), constrained, md_t, b_i)[1]

    soft = np.zeros(nvox, bool)
    if soft_z:
        t2 = tau2 if tau2 is not None else np.full(nvox, mse_mk)
        z = np.abs(mk_nls - mk_pred) / np.sqrt(np.maximum(t2, EPS))
        soft = ~info['remove'] & np.isfinite(z) & (z > soft_z)
        if soft_border_pct:
            mdv = np.nan_to_num(unvec(md_nls, mask), nan=float(np.nanmedian(md_nls)))
            gm = np.sqrt(sum(g**2 for g in np.gradient(mdv)))[mask]
            soft &= gm >= np.nanpercentile(gm, soft_border_pct)
        alpha_v = alpha_v.copy()
        alpha_v[soft] *= soft_alpha_factor
    info.update(soft=soft, n_soft=int(soft.sum()))
    idx = np.flatnonzero(info['remove'] | soft)
    for i, xr in zip(idx, parallel_map(lambda i: _refit(i, alpha_v[i], constrained_only), idx, n_jobs)):
        reg[:, i] = xr

    # ---- Step 8: stronger regularization + constraints (two-stage mode only)
    mk_reg = compute_akc(w2k(reg[1:]), dirs256)[0].mean(0)
    retry = info['remove'] & ((mk_reg < 0) | ~np.isfinite(mk_reg))
    info['notSolvedAfterFirstTry'] = retry
    if extra_robustness and not constrained_only:
        idx = np.flatnonzero(retry)
        for i, xr in zip(idx, parallel_map(lambda i: _refit(i, 10 * alpha_v[i], True), idx, n_jobs)):
            reg[:, i] = xr

    # ---- Step 9: QC + output
    dt_reg = w2k(reg[1:])
    akc_reg = compute_akc(dt_reg, dirs256)[0]
    info['notSolved'] = info['remove'] & ((akc_reg.mean(0) < 0) | np.any(akc_reg < -0.01, 0) | np.any(~np.isfinite(akc_reg), 0))
    del akc_reg
    b0 = np.exp(np.minimum(15, reg[0])) / scale
    if keep_internals:
        info['ctx'] = dict(B=B, y=y, logy=logy, grad=grad, mask=mask, start_lls=start_lls, nls=nls, dt_nls=dt_nls, mk_nls=mk_nls, mk_pred=mk_pred, iK=iK, X=X, model=model, Td=Td, Tk=Tk, C=C, alpha=alpha, dirs256=dirs256, use_sh=use_sh, lmax_cap=lmax_cap, use_ik=use_ik, mk_clip=mk_clip, scale=scale, spatial=sp, groups=groups, fit_kwargs=fit_kwargs, alpha_v=alpha_v, tau2=tau2, ik_code=ik_code, sigma2=None if sigma is None else sig2, pv=pv, mse_mk=mse_mk, sig2_ref=sig2_ref, alpha_scale=alpha_scale, alpha_clip=alpha_clip, extrap_inflate=extrap_inflate, ik_min_neff=ik_min_neff, md_pred=md_pred, iD=iD, beta=beta, beta_v=beta_v)
    return unvec(dt_reg, mask), unvec(b0, mask), unvec(mk_pred, mask), info
