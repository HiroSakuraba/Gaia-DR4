"""Per-bin velocity-ellipsoid fit and the axisymmetric Jeans equation.

Each radial bin is modelled as a Gaussian velocity ellipsoid in galactocentric
cylindrical coordinates, mean m = (vR, vphi, vz), dispersions (sR, sphi, sz),
optionally mixed with a broad outlier component. The model is projected onto
each star's own observables, so stars with a radial velocity (6D) and without
one (5D: proper motions only) enter one likelihood:

    obs_i ~ N(J_i m + b_i,  J_i Sigma J_i^T + C_i)

where J_i, b_i are the exact linear map from galactocentric velocity to
(pmra, pmdec, v_los) at the star's position, and C_i is its measurement
covariance. Proper-motion-only stars still constrain vphi strongly wherever the
azimuthal direction has a large tangential component (e.g. towards the
anticentre at large l offsets), which is what lets faint outer-disc Cepheids
without RVS spectra contribute.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import minimize


def _gauss_logpdf(resid, S):
    sign, logdet = np.linalg.slogdet(S)
    sol = np.linalg.solve(S, resid[..., None])[..., 0]
    k = resid.shape[-1]
    return -0.5 * (np.einsum("ni,ni->n", resid, sol) + logdet + k * np.log(2 * np.pi))


def _bin_loglike(theta, groups, outlier, sig_out):
    m = theta[:3]
    sig = np.exp(theta[3:6])
    Sigma = np.diag(sig**2)
    f = 1.0 / (1.0 + np.exp(-theta[6])) if outlier else 0.0
    Sig_out = np.eye(3) * sig_out**2
    total = 0.0
    for J, b, obs, C in groups:
        if len(obs) == 0:
            continue
        mu = J @ m + b
        S = J @ Sigma @ J.transpose(0, 2, 1) + C
        ll = _gauss_logpdf(obs - mu, S)
        if outlier:
            S_o = J @ Sig_out @ J.transpose(0, 2, 1) + C
            ll_o = _gauss_logpdf(obs - b, S_o)  # outliers: zero mean galactocentric motion
            ll = np.logaddexp(np.log1p(-f) + ll, np.log(f) + ll_o)
        total += ll.sum()
    return total


def split_groups(J, b, obs, C, has_rv):
    """6D stars use all three observables; 5D stars use the two proper motions."""
    g6 = (J[has_rv], b[has_rv], obs[has_rv], C[has_rv])
    n = ~has_rv
    g5 = (J[n][:, :2, :], b[n][:, :2], obs[n][:, :2], C[n][:, :2, :2])
    return [g6, g5]


def fit_bin(groups, kin_cfg, x0=None):
    outlier = kin_cfg["outlier_mixture"]
    sig_out = kin_cfg["outlier_sigma_kms"]
    if x0 is None:
        x0 = np.array([0.0, 220.0, 0.0, np.log(30.0), np.log(22.0), np.log(18.0), -4.0])
    res = minimize(lambda t: -_bin_loglike(t, groups, outlier, sig_out), x0,
                   method="L-BFGS-B",
                   bounds=[(-100, 100), (0, 400), (-100, 100),
                           (np.log(2), np.log(120)), (np.log(2), np.log(120)), (np.log(2), np.log(120)),
                           (-12, 0)])
    t = res.x
    return {"vR": t[0], "vphi": t[1], "vz": t[2],
            "sR": float(np.exp(t[3])), "sphi": float(np.exp(t[4])), "sz": float(np.exp(t[5])),
            "f_out": float(1 / (1 + np.exp(-t[6]))) if outlier else 0.0,
            "converged": bool(res.success), "x": t}


def jeans_vc(R, vR, vphi, sR, sphi, n, h_R, h_sigma="fit"):
    """Axisymmetric Jeans equation in the midplane (Eilers et al. 2019, eq. 3),
    tilt term neglected:

        vc^2 = <vphi^2> - <vR^2> (1 + dln nu/dln R + dln <vR^2>/dln R)

    with nu ~ exp(-R/h_R) and <vR^2> ~ exp(-R/h_sigma).
    """
    R, vR, vphi, sR, sphi, n = map(np.asarray, (R, vR, vphi, sR, sphi, n))
    vR2 = sR**2 + vR**2
    ok = np.isfinite(vR2) & (n > 0)
    if h_sigma == "fit":
        if ok.sum() >= 3:
            w = n[ok]
            slope = np.polyfit(R[ok], np.log(vR2[ok]), 1, w=np.sqrt(w))[0]
            h_sigma = -1.0 / slope if slope < 0 else np.inf
        else:
            h_sigma = np.inf
    vphi2 = vphi**2 + sphi**2
    term = 1.0 - R / h_R - R / h_sigma
    vc2 = vphi2 - vR2 * term
    vc = np.sqrt(np.where(vc2 > 0, vc2, np.nan))
    return vc, float(h_sigma)
