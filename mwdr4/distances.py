"""Distance estimators. Each returns (d_kpc, d_lo_kpc, d_hi_kpc, info) with
16th/84th percentile bounds, so downstream code can redraw distances."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import minimize

LN10 = np.log(10.0)


def _corrected_parallax(df, apply_bias):
    plx = df["parallax"].to_numpy(float)
    if apply_bias and "tentative_parallax_bias" in df:
        bias = df["tentative_parallax_bias"].to_numpy(float)
        plx = plx - np.nan_to_num(bias)  # DR4 data model: subtract from parallax
    return plx


def parallax_bayes(df, opts, R0_kpc, chunk=20000, ngrid=800):
    """Posterior over distance on a grid, with an EDSD or exponential-disc prior."""
    plx = _corrected_parallax(df, opts["apply_bias_correction"])
    err = df["parallax_error"].to_numpy(float)
    l = np.radians(df["l"].to_numpy(float))
    b = np.radians(df["b"].to_numpy(float))
    dmax = opts["max_dist_kpc"]
    grid = np.geomspace(0.05, dmax, ngrid)
    logw = np.log(np.gradient(grid))
    out = np.full((len(df), 3), np.nan)
    for s in range(0, len(df), chunk):
        sl = slice(s, s + chunk)
        d = grid[None, :]
        ll = -0.5 * ((plx[sl, None] - 1.0 / d) / err[sl, None]) ** 2
        if opts["prior"] == "edsd":
            lp = 2 * np.log(d) - d / opts["edsd_L_kpc"]
        else:
            cb, cl = np.cos(b[sl, None]), np.cos(l[sl, None])
            R = np.sqrt(R0_kpc**2 + (d * cb) ** 2 - 2 * R0_kpc * d * cb * cl)
            lp = 2 * np.log(d) - R / opts["disc_scale_kpc"]
        lpost = ll + lp + logw[None, :]
        lpost -= lpost.max(axis=1, keepdims=True)
        p = np.exp(lpost)
        cdf = np.cumsum(p, axis=1)
        cdf /= cdf[:, -1:]
        for j, q in enumerate((0.16, 0.5, 0.84)):
            idx = np.argmax(cdf >= q, axis=1)
            out[sl, j] = grid[idx]
    return out[:, 1], out[:, 0], out[:, 2], {"method": "parallax_bayes", "prior": opts["prior"]}


def gspphot(df):
    d = df["distance_gspphot"].to_numpy(float) / 1000.0
    lo = df.get("distance_gspphot_lower", pd.Series(np.nan, index=df.index)).to_numpy(float) / 1000.0
    hi = df.get("distance_gspphot_upper", pd.Series(np.nan, index=df.index)).to_numpy(float) / 1000.0
    return d, lo, hi, {"method": "gspphot"}


def external(df, path):
    from .config import resolve
    ext = pd.read_csv(resolve(path))
    m = df[["source_id"]].merge(ext, on="source_id", how="left")
    return (m["dist_pc"].to_numpy(float) / 1e3, m["dist_lo_pc"].to_numpy(float) / 1e3,
            m["dist_hi_pc"].to_numpy(float) / 1e3, {"method": "external", "path": str(path)})


def cepheid_pw(df, opts):
    """Period-Wesenheit distances, with the relation fitted to the sample's own parallaxes.

    M_W = a + b (log P - 1) + c * [first overtone]; fit in parallax space.
    """
    lam = opts["wesenheit_lambda"]
    W = df["int_average_g"].to_numpy(float) - lam * (
        df["int_average_bp"].to_numpy(float) - df["int_average_rp"].to_numpy(float))
    fo = (df["mode_best_classification"] == "FIRST_OVERTONE").to_numpy()
    P = np.where(fo, df["p1_o"].to_numpy(float), df["pf"].to_numpy(float))
    x = np.log10(P) - 1.0
    plx = _corrected_parallax(df, opts["apply_bias_correction"])
    perr = df["parallax_error"].to_numpy(float)
    sig_int = opts["intrinsic_scatter_mag"]

    cal = (np.isfinite(W) & np.isfinite(x) & np.isfinite(plx)
           & (plx / perr > opts["calib_parallax_over_error_min"])
           & (df["ruwe"].to_numpy(float) < opts["calib_ruwe_max"]))
    if cal.sum() < 10:
        raise RuntimeError(f"only {cal.sum()} Cepheid calibrators pass the cuts")

    def model_plx(theta, sel):
        a, bb, c = theta
        M = a + bb * x[sel] + c * fo[sel]
        return 10 ** (2.0 - 0.2 * (W[sel] - M))

    def nll(theta):
        mp = model_plx(theta, cal)
        var = perr[cal] ** 2 + (mp * 0.2 * LN10 * sig_int) ** 2
        return 0.5 * np.sum((plx[cal] - mp) ** 2 / var + np.log(var))

    res = minimize(nll, x0=[-6.0, -3.3, -0.5], method="Nelder-Mead",
                   options={"xatol": 1e-5, "fatol": 1e-6, "maxiter": 20000})
    a, bb, c = res.x
    M = a + bb * x + c * fo
    d = 10 ** (0.2 * (W - M) + 1.0) / 1e3
    sig_mag = np.hypot(sig_int, 0.02)
    lo, hi = d * 10 ** (-0.2 * sig_mag), d * 10 ** (0.2 * sig_mag)
    info = {"method": "cepheid_pw", "a": a, "b": bb, "c_first_overtone": c,
            "n_calibrators": int(cal.sum()), "wesenheit_lambda": lam, "converged": bool(res.success)}
    return d, lo, hi, info


def estimate(df, tracer_cfg, R0_kpc):
    m = tracer_cfg["distance_method"]
    if m == "parallax_bayes":
        return parallax_bayes(df, tracer_cfg["parallax_bayes"], R0_kpc)
    if m == "gspphot":
        return gspphot(df)
    if m == "external":
        return external(df, tracer_cfg["external_distances"])
    if m == "cepheid_pw":
        return cepheid_pw(df, tracer_cfg["cepheid_pw"])
    raise ValueError(f"unknown distance_method {m}")
