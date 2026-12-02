"""Mock catalogues with a known circular-velocity curve, for end-to-end tests.

Velocities are drawn so that the population obeys the same axisymmetric Jeans
equation the analysis assumes (exponential tracer density, exponential <vR^2>).
That tests the code (frames, projection, likelihood, distances, bootstrap),
not the physical validity of the Jeans assumptions.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import astropy.units as u
from astropy.coordinates import SkyCoord

from . import frames
from .compare import load_locked


def vc_truth(kind, cfg):
    if kind.startswith("flat:"):
        v0 = float(kind.split(":")[1])
        return lambda R: np.full_like(np.asarray(R, float), v0)
    if kind == "mc4":
        L = load_locked(cfg["compare"]["locked_prediction"])
        Rg, vg = L["radii_kpc"], L["v_best"]
        def f(R):
            R = np.asarray(R, float)
            inner = vg[0] + (Rg[0] - R) * 0.3  # gentle rise inward of 15 kpc (mock only)
            return np.where(R < Rg[0], inner, np.interp(R, Rg, vg))
        return f
    raise ValueError(kind)


def _to_observables(R, phi, z, vR, vphi, vz, frame):
    x, y = -R * np.cos(phi), R * np.sin(phi)
    ps = np.arctan2(y, x)
    vx = vR * np.cos(ps) + vphi * np.sin(ps)
    vy = vR * np.sin(ps) - vphi * np.cos(ps)
    g = SkyCoord(x=x * u.kpc, y=y * u.kpc, z=z * u.kpc, v_x=vx * u.km / u.s, v_y=vy * u.km / u.s,
                 v_z=vz * u.km / u.s, frame=frame)
    c = g.transform_to("icrs")
    gal = c.galactic
    return pd.DataFrame({
        "ra": c.ra.deg, "dec": c.dec.deg, "l": gal.l.deg, "b": gal.b.deg,
        "d_true": c.distance.to_value(u.kpc),
        "pmra_true": c.pm_ra_cosdec.to_value(u.mas / u.yr), "pmdec_true": c.pm_dec.to_value(u.mas / u.yr),
        "rv_true": c.radial_velocity.to_value(u.km / u.s)})


def _draw_velocities(rng, R, vc, h_R, s0, h_sig, R0, ratio_phi=0.75, ratio_z=0.6):
    sR = s0 * np.exp(-(R - R0) / (2 * h_sig)) if np.isfinite(h_sig) else np.full_like(R, s0)
    sphi, sz = ratio_phi * sR, ratio_z * sR
    term = 1 - R / h_R - (R / h_sig if np.isfinite(h_sig) else 0.0)
    mean_vphi = np.sqrt(vc**2 - sphi**2 + sR**2 * term)
    return rng.normal(0, sR), rng.normal(mean_vphi, sphi), rng.normal(0, sz)


def giants(cfg, n=40000, truth="mc4", seed=1, R_range=(6, 32), outlier_frac=0.02):
    rng = np.random.default_rng(seed)
    frame = frames.galcen_frame(cfg["solar"])
    R = rng.uniform(*R_range, n)
    phi = np.radians(rng.uniform(-30, 30, n))
    z = rng.normal(0, 0.3, n)
    vc = vc_truth(truth, cfg)(R)
    jc = cfg["tracers"]["giants"]["jeans"]
    vR, vphi, vz = _draw_velocities(rng, R, vc, jc["tracer_scale_length_kpc"], 35.0, 21.0, cfg["solar"]["R0_kpc"])
    out = rng.random(n) < outlier_frac
    vR[out], vphi[out], vz[out] = rng.normal(0, 150, (3, out.sum()))
    df = _to_observables(R, phi, z, vR, vphi, vz, frame)
    frac = np.clip(0.05 + 0.008 * df["d_true"], 0.05, 0.22)
    d_obs = df["d_true"] * np.exp(rng.normal(0, frac))
    epm = rng.uniform(0.015, 0.05, n)
    erv = rng.uniform(0.8, 3.0, n)
    df = df.assign(
        source_id=np.arange(n, dtype=np.int64) + 10**15,
        parallax=1 / df["d_true"] + rng.normal(0, 0.02, n), parallax_error=0.02, tentative_parallax_bias=0.0,
        pmra=df["pmra_true"] + rng.normal(0, epm), pmra_error=epm,
        pmdec=df["pmdec_true"] + rng.normal(0, epm), pmdec_error=epm, pmra_pmdec_corr=0.0,
        radial_velocity=df["rv_true"] + rng.normal(0, erv), radial_velocity_error=erv, ruwe=1.0,
        R_true=R, is_outlier=out)
    ext = pd.DataFrame({"source_id": df["source_id"], "dist_pc": 1e3 * d_obs,
                        "dist_lo_pc": 1e3 * d_obs * np.exp(-frac), "dist_hi_pc": 1e3 * d_obs * np.exp(frac)})
    return df, ext


def cepheids(cfg, n=4000, truth="mc4", seed=2, R_range=(6, 32), pw=(-5.95, -3.30, -0.55)):
    rng = np.random.default_rng(seed)
    frame = frames.galcen_frame(cfg["solar"])
    R = rng.uniform(*R_range, n)
    phi = np.radians(rng.uniform(-60, 60, n))
    z = rng.normal(0, 0.15, n)
    vc = vc_truth(truth, cfg)(R)
    jc = cfg["tracers"]["cepheids"]["jeans"]
    vR, vphi, vz = _draw_velocities(rng, R, vc, jc["tracer_scale_length_kpc"], 12.0, np.inf, cfg["solar"]["R0_kpc"])
    df = _to_observables(R, phi, z, vR, vphi, vz, frame)
    fo = rng.random(n) < 0.3
    logP = np.where(fo, rng.uniform(0.0, 0.8, n), rng.uniform(0.3, 1.6, n))
    a, b, c = pw
    MW = a + b * (logP - 1) + c * fo
    W = MW + 5 * np.log10(df["d_true"] * 1e3) - 5 + rng.normal(0, 0.08, n)
    G = W + 1.90 * 1.0
    eplx = np.clip(0.01 * 10 ** (0.2 * (G - 13)), 0.01, 0.4)
    epm = np.clip(0.01 * 10 ** (0.2 * (G - 13)), 0.01, 0.4)
    has_rv = rng.random(n) < np.where(G < 12, 1.0, np.exp(-(G - 12) / 1.2))
    rv = np.where(has_rv, df["rv_true"] + rng.normal(0, 1.0, n), np.nan)
    df = df.assign(
        source_id=np.arange(n, dtype=np.int64) + 2 * 10**15,
        parallax=1 / df["d_true"] + rng.normal(0, eplx), parallax_error=eplx, tentative_parallax_bias=0.0,
        pmra=df["pmra_true"] + rng.normal(0, epm), pmra_error=epm,
        pmdec=df["pmdec_true"] + rng.normal(0, epm), pmdec_error=epm, pmra_pmdec_corr=0.0,
        radial_velocity=np.nan, radial_velocity_error=np.nan, ruwe=1.0,
        average_rv=rv, average_rv_error=np.where(has_rv, 1.0, np.nan),
        pf=np.where(fo, np.nan, 10**logP), p1_o=np.where(fo, 10**logP, np.nan),
        mode_best_classification=np.where(fo, "FIRST_OVERTONE", "FUNDAMENTAL"),
        type_best_classification="DCEP",
        int_average_g=G, int_average_bp=G + 0.4, int_average_rp=G - 0.6, metallicity=np.nan,
        R_true=R)
    return df
