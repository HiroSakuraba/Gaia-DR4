"""Score measured curves against the locked MC4 prediction.

The locked prediction is mw_calibrated_prediction.json from
mstg_mw_prediction_2026-10-09.zip (HiroSakuraba/mstg-mw-prediction, lock commit
0b25f72, zip SHA-256 bcc9eb6d...). Its own SHA-256, as listed in the zip's
SHA256SUMS, is checked on every load.
"""
from __future__ import annotations

import hashlib
import json

import numpy as np
import pandas as pd

from .config import resolve

LOCKED_SHA256 = "d7566d45aa042ce25e22f4ac1503ffc53d6da8c8ac61383b4da737996f3ff2e8"
LOCK_COMMIT = "0b25f724fed912ac561e08b47c96aac24eee925b"
LOCK_ZIP_SHA256 = "bcc9eb6dfb25030869205588bcc0963b2cbb2e28e33b287c5af78def02f060cd"


def load_locked(path):
    p = resolve(path)
    raw = p.read_bytes()
    h = hashlib.sha256(raw).hexdigest()
    if h != LOCKED_SHA256:
        raise RuntimeError(f"locked prediction hash mismatch: {h} != {LOCKED_SHA256}")
    j = json.loads(raw)
    return {k: np.asarray(j[k], float) for k in ("radii_kpc", "v_lo", "v_best", "v_hi")}


def predict(locked, R):
    R = np.asarray(R, float)
    v = np.interp(R, locked["radii_kpc"], locked["v_best"], left=np.nan, right=np.nan)
    half = 0.5 * (np.interp(R, locked["radii_kpc"], locked["v_hi"], left=np.nan, right=np.nan)
                  - np.interp(R, locked["radii_kpc"], locked["v_lo"], left=np.nan, right=np.nan))
    return v, half


def _points(results, sys_floor):
    rows = []
    for r in results:
        t = r["table"]
        ok = np.isfinite(t["vc"]) & np.isfinite(t["vc_err"])
        for _, row in t[ok].iterrows():
            rows.append({"tracer": r["tracer"], "R": row["R_med"], "vc": row["vc"],
                         "err": float(np.hypot(row["vc_err"], sys_floor)), "n": row["n"]})
    return pd.DataFrame(rows, columns=["tracer", "R", "vc", "err", "n"])


def _linear_fit(pts, R_lo=20.0, R_hi=30.0, R_ref=25.0):
    s = pts[(pts["R"] >= R_lo) & (pts["R"] <= R_hi)]
    if len(s) < 2:
        return None
    A = np.stack([np.ones(len(s)), s["R"] - R_ref], 1)
    w = 1 / s["err"].to_numpy() ** 2
    cov = np.linalg.inv(A.T @ (A * w[:, None]))
    a, slope = cov @ (A.T @ (w * s["vc"].to_numpy()))
    chi2 = float(np.sum(w * (s["vc"].to_numpy() - A @ np.array([a, slope])) ** 2))
    return {"n_points": int(len(s)), "v25": float(a), "v25_err": float(np.sqrt(cov[0, 0])),
            "slope": float(slope), "slope_err": float(np.sqrt(cov[1, 1])),
            "corr": float(cov[0, 1] / np.sqrt(cov[0, 0] * cov[1, 1])), "chi2": chi2, "dof": int(len(s) - 2)}


def criteria(fit):
    """Locked falsification criteria for Gaia DR4 disc tracers (PREDICTION.md):
      C1: MC4 fails if the 20-30 kpc curve is flat at >= 215 km/s
      C2: MC4 fails if the curve falls below 185 km/s at 25 kpc

    The lock does not define 'flat' or the confidence level. Operationalised
    here (an analysis choice, not part of the lock) as a straight-line fit over
    20-30 kpc, v(R) = v25 + s (R - 25), with 95% intervals:
      C1 triggered if  v25 - 1.96 sigma >= 215  and  s + 1.96 sigma_s >= 0
      C2 triggered if  v25 + 1.96 sigma < 185
    """
    if fit is None:
        return {"C1": "insufficient data", "C2": "insufficient data"}
    z = 1.96
    v_lo, v_hi = fit["v25"] - z * fit["v25_err"], fit["v25"] + z * fit["v25_err"]
    s_hi = fit["slope"] + z * fit["slope_err"]
    return {"C1_flat_ge_215": "TRIGGERED (MC4 fails)" if (v_lo >= 215 and s_hi >= 0) else "not triggered",
            "C2_below_185_at_25": "TRIGGERED (MC4 fails)" if v_hi < 185 else "not triggered",
            "v25_95": [round(v_lo, 1), round(v_hi, 1)],
            "slope_95": [round(fit["slope"] - z * fit["slope_err"], 2), round(s_hi, 2)]}


def score(results, cfg):
    locked = load_locked(cfg["compare"]["locked_prediction"])
    pts = _points(results, cfg["compare"]["sys_floor_kms"])
    vpred, half = predict(locked, pts["R"])
    pts["v_pred"] = vpred
    pts["pull"] = (pts["vc"] - vpred) / np.hypot(pts["err"], half)
    pred_slope = float((np.interp(30, locked["radii_kpc"], locked["v_best"])
                        - np.interp(20, locked["radii_kpc"], locked["v_best"])) / 10.0)
    out = {"lock": {"commit": LOCK_COMMIT, "zip_sha256": LOCK_ZIP_SHA256, "json_sha256": LOCKED_SHA256},
           "predicted_v25": float(np.interp(25, locked["radii_kpc"], locked["v_best"])),
           "predicted_slope_20_30": round(pred_slope, 3), "by_tracer": {}}
    groups = {t: pts[pts["tracer"] == t] for t in pts["tracer"].unique()}
    groups["combined"] = pts
    for name, g in groups.items():
        dom = g[np.isfinite(g["pull"])]
        fit = _linear_fit(g)
        out["by_tracer"][name] = {
            "n_points_R_ge_15": int(len(dom)),
            "chi2_vs_MC4": round(float(np.sum(dom["pull"] ** 2)), 2),
            "fit_20_30": fit, "criteria": criteria(fit)}
    return out, pts
