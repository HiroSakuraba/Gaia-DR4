"""Turn a tracer catalogue into a binned circular-velocity curve with bootstrap errors."""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import distances, frames, kinematics

RV_FLOOR_KMS = 1.0


def _measurements(df, tracer):
    pmra = df["pmra"].to_numpy(float)
    pmdec = df["pmdec"].to_numpy(float)
    epa = df["pmra_error"].to_numpy(float)
    epd = df["pmdec_error"].to_numpy(float)
    rho = np.nan_to_num(df["pmra_pmdec_corr"].to_numpy(float))
    rv = df["radial_velocity"].to_numpy(float).copy()
    erv = df["radial_velocity_error"].to_numpy(float).copy()
    if tracer == "cepheids" and "average_rv" in df:
        arv = df["average_rv"].to_numpy(float)
        aerr = df["average_rv_error"].to_numpy(float)
        use = np.isfinite(arv) & np.isfinite(aerr)
        rv[use], erv[use] = arv[use], aerr[use]  # pulsation-averaged systemic RV
    has_rv = np.isfinite(rv) & np.isfinite(erv)
    erv = np.where(has_rv, np.hypot(erv, RV_FLOOR_KMS), 1.0)
    obs = np.stack([pmra, pmdec, np.where(has_rv, rv, 0.0)], -1)
    C = np.zeros((len(df), 3, 3))
    C[:, 0, 0] = epa**2
    C[:, 1, 1] = epd**2
    C[:, 0, 1] = C[:, 1, 0] = rho * epa * epd
    C[:, 2, 2] = erv**2
    return obs, C, has_rv


def prepare(df, tracer, tcfg, cfg):
    """Distances + quality cuts that do not depend on the distance draw."""
    d, lo, hi, dinfo = distances.estimate(df, tcfg, cfg["solar"]["R0_kpc"])
    obs, C, has_rv = _measurements(df, tracer)
    keep = np.isfinite(d) & np.isfinite(lo) & np.isfinite(hi) & (d > 0)
    keep &= np.isfinite(obs[:, :2]).all(1) & np.isfinite(C[:, :2, :2]).all((1, 2))
    cuts = tcfg["cuts"]
    if "max_frac_dist_err" in cuts:
        keep &= 0.5 * (hi - lo) / d < cuts["max_frac_dist_err"]
    if tcfg["distance_method"] == "parallax_bayes":
        pb = tcfg["parallax_bayes"]
        plx = distances._corrected_parallax(df, pb["apply_bias_correction"])
        keep &= plx / df["parallax_error"].to_numpy(float) >= pb.get("min_parallax_over_error", 0.0)
    if "ruwe_max" in cuts:
        keep &= df["ruwe"].to_numpy(float) < cuts["ruwe_max"]
    sigma_ln = np.where(keep, 0.5 * np.log(np.where(keep, hi / lo, 1.0)), 0.0)
    pw = dinfo.pop("_pw_inputs", None)
    return {
        "pw": pw, "keep": keep,
        "ra": df["ra"].to_numpy(float)[keep], "dec": df["dec"].to_numpy(float)[keep],
        "d": d[keep], "sigma_ln": sigma_ln[keep],
        "obs": obs[keep], "C": C[keep], "has_rv": has_rv[keep],
        "source_id": df["source_id"].to_numpy()[keep],
        "dist_info": dinfo, "n_input": int(len(df)), "n_after_quality": int(keep.sum()),
    }


def _binned_curve(P, d, idx, tcfg, cfg, frame, x0s=None):
    x, y, z, R, phi = frames.positions(P["ra"][idx], P["dec"][idx], d, frame)
    cuts = tcfg["cuts"]
    lo_w, hi_w = np.radians(cuts["phi_wedge_deg"])
    sel = (np.abs(z) < cuts["abs_z_max_kpc"]) & (phi >= lo_w) & (phi <= hi_w)
    J, b = frames.observable_map(x[sel], y[sel], z[sel], frame)
    obs, C, has_rv = P["obs"][idx][sel], P["C"][idx][sel], P["has_rv"][idx][sel]
    Rs = R[sel]
    edges = np.asarray(cfg["kinematics"]["R_bins_kpc"], float)
    rows = []
    for k in range(len(edges) - 1):
        m = (Rs >= edges[k]) & (Rs < edges[k + 1])
        row = {"R_lo": edges[k], "R_hi": edges[k + 1], "n": int(m.sum()),
               "n_6d": int((m & has_rv).sum()), "R_med": float(np.median(Rs[m])) if m.any() else np.nan}
        if m.sum() >= cfg["kinematics"]["min_stars_per_bin"]:
            groups = kinematics.split_groups(J[m], b[m], obs[m], C[m], has_rv[m])
            x0 = None if x0s is None else x0s.get(k)
            row.update(kinematics.fit_bin(groups, cfg["kinematics"], x0))
        rows.append(row)
    tab = pd.DataFrame(rows)
    for col in ("vR", "vphi", "vz", "sR", "sphi", "sz", "f_out"):
        if col not in tab:
            tab[col] = np.nan
    jc = tcfg["jeans"]
    vc, h_sig = kinematics.jeans_vc(tab["R_med"], tab["vR"], tab["vphi"], tab["sR"], tab["sphi"],
                                    np.where(tab["vphi"].notna(), tab["n"], 0),
                                    jc["tracer_scale_length_kpc"], jc["sigma_scale_length_kpc"])
    tab["vc"] = vc
    return tab, h_sig


def analyse(df, tracer, cfg, progress=print):
    tcfg = cfg["tracers"][tracer]
    frame = frames.galcen_frame(cfg["solar"])
    P = prepare(df, tracer, tcfg, cfg)
    n = len(P["d"])
    progress(f"[{tracer}] {P['n_input']} input, {n} after quality cuts, "
             f"{int(P['has_rv'].sum())} with RV; distances: {P['dist_info']}")
    all_idx = np.arange(n)
    tab, h_sig = _binned_curve(P, P["d"], all_idx, tcfg, cfg, frame)
    x0s = {k: r["x"] for k, r in tab.iterrows() if isinstance(r.get("x"), np.ndarray)}

    rng = np.random.default_rng(cfg["kinematics"]["seed"])
    B = cfg["kinematics"]["n_bootstrap"]
    boot = np.full((B, len(tab)), np.nan)
    boot_vphi = np.full((B, len(tab)), np.nan)
    for i in range(B):
        idx = rng.integers(0, n, n)
        d0 = P["d"]
        if P["pw"] is not None:
            # Refit the period-Wesenheit relation on resampled calibrators and apply
            # it to the whole catalogue, so coefficient uncertainty (coherent
            # distance-scale shifts) reaches the velocity errors.
            pw = P["pw"]
            cal = rng.choice(pw["cal_idx"], len(pw["cal_idx"]), replace=True)
            coeffs, _ = distances.fit_pw(pw, cal, x0=(P["dist_info"]["a"], P["dist_info"]["b"],
                                                     P["dist_info"]["c_first_overtone"]))
            d0 = distances.pw_distance(pw, coeffs)[P["keep"]]
        d = d0[idx] * np.exp(rng.normal(0, 1, n) * P["sigma_ln"][idx])
        t, _ = _binned_curve(P, d, idx, tcfg, cfg, frame, x0s)
        boot[i] = t["vc"].to_numpy()
        boot_vphi[i] = t["vphi"].to_numpy()
        if (i + 1) % max(1, B // 10) == 0:
            progress(f"[{tracer}] bootstrap {i + 1}/{B}")
    with np.errstate(all="ignore"):
        tab["vc_lo"] = np.nanpercentile(boot, 16, axis=0)
        tab["vc_hi"] = np.nanpercentile(boot, 84, axis=0)
        tab["vc_err"] = 0.5 * (tab["vc_hi"] - tab["vc_lo"])
        tab["vphi_err"] = np.nanstd(boot_vphi, axis=0)
    tab = tab.drop(columns=["x"], errors="ignore")
    return {"tracer": tracer, "table": tab, "h_sigma_kpc": h_sig,
            "dist_info": P["dist_info"], "n_input": P["n_input"],
            "n_after_quality": P["n_after_quality"], "n_with_rv": int(P["has_rv"].sum())}
