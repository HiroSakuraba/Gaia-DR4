"""Published Milky Way circular-velocity curves, for overlay and for scoring
against the locked MC4 criteria.

Each curve lives in literature/<name>.csv: '# key: value' provenance lines
(citation, arXiv id, DOI, which table, SHA-256 of the LaTeX source it was
extracted from, what the error bars include), then R_kpc, vc_kms,
err_minus_kms, err_plus_kms.

The curves use each paper's own solar parameters and are shown as published.
They are not independent: Jiao et al. (2023) reanalyse the Wang et al. (2023)
Gaia DR3 sample, and Ou et al. (2024) extend the Eilers et al. (2019) APOGEE
method. They are scored one at a time, never combined.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import compare
from .config import resolve

LABELS = {"eilers2019": "Eilers et al. 2019", "ou2024": "Ou et al. 2024",
          "jiao2023": "Jiao et al. 2023", "wang2023": "Wang et al. 2023"}


def load_one(path):
    meta, body = {}, []
    for line in open(path):
        if line.startswith("#"):
            k, _, v = line[1:].partition(":")
            meta[k.strip()] = v.strip()
        elif line.strip():
            body.append(line)
    from io import StringIO
    df = pd.read_csv(StringIO("".join(body)))
    return meta, df


def load_all(cfg):
    lc = cfg["literature"]
    d = resolve(lc["dir"])
    out = []
    for name in lc["curves"]:
        meta, df = load_one(d / f"{name}.csv")
        out.append({"name": name, "label": LABELS.get(name, name), "meta": meta, "data": df})
    return out


def sys_fraction(name, R, cfg):
    """Piecewise systematic fraction from the config: [[R_from, frac], ...]."""
    table = cfg["literature"]["sys_fraction"].get(name, [[0, 0.0]])
    R = np.asarray(R, float)
    frac = np.zeros_like(R)
    for r0, f in sorted(table):
        frac = np.where(R >= r0, f, frac)
    return frac


def points(curve, cfg, with_sys):
    df = curve["data"]
    err = 0.5 * (df["err_minus_kms"] + df["err_plus_kms"])
    if with_sys:
        err = np.hypot(err, sys_fraction(curve["name"], df["R_kpc"], cfg) * df["vc_kms"])
    return pd.DataFrame({"R": df["R_kpc"], "vc": df["vc_kms"], "err": err})


def score(cfg):
    locked = compare.load_locked(cfg["compare"]["locked_prediction"])
    out = {}
    for c in load_all(cfg):
        res = {"citation": c["meta"].get("citation"), "doi": c["meta"].get("doi"),
               "errors": c["meta"].get("errors")}
        for mode, with_sys in (("as_published", False), ("with_quoted_systematics", True)):
            pts = points(c, cfg, with_sys)
            vp, half = compare.predict(locked, pts["R"])
            dom = np.isfinite(vp)
            pull = (pts["vc"] - vp) / np.hypot(pts["err"], half)
            fit = compare._linear_fit(pts)
            res[mode] = {"n_points_R_ge_15": int(dom.sum()),
                         "chi2_vs_MC4_R_ge_15": round(float(np.nansum(pull[dom] ** 2)), 2),
                         "fit_20_30": fit, "criteria": compare.criteria(fit)}
        out[c["name"]] = res
    return out


def markdown_table(sc):
    rows = ["| Curve | Errors | v(25 kpc), 95% | slope 20-30 kpc, 95% | C1 | C2 | chi2 vs MC4 (R>=15) |",
            "|---|---|---|---|---|---|---|"]
    for name, r in sc.items():
        for mode in ("as_published", "with_quoted_systematics"):
            m = r[mode]
            crit = m["criteria"]
            if m["fit_20_30"] is None:
                rows.append(f"| {LABELS.get(name, name)} | {mode} | n/a | n/a | n/a | n/a | {m['chi2_vs_MC4_R_ge_15']} |")
                continue
            f = m["fit_20_30"]
            rows.append(
                f"| {LABELS.get(name, name)} | {mode.replace('_', ' ')} | {f['v25']:.1f} [{crit['v25_95'][0]}, {crit['v25_95'][1]}] "
                f"| {f['slope']:.2f} [{crit['slope_95'][0]}, {crit['slope_95'][1]}] "
                f"| {crit['C1_flat_ge_215'].split(' ')[0]} | {crit['C2_below_185_at_25'].split(' ')[0]} "
                f"| {m['chi2_vs_MC4_R_ge_15']} / {m['n_points_R_ge_15']} |")
    return "\n".join(rows)
