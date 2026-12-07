"""Test the locked MC4 model on M31 and M33 (galaxies outside its SPARC fit).

For each galaxy and each published stellar-mass choice ("variant"):
  * zero_parameter: MC4 with the published baryon model, nothing fitted.
  * inner_calibrated: one stellar-mass scale factor fitted on R <= 2.2 R_d of the
    primary curve (gas fixed), then the outer curve is predicted. The
    "all_baryons" flavour scales gas too, as the Milky Way lock did.
Scores: chi^2 inside and outside the calibration radius against the primary
curve, chi^2 against the cross-check curve, and the mean outer residual.
"""
from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

from . import baryons, mc4
from .config import resolve

DATA = "external_galaxies/data"


def load_cfg(path=None):
    return yaml.safe_load(open(resolve(path or "external_galaxies/galaxies.yaml")))


def read_table(name):
    return pd.read_csv(resolve(f"{DATA}/{name}"), comment="#")


class BaryonModel:
    """Unit-scale Newtonian component curves; scaling a mass scales its v^2 linearly."""

    def __init__(self, g, variant, defaults):
        self.g, self.variant = g, variant
        he = defaults["helium_factor"]
        self.h = defaults["disc_softening_kpc"]
        st = g["stars"]
        if "tabulated" in st:
            t = read_table(st["tabulated"]["file"])
            self.Rs, self.sig_s = t["R_kpc"].to_numpy(), t[st["tabulated"]["column"]].to_numpy() * st["variants"][variant]
            self.M_star = baryons.ring_masses(self.Rs, self.sig_s)[1].sum()
            self.kind = "tabulated"
        else:
            v = st["variants"][variant]
            self.Mb, self.Md = float(v["bulge_msun"]), float(v["disc_msun"])
            self.M_star = self.Mb + self.Md
            self.kind = "bulge_disc"
        gh = g["gas"]["hi"]
        t = read_table(gh["file"])
        self.Rg = t["R_kpc"].to_numpy()
        hi = t[gh["column"]].to_numpy()
        M_hi = baryons.ring_masses(self.Rg, hi)[1].sum()
        h2 = g["gas"]["h2"]
        if h2["profile"] == "exponential":
            h2s = h2["sigma0_msun_pc2"] * np.exp(-self.Rg / h2["scale_kpc"])
        else:  # scaled_hi
            h2s = hi * float(h2["total_msun"]) / M_hi
        self.sig_g = he * (hi + h2s)
        self.M_gas = baryons.ring_masses(self.Rg, self.sig_g)[1].sum()
        dsl = g["disc_scale_length_kpc"]
        self.Rd = (baryons.exp_scale_length(self.Rs, self.sig_s, *dsl["fit_to_stellar_profile"])
                   if "fit_to_stellar_profile" in dsl else float(dsl["value"]))

    def components(self, R):
        R = np.asarray(R, float)
        if self.kind == "tabulated":
            vb, vd = np.zeros_like(R), baryons.disc_v2_tabulated(R, self.Rs, self.sig_s, self.h)
        else:
            st = self.g["stars"]
            vb = baryons.sersic_bulge_v2(R, self.Mb, st["bulge"]["Re_kpc"], st["bulge"]["n"])
            vd = baryons.exp_disc_v2(R, self.Md, st["disc"]["Rd_kpc"])
        vg = baryons.disc_v2_tabulated(R, self.Rg, self.sig_g, self.h)
        return vb, vd, vg

    def mc4(self, R, s_star=1.0, s_gas=1.0, comps=None):
        vb, vd, vg = comps if comps is not None else self.components(R)
        v, obs = mc4.vcirc(R, s_star * vb, s_star * vd, s_gas * vg, s_star * self.M_star, s_gas * self.M_gas,
                           self.Rd, self.g["label"])
        return v, obs

    def newton(self, R, s_star=1.0, s_gas=1.0, comps=None):
        vb, vd, vg = comps if comps is not None else self.components(R)
        return np.sqrt(np.clip(s_star * (vb + vd) + s_gas * vg, 0, None))


def _binned(df, width, R_min=0.0):
    df = df[df["R_kpc"] >= R_min].dropna(subset=["v_kms", "err_kms"])
    if not width:
        return df[["R_kpc", "v_kms", "err_kms"]].reset_index(drop=True)
    b = np.floor(df["R_kpc"] / width)
    g = df.groupby(b)
    # Points are sampled far more finely than the resolution and are correlated,
    # so the bin error is the typical point error, not divided by sqrt(N).
    return pd.DataFrame({"R_kpc": g["R_kpc"].mean(), "v_kms": g["v_kms"].mean(),
                         "err_kms": g["err_kms"].apply(lambda e: float(np.sqrt(np.mean(e**2))))}).reset_index(drop=True)


def _chi2(v_obs, err, v_mod):
    r = (v_obs - v_mod) / err
    return float(np.sum(r**2)), int(len(r))


def calibrate(model, R, v, e, scale_gas, grid=np.linspace(0.2, 3.0, 281)):
    comps = model.components(R)
    chis = []
    for s in grid:
        vm, _ = model.mc4(R, s, s if scale_gas else 1.0, comps)
        chis.append(_chi2(v, e, vm)[0])
    chis = np.array(chis)
    i = int(np.argmin(chis))
    ok = grid[chis <= chis[i] + 1.0]
    return {"s_best": float(grid[i]), "s_1sigma": [float(ok.min()), float(ok.max())], "chi2_inner": float(chis[i]),
            "at_grid_edge": bool(i in (0, len(grid) - 1))}


def score_one(model, prim, crosses, R_in, s_star, s_gas):
    out = {}
    comps = model.components(prim["R_kpc"])
    vm, obs = model.mc4(prim["R_kpc"].to_numpy(), s_star, s_gas, comps)
    vn = model.newton(prim["R_kpc"], s_star, s_gas, comps)
    Rp = prim["R_kpc"].to_numpy()
    half = 0.5 * Rp.max()
    bands = {"inner": Rp <= R_in, "outer": Rp > R_in,
             "mid": (Rp > R_in) & (Rp <= half), "far": Rp > max(half, R_in)}
    for name, msk in bands.items():
        if msk.any():
            c, n = _chi2(prim["v_kms"].to_numpy()[msk], prim["err_kms"].to_numpy()[msk], vm[msk])
            resid = float(np.mean(prim["v_kms"].to_numpy()[msk] - vm[msk]))
            out[f"primary_{name}"] = {"R_range_kpc": [round(float(Rp[msk].min()), 2), round(float(Rp[msk].max()), 2)],
                                      "chi2": round(c, 1), "n": n, "mean_resid_obs_minus_mc4_kms": round(resid, 1)}
    out["primary_newtonian_baryons_chi2"] = round(_chi2(prim["v_kms"].to_numpy(), prim["err_kms"].to_numpy(), vn)[0], 1)
    for lab, cdf in crosses.items():
        vc, _ = model.mc4(cdf["R_kpc"].to_numpy(), s_star, s_gas)
        c, n = _chi2(cdf["v_kms"].to_numpy(), cdf["err_kms"].to_numpy(), vc)
        far = cdf["R_kpc"].to_numpy() > 0.5 * cdf["R_kpc"].max()
        out[f"crosscheck: {lab}"] = {"chi2": round(c, 1), "n": n,
                                     "far_half_mean_resid_obs_minus_mc4_kms": round(float(np.mean((cdf["v_kms"].to_numpy() - vc)[far])), 1)}
    out["observables"] = {k: round(v, 3) for k, v in obs.items()}
    out["M_star_msun"] = float(f"{s_star * model.M_star:.3g}")
    out["M_gas_msun"] = float(f"{s_gas * model.M_gas:.3g}")
    return out


def run(cfg=None, out_dir="results/external"):
    cfg = cfg or load_cfg()
    d = cfg["defaults"]
    out = resolve(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    results = {}
    for key, g in cfg["galaxies"].items():
        prim = read_table(g["primary"]["file"]).dropna(subset=["v_kms", "err_kms"]).reset_index(drop=True)
        crosses = {c["label"]: _binned(read_table(c["file"]), c.get("bin_kpc"), c.get("R_min_kpc", 0.0))
                   for c in g["crosschecks"]}
        gres = {"label": g["label"], "primary": g["primary"]["label"], "variants": {}}
        curves = {}
        for var in g["stars"]["variants"]:
            model = BaryonModel(g, var, d)
            R_in = d["inner_R_max_rd"] * model.Rd
            R_in_alt = d["inner_R_max_rd_alt"] * model.Rd
            vres = {"R_d_kpc": round(model.Rd, 3), "inner_R_max_kpc": round(R_in, 2),
                    "zero_parameter": score_one(model, prim, crosses, R_in, 1.0, 1.0)}
            curves[(var, "zero_parameter")] = (model, 1.0, 1.0)
            inner = prim[prim["R_kpc"] <= R_in]
            if len(inner) >= 2:
                for flavour, sg in (("stars_only", False), ("all_baryons", True)):
                    cal = calibrate(model, inner["R_kpc"].to_numpy(), inner["v_kms"].to_numpy(), inner["err_kms"].to_numpy(), sg)
                    s = cal["s_best"]
                    sc = score_one(model, prim, crosses, R_in, s, s if sg else 1.0)
                    vres[f"inner_calibrated_{flavour}"] = {"calibration": cal, **sc}
                    if flavour == "stars_only":
                        curves[(var, "inner_calibrated")] = (model, s, 1.0)
                alt = prim[prim["R_kpc"] <= R_in_alt]
                cal = calibrate(model, alt["R_kpc"].to_numpy(), alt["v_kms"].to_numpy(), alt["err_kms"].to_numpy(), False)
                vres["inner_calibrated_stars_only_3Rd"] = {"calibration": cal,
                                                          **score_one(model, prim, crosses, R_in_alt, cal["s_best"], 1.0)}
            gres["variants"][var] = vres
        results[key] = gres
        _plot(key, g, prim, crosses, curves, d, out / f"{key}_mc4.png")
    (out / "score.json").write_text(json.dumps(results, indent=1))
    (out / "score.md").write_text(markdown(results) + "\n")
    return results


def _plot(key, g, prim, crosses, curves, d, path):
    fig, ax = plt.subplots(figsize=(8, 5))
    rmax = float(prim["R_kpc"].max()) * 1.05
    R = np.linspace(0.2 if key == "m33" else 1.0, rmax, 160)
    for lab, c in crosses.items():
        ax.errorbar(c["R_kpc"], c["v_kms"], yerr=c["err_kms"], ls="none", marker="o", mfc="white", ms=3.5,
                    color="#888", elinewidth=0.7, capsize=1.5, label=lab)
    ax.errorbar(prim["R_kpc"], prim["v_kms"], yerr=prim["err_kms"], ls="none", marker="o", ms=4, color="k",
                elinewidth=0.9, capsize=1.5, label=g["primary"]["label"], zorder=5)
    colours = ["#2b6cb0", "#c05621", "#3f8f5a"]
    R_in = None
    for i, var in enumerate(g["stars"]["variants"]):
        col = colours[i % len(colours)]
        model, _, _ = curves[(var, "zero_parameter")]
        comps = model.components(R)
        R_in = d["inner_R_max_rd"] * model.Rd
        ax.plot(R, model.newton(R, comps=comps), color=col, lw=1, ls=":", label=f"Newtonian baryons ({var})")
        ax.plot(R, model.mc4(R, comps=comps)[0], color=col, lw=2, label=f"MC4 zero-parameter ({var})")
        if (var, "inner_calibrated") in curves:
            _, s, sg = curves[(var, "inner_calibrated")]
            ax.plot(R, model.mc4(R, s, sg, comps)[0], color=col, lw=1.6, ls="--",
                    label=f"MC4 inner-calibrated ({var}, M* x{s:.2f})")
    if R_in:
        ax.axvline(R_in, color="0.5", lw=0.8, ls="-.")
        ax.text(R_in, 5, " calibration edge (2.2 $R_d$)", fontsize=7, color="0.4", va="bottom")
    ax.set_xlim(0, rmax)
    ax.set_ylim(0, None)
    ax.set_xlabel("Galactocentric radius R [kpc]")
    ax.set_ylabel("Circular speed [km/s]")
    ax.set_title(f"{g['label']}: locked MSTG/RNG MC4 (not fitted to {g['label']})", fontsize=11)
    ax.legend(fontsize=7, loc="lower right", frameon=False)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def markdown(results):
    rows = ["| Galaxy | Stellar masses | Protocol | M* [Msun] | chi2 inner / n | chi2 outer / n | mean resid mid | mean resid far | cross-check chi2 / n (far-half resid) |",
            "|---|---|---|---|---|---|---|---|---|"]
    for key, g in results.items():
        for var, v in g["variants"].items():
            for proto in ("zero_parameter", "inner_calibrated_stars_only", "inner_calibrated_all_baryons",
                          "inner_calibrated_stars_only_3Rd"):
                if proto not in v:
                    continue
                p = v[proto]
                cc = [x for k, x in p.items() if k.startswith("crosscheck")]
                cs = "; ".join(f"{c['chi2']} / {c['n']} ({c['far_half_mean_resid_obs_minus_mc4_kms']:+.1f})" for c in cc)
                pi, po = p.get("primary_inner", {}), p.get("primary_outer", {})
                pm, pf = p.get("primary_mid", {}), p.get("primary_far", {})
                lab = proto.replace("_", " ")
                if "calibration" in p:
                    lab += f" (scale {p['calibration']['s_best']:.2f})"
                f = lambda b: (f"{b['mean_resid_obs_minus_mc4_kms']:+.1f} km/s ({b['R_range_kpc'][0]:g}-{b['R_range_kpc'][1]:g})" if b else "-")
                rows.append(f"| {g['label']} | {var} | {lab} | {p['M_star_msun']:.3g} | {pi.get('chi2','-')} / {pi.get('n','-')} "
                            f"| {po.get('chi2','-')} / {po.get('n','-')} | {f(pm)} | {f(pf)} | {cs} |")
    return "\n".join(rows)
