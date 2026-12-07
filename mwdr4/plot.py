from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

STYLE = {"giants": dict(marker="o", color="#2b6cb0", label="DR4 red giants (Jeans)"),
         "cepheids": dict(marker="s", color="#c05621", label="DR4 classical Cepheids")}

# Published curves: open markers in muted colours so DR4 points stay on top.
LIT_STYLE = {"eilers2019": dict(marker="o", color="#4a7fb5"),
             "ou2024": dict(marker="D", color="#3f8f5a"),
             "jiao2023": dict(marker="^", color="#c0504d"),
             "wang2023": dict(marker="v", color="#9b59b6")}


def curve_plot(results, locked, path, literature=None,
               title="Gaia DR4 vs locked MSTG/RNG MC4 prediction", xlim=(5, 52)):
    fig, ax = plt.subplots(figsize=(8, 5))
    R = locked["radii_kpc"]
    ax.fill_between(R, locked["v_lo"], locked["v_hi"], color="0.6", alpha=0.5, lw=0)
    ax.plot(R, locked["v_best"], color="k", lw=1.8, label="MC4, locked 2026-10-09", zorder=5)
    ax.axhline(215, color="0.5", ls=":", lw=1)
    ax.plot([24.6, 25.4], [185, 185], color="#b7791f", lw=2.5, solid_capstyle="butt",
            label="C2 threshold (185 at 25 kpc)", zorder=6)
    ax.axvspan(20, 30, color="#f6e05e", alpha=0.12, lw=0, label="DR4 falsification window")
    for i, c in enumerate(literature or []):
        d = c["data"]
        st = LIT_STYLE.get(c["name"], dict(marker="o", color="0.4"))
        dx = (i - 1.5) * 0.08  # small horizontal offsets so overlapping bars stay readable
        ax.errorbar(d["R_kpc"] + dx, d["vc_kms"], yerr=[d["err_minus_kms"], d["err_plus_kms"]],
                    ls="none", capsize=1.5, ms=4, mfc="white", mew=1.0, elinewidth=0.8, alpha=0.85,
                    label=f"{c['label']} (published)", **st)
    for r in results:
        t = r["table"]
        ok = np.isfinite(t["vc"])
        st = STYLE.get(r["tracer"], dict(marker="^", color="0.3", label=r["tracer"]))
        ax.errorbar(t["R_med"][ok], t["vc"][ok],
                    yerr=[np.clip(t["vc"][ok] - t["vc_lo"][ok], 0, None),
                          np.clip(t["vc_hi"][ok] - t["vc"][ok], 0, None)],
                    ls="none", capsize=2, ms=5, zorder=7, **st)
    ax.set_xlim(*xlim)
    ax.set_ylim(140, 260)
    ax.set_xlabel("Galactocentric radius R [kpc]")
    ax.set_ylabel("Circular speed $v_c$ [km/s]")
    ax.set_title(title, fontsize=11)
    ax.legend(fontsize=7.5, loc="lower left", frameon=False, ncol=2 if literature else 1)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
