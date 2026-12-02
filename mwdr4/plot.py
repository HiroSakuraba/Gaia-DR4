from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

STYLE = {"giants": dict(marker="o", color="#2b6cb0", label="Red giants (Jeans)"),
         "cepheids": dict(marker="s", color="#c05621", label="Classical Cepheids")}


def curve_plot(results, locked, path, title="Gaia DR4 vs locked MSTG/RNG MC4 prediction"):
    fig, ax = plt.subplots(figsize=(8, 5))
    R = locked["radii_kpc"]
    ax.fill_between(R, locked["v_lo"], locked["v_hi"], color="0.6", alpha=0.5, lw=0)
    ax.plot(R, locked["v_best"], color="k", lw=1.6, label="MC4 locked 2026-10-09")
    ax.axhline(215, color="0.5", ls=":", lw=1)
    ax.axvspan(20, 30, color="#f6e05e", alpha=0.12, lw=0, label="DR4 falsification window")
    for r in results:
        t = r["table"]
        ok = np.isfinite(t["vc"])
        st = STYLE.get(r["tracer"], dict(marker="^", color="0.3", label=r["tracer"]))
        ax.errorbar(t["R_med"][ok], t["vc"][ok],
                    yerr=[np.clip(t["vc"][ok] - t["vc_lo"][ok], 0, None), np.clip(t["vc_hi"][ok] - t["vc"][ok], 0, None)],
                    ls="none", capsize=2, ms=5, **st)
    ax.set_xlim(5, 52)
    ax.set_ylim(140, 260)
    ax.set_xlabel("Galactocentric radius R [kpc]")
    ax.set_ylabel("Circular speed $v_c$ [km/s]")
    ax.set_title(title, fontsize=11)
    ax.legend(fontsize=8, loc="lower left", frameon=False)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
