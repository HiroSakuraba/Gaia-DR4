import numpy as np
import pytest

from mwdr4 import analysis, compare, config, frames, mock


@pytest.fixture(scope="module")
def cfg():
    c = config.load()
    c["kinematics"]["n_bootstrap"] = 2
    return c


def test_locked_prediction_hash(cfg):
    L = compare.load_locked(cfg["compare"]["locked_prediction"])
    assert L["v_best"][0] == 216.0 and L["radii_kpc"][-1] == 100.0


def test_observable_map_is_exact(cfg):
    rng = np.random.default_rng(0)
    frame = frames.galcen_frame(cfg["solar"])
    n = 50
    ra, dec, d = rng.uniform(0, 360, n), rng.uniform(-60, 60, n), rng.uniform(0.5, 20, n)
    x, y, z, R, phi = frames.positions(ra, dec, d, frame)
    J, b = frames.observable_map(x, y, z, frame)
    v = rng.normal([0, 220, 0], 30, (n, 3))
    obs = np.einsum("nij,nj->ni", J, v) + b
    vR, vphi, vz = frames.cylindrical_velocities(ra, dec, d, obs[:, 0], obs[:, 1], obs[:, 2], frame)
    assert np.allclose(np.stack([vR, vphi, vz], 1), v, atol=1e-6)


def test_sun_rotates_positively(cfg):
    frame = frames.galcen_frame(cfg["solar"])
    assert frame.galcen_v_sun.y.value > 240


@pytest.mark.parametrize("tracer", ["giants", "cepheids"])
def test_mock_recovery(cfg, tracer):
    c = config.with_overrides(cfg, {})
    if tracer == "giants":
        df, ext = mock.giants(c, n=8000, seed=11)
        c["tracers"]["giants"]["distance_method"] = "gspphot"
        df["distance_gspphot"] = ext["dist_pc"].to_numpy()
        df["distance_gspphot_lower"] = ext["dist_lo_pc"].to_numpy()
        df["distance_gspphot_upper"] = ext["dist_hi_pc"].to_numpy()
    else:
        df = mock.cepheids(c, n=2500, seed=12)
    r = analysis.analyse(df, tracer, c, progress=lambda *_: None)
    t = r["table"]
    ok = t["vc"].notna()
    truth = mock.vc_truth("mc4", c)(t["R_med"][ok])
    assert ok.sum() >= 8
    assert np.max(np.abs(t["vc"][ok] - truth)) < 4.0


def test_criteria_flags_flat_curve():
    import pandas as pd
    pts = pd.DataFrame({"R": [20, 22.5, 25, 27.5, 30], "vc": [226] * 5, "err": [2.0] * 5})
    crit = compare.criteria(compare._linear_fit(pts))
    assert crit["C1_flat_ge_215"].startswith("TRIGGERED")
    pts["vc"] = [207.5, 203.4, 199.4, 195.5, 191.7]  # the locked MC4 values
    crit = compare.criteria(compare._linear_fit(pts))
    assert crit["C1_flat_ge_215"] == "not triggered" and crit["C2_below_185_at_25"] == "not triggered"


def test_pw_calibration_unbiased_near_threshold(cfg):
    """Calibrators selected on parallax/error > 5 with many near the cut: the
    truncated likelihood must not shift the zero point (Codex review, PR #1)."""
    df = mock.cepheids(cfg, n=4000, seed=5)
    rng = np.random.default_rng(9)
    e = df["parallax_error"] * 6
    df["parallax"] = 1 / df["d_true"] + rng.normal(0, e)
    df["parallax_error"] = e
    from mwdr4 import distances
    d, lo, hi, info = distances.cepheid_pw(df, cfg["tracers"]["cepheids"]["cepheid_pw"])
    assert abs(info["a"] - (-5.95)) < 0.03
    assert abs(np.median(d / df["d_true"]) - 1) < 0.01


def test_bootstrap_propagates_pw_calibration(cfg):
    """Bootstrap refits the P-W relation, so errors include coefficient uncertainty."""
    c = config.with_overrides(cfg, {"kinematics.n_bootstrap": 8})
    df = mock.cepheids(c, n=1500, seed=13)
    r = analysis.analyse(df, "cepheids", c, progress=lambda *_: None)
    assert "_pw_inputs" not in r["dist_info"]
    assert np.nanmedian(r["table"]["vc_err"]) > 0


def test_literature_curves_load_and_score(cfg):
    from mwdr4 import literature
    curves = literature.load_all(cfg)
    assert {c["name"] for c in curves} == {"eilers2019", "ou2024", "jiao2023", "wang2023"}
    for c in curves:
        d = c["data"]
        assert len(d) >= 15 and d.notna().all().all()
        assert c["meta"]["source_sha256"] and c["meta"]["doi"]
        assert d["vc_kms"].between(150, 260).all() and d["R_kpc"].is_monotonic_increasing
    sc = literature.score(cfg)
    for r in sc.values():
        assert r["as_published"]["fit_20_30"]["n_points"] >= 6


def test_literature_sys_fraction_piecewise(cfg):
    from mwdr4 import literature
    f = literature.sys_fraction("ou2024", [10, 21.9, 22, 27], cfg)
    assert list(f) == [0.03, 0.03, 0.15, 0.15]
