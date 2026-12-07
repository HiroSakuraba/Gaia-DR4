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


def test_mc4_wrapper_reproduces_locked_mw_prediction():
    """The external-galaxy MC4 wrapper must give the locked MW curve exactly."""
    import json
    from mwdr4 import mc4
    G = 4.30091e-6
    hern = lambda R, M, a: G * M * R / (R + a) ** 2
    mn = lambda R, M, a, b: G * M * R**2 / (R**2 + (a + b) ** 2) ** 1.5
    MB, MTN, MTK, MG = 1.2e10, 3.5e10, 0.75e10, 1.0e10
    L = json.loads(config.resolve("locked/mw_calibrated_prediction.json").read_text())
    R = np.array(L["radii_kpc"], float)
    s = L["calibration"]["Mbar_1e10"][1] / 6.45
    v, _ = mc4.vcirc(R, hern(R, MB * s, 0.7), mn(R, MTN * s, 3.0, 0.28) + mn(R, MTK * s, 3.5, 0.9),
                     mn(R, MG * s, 7.0, 0.1), (MB + MTN + MTK) * s, MG * s, 2.6, "MW")
    assert np.array_equal(np.round(v, 1), np.array(L["v_best"]))


def test_disc_solver_matches_freeman():
    from mwdr4 import baryons
    Rd, M = 2.0, 5e9
    R = np.linspace(0.1, 30, 300)
    sig = M / (2 * np.pi * Rd**2) * np.exp(-R / Rd) / 1e6
    Re = np.array([2.0, 4.0, 6.0, 10.0, 15.0])
    ratio = np.sqrt(baryons.disc_v2_tabulated(Re, R, sig) / baryons.exp_disc_v2(Re, M, Rd))
    assert np.all(np.abs(ratio - 1) < 0.01)


def test_external_galaxy_inputs():
    from mwdr4 import external
    cfg = external.load_cfg()
    m33 = external.BaryonModel(cfg["galaxies"]["m33"], "published", cfg["defaults"])
    assert abs(m33.M_star / 4.9e9 - 1) < 0.02          # paper's stellar mass
    assert 1.7 < m33.Rd < 2.0
    m31 = external.BaryonModel(cfg["galaxies"]["m31"], "HYB", cfg["defaults"])
    assert m31.M_star == 9.5e10 and abs(m31.M_gas / (1.33 * 4.58e9) - 1) < 0.03


def test_external_run_scores(tmp_path):
    from mwdr4 import external
    res = external.run(out_dir=str(tmp_path))
    hyb = res["m31"]["variants"]["HYB"]["zero_parameter"]
    assert hyb["primary_outer"]["chi2"] < 80
    m33 = res["m33"]["variants"]["published"]["inner_calibrated_stars_only"]["calibration"]
    assert 0.8 < m33["s_best"] < 1.2 and not m33["at_grid_edge"]
    assert (tmp_path / "m33_mc4.png").exists() and (tmp_path / "score.md").exists()
