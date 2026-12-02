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
