"""The locked MSTG/RNG MC4 model, applied to any galaxy's baryon model.

Loads the locked pipeline (mstg_sparc_pipeline_locked_v7.py) and its SPARC
fit (fit_result_MC4.json) from locked/, checking both against the SHA-256
values in the locked package's SHA256SUMS. Then it evaluates MC4 exactly the
way mw_locked.py did for the Milky Way: same PIPELINE_CONFIG, same
composition/morphology observable statistics, same Upsilon bookkeeping, and
the two galaxy-level observables supplied directly:

    gas_to_stellar     = log10(M_gas / M_star)          (M_gas includes helium)
    baryon_compactness = log10(M_bar / (2 pi R_d^2))    (R_d in pc)

`tests/test_pipeline.py` checks that this reproduces the locked Milky Way
prediction.
"""
from __future__ import annotations

import contextlib
import hashlib
import importlib.util
import json
import sys

import numpy as np

from .config import resolve

PIPELINE_SHA256 = "3919adf6bc4022ea30d3cb4dd0fe2aa146337bbf55add558dcf1c88bc399add5"
FIT_SHA256 = "5dc4f45fd937e5efe074ed86f2e7f9b41d83f712e63a339f29a0d8709c4eff3a"
MC_OBS_STATS = {"gas_to_stellar": (0.011, 0.688), "baryon_compactness": (2.303, 0.565)}

_cache = {}


def _check(path, expected):
    h = hashlib.sha256(path.read_bytes()).hexdigest()
    if h != expected:
        raise RuntimeError(f"{path.name}: SHA-256 {h} does not match the locked value {expected}")


def load():
    if "m" in _cache:
        return _cache["m"], _cache["univ"]
    p = resolve("locked/mstg_sparc_pipeline_locked_v7.py")
    f = resolve("locked/fit_result_MC4.json")
    _check(p, PIPELINE_SHA256)
    _check(f, FIT_SHA256)
    spec = importlib.util.spec_from_file_location("mstgv7_locked", p)
    m = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = m  # dataclasses in the locked module look themselves up here
    spec.loader.exec_module(m)
    fit = json.loads(f.read_text())["params"]
    univ = m.UniversalParams(beta=fit["beta"], r_ir_kpc=fit["r_ir_kpc"], theta_c=tuple(fit["theta_c"]),
                             v_screen_kms=fit["v_screen_kms"])
    m.PIPELINE_CONFIG.update(mc_comp_mode="gas_to_stellar", mc_morph_mode="baryon_compactness",
                             mc_obs_stats=dict(MC_OBS_STATS))
    _cache.update(m=m, univ=univ)
    return m, univ


@contextlib.contextmanager
def _observables(m, obs):
    orig = m._method_c_observable
    m._method_c_observable = lambda g, n, mode, b: obs.get(mode, orig(g, n, mode, b))
    try:
        yield
    finally:
        m._method_c_observable = orig


def vcirc(R, v2_bulge, v2_disk, v2_gas, M_star, M_gas, R_d, name="galaxy"):
    """MC4 circular speed at radii R (kpc) for the given baryon model.

    v2_* are Newtonian (km/s)^2 contributions of each component (already
    including its mass-to-light ratio); M_star, M_gas in Msun (gas with
    helium); R_d the stellar disc scale length in kpc.
    """
    m, univ = load()
    R = np.asarray(R, float)
    obs = {"gas_to_stellar": float(np.log10(M_gas / M_star)),
           "baryon_compactness": float(np.log10((M_star + M_gas) / (2 * np.pi * (R_d * 1e3) ** 2)))}
    gal = m.SPARCGalaxy(
        name=name, radius_kpc=R.copy(), v_obs_kms=np.zeros_like(R), v_err_kms=np.ones_like(R),
        v_gas_kms=np.sqrt(np.clip(v2_gas, 0, None)),
        v_disk_kms=np.sqrt(np.clip(v2_disk, 0, None) / m.DEFAULT_UPSILON_DISK),
        v_bulge_kms=np.sqrt(np.clip(v2_bulge, 0, None) / m.DEFAULT_UPSILON_BULGE),
        sb_disk_lsun_pc2=np.zeros_like(R), sb_bulge_lsun_pc2=np.zeros_like(R), metadata={"Rdisk": R_d})
    with _observables(m, obs):
        v = m.BRANCHES["MC4"].sparc_vcirc_kms(gal, univ, m.GalaxyNuisance())
    return np.asarray(v, float), obs
