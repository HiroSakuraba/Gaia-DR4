"""Download tracer catalogues from the Gaia Archive (async TAP jobs)."""
from __future__ import annotations

import time

import pandas as pd

from .config import resolve


def build_query(tcfg, cfg):
    params = dict(tcfg.get("params", {}))
    params["R0"] = cfg["solar"]["R0_kpc"]
    return tcfg["query"].format(**params)


def _gaia(cfg):
    from astroquery.gaia import GaiaClass
    g = GaiaClass()  # ESA Gaia Archive (gea.esac.esa.int)
    cred = cfg["archive"].get("credentials_file")
    if cred:
        g.login(credentials_file=str(resolve(cred)))
    return g


def fetch(tracer, cfg, retries=8, wait=60, progress=print):
    tcfg = cfg["tracers"][tracer]
    q = build_query(tcfg, cfg)
    out = resolve(cfg["archive"]["out_dir"]) / f"{tracer}.csv.gz"
    out.parent.mkdir(parents=True, exist_ok=True)
    g = _gaia(cfg)
    for attempt in range(1, retries + 1):
        try:
            job = g.launch_job_async(q)
            df = job.get_results().to_pandas()
            df.to_csv(out, index=False)
            (out.parent / f"{tracer}.adql").write_text(q)
            progress(f"[{tracer}] {len(df)} rows -> {out}")
            return out
        except Exception as e:  # archive overload on release days shows up as HTTP 429
            msg = str(e)
            progress(f"[{tracer}] attempt {attempt}/{retries} failed: {msg[:200]}")
            if attempt == retries:
                raise
            time.sleep(wait * attempt)


def load(tracer, cfg):
    return pd.read_csv(resolve(cfg["archive"]["out_dir"]) / f"{tracer}.csv.gz")
