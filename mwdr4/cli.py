"""Command line: python -m mwdr4 {fetch,run,mock,sweep} ..."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from . import analysis, compare, config, fetch, literature, mock, plot


def _tracers(cfg, only):
    names = [t for t, c in cfg["tracers"].items() if c.get("enabled", True)]
    return [only] if only else names


def _jsonable(o):
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.bool_):
        return bool(o)
    raise TypeError(type(o))


def run_once(cfg, tracers, out_dir: Path, log=print, make_plot=True):
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config_used.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    (out_dir / "config_sha256.txt").write_text(config.digest(cfg) + "\n")
    results = []
    for t in tracers:
        df = fetch.load(t, cfg)
        r = analysis.analyse(df, t, cfg, progress=log)
        r["table"].to_csv(out_dir / f"curve_{t}.csv", index=False)
        results.append(r)
    sc, pts = compare.score(results, cfg)
    sc["runs"] = {r["tracer"]: {k: r[k] for k in ("h_sigma_kpc", "dist_info", "n_input",
                                                  "n_after_quality", "n_with_rv")} for r in results}
    sc["config_sha256"] = config.digest(cfg)
    (out_dir / "score.json").write_text(json.dumps(sc, indent=1, default=_jsonable))
    pts.to_csv(out_dir / "points.csv", index=False)
    if make_plot:
        lit = literature.load_all(cfg) if cfg.get("literature", {}).get("overlay_on_run") else None
        plot.curve_plot(results, compare.load_locked(cfg["compare"]["locked_prediction"]),
                        out_dir / "rotation_curve.png", literature=lit)
    return results, sc


def main(argv=None):
    ap = argparse.ArgumentParser(prog="mwdr4")
    ap.add_argument("--config", default=None)
    ap.add_argument("--set", action="append", default=[], metavar="KEY=YAML",
                    help="override a config key, e.g. --set kinematics.n_bootstrap=20")
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fetch"); f.add_argument("--tracer")
    r = sub.add_parser("run"); r.add_argument("--tracer"); r.add_argument("--name", default=None)
    m = sub.add_parser("mock"); m.add_argument("--truth", default="mc4"); m.add_argument("--out", default="data_mock")
    m.add_argument("--n-giants", type=int, default=40000); m.add_argument("--n-cepheids", type=int, default=4000)
    sub.add_parser("external", help="test the locked MC4 model on M31 and M33")
    lt = sub.add_parser("literature", help="score published curves against the locked criteria and plot them")
    lt.add_argument("--name", default="literature")
    s = sub.add_parser("sweep"); s.add_argument("--tracer"); s.add_argument("--name", default=None)
    a = ap.parse_args(argv)

    cfg = config.load(a.config)
    for kv in a.set:
        k, v = kv.split("=", 1)
        config.set_dotted(cfg, k, yaml.safe_load(v))

    if a.cmd == "fetch":
        for t in _tracers(cfg, a.tracer):
            fetch.fetch(t, cfg)
    elif a.cmd == "mock":
        out = config.resolve(a.out); out.mkdir(parents=True, exist_ok=True)
        g, ext = mock.giants(cfg, n=a.n_giants, truth=a.truth)
        g.to_csv(out / "giants.csv.gz", index=False); ext.to_csv(out / "giants_external_distances.csv", index=False)
        mock.cepheids(cfg, n=a.n_cepheids, truth=a.truth).to_csv(out / "cepheids.csv.gz", index=False)
        print(f"mock ({a.truth}) written to {out}. Run with:\n  python -m mwdr4 --set archive.out_dir={a.out} "
              f"--set tracers.giants.distance_method=external "
              f"--set tracers.giants.external_distances={a.out}/giants_external_distances.csv run")
    elif a.cmd == "run":
        name = a.name or time.strftime("run_%Y%m%d_%H%M%S")
        _, sc = run_once(cfg, _tracers(cfg, a.tracer), config.resolve("results") / name)
        print(json.dumps(sc["by_tracer"], indent=1, default=_jsonable))
    elif a.cmd == "external":
        from . import external
        res = external.run()
        print(external.markdown(res))
        print(f"written to {config.resolve('results/external')}")
    elif a.cmd == "literature":
        out = config.resolve("results") / a.name
        out.mkdir(parents=True, exist_ok=True)
        sc = literature.score(cfg)
        (out / "literature_score.json").write_text(json.dumps(sc, indent=1, default=_jsonable))
        table = literature.markdown_table(sc)
        (out / "literature_score.md").write_text(table + "\n")
        plot.curve_plot([], compare.load_locked(cfg["compare"]["locked_prediction"]),
                        out / "rotation_curve_literature.png", literature=literature.load_all(cfg),
                        title="Published Milky Way curves vs locked MSTG/RNG MC4 prediction", xlim=(5, 32))
        print(table)
        print(f"written to {out}")
    elif a.cmd == "sweep":
        name = a.name or time.strftime("sweep_%Y%m%d_%H%M%S")
        base = config.resolve("results") / name
        tables = {}
        for var in [{"name": "baseline", "set": {}}] + cfg["sweep"]["variants"]:
            c = config.with_overrides(cfg, var["set"])
            print(f"== variant {var['name']}")
            res, _ = run_once(c, _tracers(c, a.tracer), base / var["name"], make_plot=False)
            for r in res:
                tables.setdefault(r["tracer"], {})[var["name"]] = r["table"].set_index(["R_lo", "R_hi"])["vc"]
        for t, cols in tables.items():
            df = pd.DataFrame(cols)
            dev = df.drop(columns="baseline").sub(df["baseline"], axis=0)
            df["sys_rms_kms"] = np.sqrt((dev**2).mean(axis=1))
            df.to_csv(base / f"systematics_{t}.csv")
            print(f"[{t}] systematics written to {base / f'systematics_{t}.csv'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
