"""Config loading, dotted-key overrides, and provenance hashing."""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent


def load(path: str | Path | None = None) -> dict:
    path = Path(path) if path else REPO_ROOT / "config" / "default.yaml"
    with open(path) as f:
        return yaml.safe_load(f)


def set_dotted(cfg: dict, key: str, value) -> None:
    node = cfg
    parts = key.split(".")
    for p in parts[:-1]:
        node = node[p]
    if parts[-1] not in node:
        raise KeyError(f"unknown config key: {key}")
    node[parts[-1]] = value


def with_overrides(cfg: dict, overrides: dict) -> dict:
    out = copy.deepcopy(cfg)
    for k, v in overrides.items():
        set_dotted(out, k, v)
    return out


def digest(cfg: dict) -> str:
    blob = json.dumps(cfg, sort_keys=True, default=str).encode()
    return hashlib.sha256(blob).hexdigest()


def resolve(path: str | Path) -> Path:
    p = Path(path)
    return p if p.is_absolute() else REPO_ROOT / p
