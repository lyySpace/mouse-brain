"""Load and validate pipeline configuration.

A project config (YAML) is merged on top of ``configs/default.yaml`` shipped
with the package. ``${VAR}`` placeholders are expanded from the environment so
that real machine paths never have to be committed to git.
"""
from __future__ import annotations

import copy
import os
import re
from pathlib import Path
from typing import Any

import yaml

PACKAGE_DEFAULT = Path(__file__).with_name("default.yaml")
_ENV = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)(?::-([^}]*))?\}")


def _expand(value: Any) -> Any:
    if isinstance(value, str):
        def repl(match: re.Match) -> str:
            name, fallback = match.group(1), match.group(2)
            if name in os.environ:
                return os.environ[name]
            if fallback is not None:
                return fallback
            raise KeyError(f"Environment variable ${{{name}}} is not set (used in config)")
        return _ENV.sub(repl, value)
    if isinstance(value, dict):
        return {k: _expand(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_expand(v) for v in value]
    return value


def deep_merge(base: dict, override: dict) -> dict:
    out = copy.deepcopy(base)
    for key, value in (override or {}).items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = deep_merge(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def load_config(path: str | Path | None = None, raw: dict | None = None) -> dict:
    """Return the merged, environment-expanded configuration dictionary."""
    cfg = yaml.safe_load(PACKAGE_DEFAULT.read_text(encoding="utf-8"))
    if path is not None:
        cfg = deep_merge(cfg, yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {})
    if raw is not None:
        cfg = deep_merge(cfg, raw)
    cfg = _expand(cfg)
    validate(cfg)
    return cfg


def validate(cfg: dict) -> None:
    for key in ("data_root", "output_root", "subjects", "channels", "voxel_um"):
        if key not in cfg or cfg[key] in (None, "", [], {}):
            raise ValueError(f"config: '{key}' is required")
    reg = cfg.get("registration", {}).get("channel")
    if reg and reg not in cfg["channels"]:
        raise ValueError(f"config: registration.channel '{reg}' is not in channels")
    for name, ch in cfg["channels"].items():
        seg = ch.get("segmenter")
        if seg and seg not in cfg.get("segmenters", {}):
            raise ValueError(f"config: channel {name} uses unknown segmenter '{seg}'")
    dp = cfg.get("quantify", {}).get("double_positive")
    if dp:
        for role in ("objects", "inside"):
            if dp.get(role) not in cfg["channels"]:
                raise ValueError(f"config: quantify.double_positive.{role} must name a channel")


def subjects(cfg: dict) -> list[str]:
    """Subject ids. ``subjects`` is a list of ids, or a mapping id -> {folder: <raw folder name>}."""
    subs = cfg["subjects"]
    return [str(s) for s in subs] if isinstance(subs, (list, dict)) else [str(subs)]


def subject_folder(cfg: dict, subject: str) -> str:
    subs = cfg["subjects"]
    if isinstance(subs, dict):
        entry = subs.get(subject) or {}
        return str(entry.get("folder", subject)) if isinstance(entry, dict) else str(entry)
    return subject


def voxel_zyx_um(cfg: dict) -> tuple[float, float, float]:
    v = cfg["voxel_um"]
    return float(v["z"]), float(v["y"]), float(v["x"])
