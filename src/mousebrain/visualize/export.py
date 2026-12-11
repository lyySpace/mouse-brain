"""Visualization stage: atlas-space TIFFs for Imaris.

Everything is written in the BIRDS atlas grid so the layers overlay exactly:
  registration raw [5] (re-used from cache, not recomputed), extra channel layers
  (raw -> intensity, mask/maxima -> block maximum), and region masks [12].
Conversion to .ims runs on the Windows machine (scripts/imaris_convert.ps1).
"""
from __future__ import annotations

import os
import shutil
from pathlib import Path

from ..config import voxel_zyx_um
from ..naming import Paths
from ..register.birds import extract_regions
from ..spaces import AtlasSpace, write_atlas
from ..volume import open_volume, read_json, write_json

SOURCES = {"raw": "intensity", "mask": "sparse", "maxima": "sparse"}


def _link_or_copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        dst.unlink()
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def run(cfg: dict, subject: str) -> Path:
    paths = Paths(cfg, subject)
    v = cfg["visualize"]
    geometry = read_json(paths.atlas_manifest())
    space = AtlasSpace(tuple(geometry["native_shape"]), tuple(geometry["factors_zyx"]), tuple(geometry["permute"]))
    spacing = voxel_zyx_um(cfg)
    written = []
    if v.get("include_registration_raw", True):
        reg = cfg["registration"]["channel"]
        dst = paths.vis_layer(reg, "raw")
        _link_or_copy(paths.atlas_input(), dst)
        written.append(dst)
    for layer in v.get("layers", []):
        ch, desc = layer["channel"], layer["desc"]
        if desc not in SOURCES:
            raise ValueError(f"visualize layer desc must be one of {list(SOURCES)}")
        src = {"raw": paths.raw(ch), "mask": paths.mask(ch), "maxima": paths.maxima(ch)}[desc]
        out = paths.vis_layer(ch, desc)
        print(f"[{subject}] {ch} {desc} -> {out.name}", flush=True)
        write_atlas(open_volume(src), space, SOURCES[desc], out, spacing_native_zyx=spacing,
                    compression=cfg["tiff"]["compression"])
        written.append(out)
    if v.get("regions"):
        written += extract_regions(cfg, subject, list(v["regions"]), paths.vis_region)
    write_json(paths.vis_done(), {"files": [p.name for p in written], "atlas_shape": list(space.shape),
                                  "atlas_spacing_zyx_um": geometry.get("atlas_spacing_zyx_um"),
                                  "next_step": "convert on Windows with scripts/imaris_convert.ps1"})
    return paths.vis_done()
