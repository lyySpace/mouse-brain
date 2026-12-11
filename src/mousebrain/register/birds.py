"""BIRDS registration around a manual Fiji step.

prepare  : registration-channel raw -> atlas space (intensity) -> ImageJ TIFF [5]
           + geometry manifest used by every later step
check    : verify the BIRDS annotation [6] that the user saved by hand
regions  : region masks [12] taken directly from [6] (no full-resolution detour)
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

from ..config import voxel_zyx_um
from ..naming import Paths
from ..spaces import AtlasSpace, load_atlas_array, write_atlas
from ..volume import open_volume, read_json, write_json, write_tiff_stack
from .ontology import region_spec


def prepare(cfg: dict, subject: str) -> Path:
    paths = Paths(cfg, subject)
    channel = cfg["registration"]["channel"]
    raw = open_volume(paths.raw(channel))
    space = AtlasSpace.from_config(cfg, raw.shape)
    spacing = voxel_zyx_um(cfg)
    print(f"[{subject}] native {space.native_shape} -> atlas {space.shape}", flush=True)
    write_atlas(raw, space, "intensity", paths.atlas_input(), spacing_native_zyx=spacing,
                imagej=True, compression=None)
    write_json(paths.atlas_manifest(), {
        **space.to_dict(), "registration_channel": channel, "native_spacing_zyx_um": list(spacing),
        "atlas_spacing_zyx_um": list(space.native_spacing_to_atlas(spacing)),
        "birds_input": paths.atlas_input().name, "birds_output_expected": paths.annotation().name,
        "raw_method": "XY OpenCV INTER_AREA, Z mean of consecutive groups (BIRDS prepare-raw rule)",
    })
    return paths.atlas_input()


def instructions(cfg: dict, subject: str) -> str:
    paths = Paths(cfg, subject)
    return (f"\nBIRDS step needed for subject '{subject}':\n"
            f"  1. Open in Fiji/BIRDS: {paths.atlas_input()}\n"
            f"  2. Run the registration; export the annotation in the SAME (resliced) dimensions.\n"
            f"  3. Save it as:         {paths.annotation()}\n"
            f"  4. Run the pipeline again; it continues from here.\n")


def check(cfg: dict, subject: str) -> Path:
    paths = Paths(cfg, subject)
    if not paths.annotation().exists():
        print(instructions(cfg, subject), file=sys.stderr)
        raise SystemExit(3)
    geometry = read_json(paths.atlas_manifest())
    expected = tuple(geometry["atlas_shape"])
    actual = tuple(load_atlas_array(paths.annotation()).shape)
    if actual != expected:
        raise SystemExit(f"BIRDS annotation shape {actual} != prepared input {expected}: {paths.annotation()}")
    if not np.issubdtype(load_atlas_array(paths.annotation()).dtype, np.integer):
        raise SystemExit("BIRDS annotation must be an integer label image")
    print(f"[{subject}] BIRDS annotation OK {actual}")
    write_json(paths.annotation_check(), {"annotation": paths.annotation().name, "shape": list(actual),
                                          "mtime": paths.annotation().stat().st_mtime})
    return paths.annotation()


def extract_regions(cfg: dict, subject: str, regions: list, out_for) -> list[Path]:
    """One uint8 (0/255) atlas-space mask per entry of ``regions`` (see ontology.region_spec)."""
    paths = Paths(cfg, subject)
    labels = load_atlas_array(paths.annotation())
    geometry = read_json(paths.atlas_manifest())
    spacing = tuple(geometry.get("atlas_spacing_zyx_um") or (1, 1, 1))
    structures = cfg["registration"].get("structures")
    written = []
    max_label = int(np.iinfo(labels.dtype).max) if np.issubdtype(labels.dtype, np.integer) else 65535
    for item in regions:
        acronym, ids = region_spec(item, structures)
        ids = [i for i in ids if i <= max_label]
        lut = np.zeros(max_label + 1, dtype=np.uint8)
        lut[ids] = 255
        out = out_for(acronym)
        write_tiff_stack(out, (lut[np.asarray(p)] for p in labels), labels.shape, np.uint8,
                         spacing_zyx_um=spacing, compression=cfg["tiff"]["compression"])
        voxels = sum(int(np.count_nonzero(lut[np.asarray(p)])) for p in labels)
        print(f"  {acronym}: {len(ids)} ids, {voxels:,} voxels -> {out.name}"
              + ("  WARNING: empty" if not voxels else ""))
        written.append(out)
    return written
