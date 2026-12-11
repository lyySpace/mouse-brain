"""Quantification stage (successor of Chulab-Signal_Analyzer/Quantification.py).

Differences from the original script
  * masks are opened directly (TIFF series, TIFF stack, Zarr, NIfTI): no conversion step
  * the annotation is the BIRDS atlas-space file, viewed at native resolution
    through ``AtlasLabelView``; the full-resolution annotation is never written
  * channel names, selected regions and voxel size come from the config
"""
from __future__ import annotations

import csv
import gzip
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from ..config import voxel_zyx_um
from ..naming import Paths
from ..register.ontology import structures_csv
from ..spaces import AtlasLabelView, AtlasSpace, load_atlas_array
from ..volume import open_volume, read_json, write_json

SCOPES = ("full_brain", "left_brain", "right_brain")


def _hierarchy_counts(rows, structures, scope):
    """Roll direct object counts up through the atlas hierarchy."""
    lookup = structures.set_index("id")["structure_id_path"].to_dict()
    direct = {}
    for row in rows:
        if scope == "left_brain" and row["hema_id"] != 1:
            continue
        if scope == "right_brain" and row["hema_id"] != 2:
            continue
        value = direct.setdefault(row["anno_id"], [0, 0])
        value[0] += 1
        value[1] += row["inside_TH"]
    counts = {}
    for region, (number, positive) in direct.items():
        ancestors = ({int(v) for v in str(lookup[region]).strip("/").split("/")}
                     if region in lookup else {region})
        for ancestor in ancestors:
            value = counts.setdefault(ancestor, [0, 0])
            value[0] += number
            value[1] += positive
    return counts


def _regional(frames: dict, rows, dp, structures, scope, voxel_mm):
    """Same columns, in the same order, as the original Quantification.py report."""
    first, *others = frames
    base = frames[first][["id", "name", "acronym", "structure_id_path", "parent_structure_id",
                          "total_volume", "total_cells"]].rename(
        columns={"total_cells": f"{first}_original_count", "total_volume": "region_voxels"})
    for ch in others:
        base = base.merge(frames[ch][["id", "total_cells"]].rename(columns={"total_cells": f"{ch}_original_count"}),
                          on="id", how="outer", validate="one_to_one")
    if dp:
        a = dp["objects"]
        counts = _hierarchy_counts(rows, structures, scope)
        objects = pd.DataFrame([(k, *v) for k, v in counts.items()],
                               columns=["id", f"{a}_component_count", "double_positive_count"])
        base = base.merge(objects, on="id", how="outer", validate="one_to_one")
        for col in (f"{a}_component_count", "double_positive_count"):
            base[col] = base[col].fillna(0).astype("int64")
        base[f"double_positive_pct_of_{a}_components"] = (
            base.double_positive_count / base[f"{a}_component_count"].replace(0, np.nan) * 100)
    base["region_volume_mm3"] = base.region_voxels * np.prod(voxel_mm)
    if dp:
        base["double_positive_density_per_mm3"] = base.double_positive_count / base.region_volume_mm3.replace(0, np.nan)
    for ch in frames:
        base[f"{ch}_density_per_voxel"] = base[f"{ch}_original_count"] / base.region_voxels.replace(0, np.nan)
        base[f"{ch}_density_per_mm3"] = base[f"{ch}_original_count"] / base.region_volume_mm3.replace(0, np.nan)
    return base.sort_values("id")


def _totals(path: Path) -> np.ndarray:
    totals = np.zeros(6, dtype=np.int64)
    with path.open() as stream:
        for line in stream:
            for values in json.loads(line).values():
                totals += np.asarray(values, dtype=np.int64)
    return totals


def build_report(work: Path, channels: list[str], rows, dp, q: dict, voxel_mm, destination: Path, params: dict):
    structures_path = structures_csv(q.get("structures"))
    structures = pd.read_csv(structures_path)
    details = destination.with_name(destination.stem.replace("desc-report", "desc-objects") + ".csv.gz")
    if dp:
        fields = ["cell_id", "voxel_count", "z", "y", "x", "sample_z", "sample_y", "sample_x",
                  "anno_id", "hema_id", "inside_TH"]
        with gzip.open(details, "wt", encoding="utf-8-sig", newline="", compresslevel=1) as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
    originals = {ch: _totals(work / ch / "cell_counts.json") for ch in channels}
    overview = []
    for i, scope in enumerate(SCOPES):
        region_voxels = int(originals[channels[0]][i * 2])
        region_volume_mm3 = region_voxels * float(np.prod(voxel_mm))
        record = dict(scope=scope, region_voxels=region_voxels, region_volume_mm3=region_volume_mm3)
        if dp:
            selected = [r for r in rows if r["anno_id"] > 0 and (i == 0 or r["hema_id"] == i)]
            n, d = len(selected), sum(r["inside_TH"] for r in selected)
            record["double_positive_density_per_mm3"] = d / region_volume_mm3 if region_volume_mm3 > 0 else None
        for ch in channels:
            record[f"{ch}_original_count"] = int(originals[ch][i * 2 + 1])
        if dp:
            record[f"{dp['objects']}_component_count"] = n
            record["double_positive_count"] = d
            record[f"double_positive_pct_of_{dp['objects']}_components"] = 100 * d / n if n else None
        overview.append(record)
    a, b = (dp["objects"], dp["inside"]) if dp else ("objects", "inside")
    notes = [
        ("object_details_file", f"{details.name if dp else '(none)'} contains ALL {a} component details; "
                                "Excel contains summaries only."),
        ("single_channel_method", "Original local-maxima algorithm; optional CuPy GPU filters/labeling. "
                                  "CPU/GPU float rounding can affect nearly tied peaks."),
        ("double_positive_method", f"One unweighted centroid per binary {a} connected component; "
                                   f"sample {b} > 0 at nearest voxel (halves upward)."),
        ("denominator", f"Double-positive percent uses {a} COMPONENT count, not original local-maxima count. "
                        "These can differ."),
        ("TH_denominator", f"No percent of {b} is reported: this counts {a} objects, not unique {b} cells."),
        ("hierarchy", "Regional rows include descendant regions. Do not sum hierarchical rows to obtain global counts."),
        ("overview_domain", "Overview uses annotation > 0; cells outside annotation remain in object details "
                            "and regional ID 0."),
        ("unknown_atlas_IDs", "Original reports omit IDs outside structures.csv; their original regional counts "
                              "remain blank here."),
        ("hemisphere", "1=left, 2=right, other values unassigned. Full brain includes all hemisphere values. "
                       "No hemisphere input is used, so left_brain/right_brain are empty."),
        ("input_geometry", "Masks share the native Z,Y,X grid; the BIRDS atlas-space annotation is viewed at "
                           "native resolution (nearest pixel centre), identical to the restored full-resolution "
                           "annotation."),
        ("preprocessing", f"No {b} dilation/hole filling. Touching {a} foreground forms one component. "
                          "Size filter applies only to double-positive branch."),
        ("double_positive_density", "double_positive_density_per_mm3 = double_positive_count / region_volume_mm3 "
                                    "(objects/mm3). Denominator is atlas region volume, not "
                                    f"{b}-positive volume. Zero or missing volume gives blank; positive volume "
                                    "with zero positives gives 0. Overview uses direct annotation > 0 voxel totals "
                                    "without hierarchy duplication."),
        ("original_density", "Original density = count / region voxels; density per mm3 is also included."),
    ]
    notes.extend((k, json.dumps(v, ensure_ascii=False, default=str)) for k, v in params.items())
    tmp = destination.with_name(destination.stem + ".partial.xlsx")
    selected_acronyms = list(q.get("selected_acronyms") or [])
    with pd.ExcelWriter(tmp, engine="openpyxl") as writer:
        pd.DataFrame(overview).to_excel(writer, sheet_name="Overview", index=False)
        full = None
        for scope in SCOPES:
            frames = {ch: pd.read_csv(work / ch / f"cell_{scope}_report.csv") for ch in channels}
            regional = _regional(frames, rows, dp, structures, scope, voxel_mm)
            regional.to_excel(writer, sheet_name=scope, index=False)
            if scope == "full_brain":
                full = regional
        pd.DataFrame(notes, columns=["item", "description"]).to_excel(writer, sheet_name="Methods_parameters", index=False)
        if selected_acronyms and full is not None:
            parts = [full.loc[full["acronym"].eq(x)] for x in selected_acronyms]
            missing = [x for x in selected_acronyms if not full["acronym"].eq(x).any()]
            if missing:
                print("Selected regions absent from full_brain: " + ", ".join(missing), flush=True)
            pd.concat(parts, ignore_index=True).to_excel(writer, sheet_name="Selected_regions", index=False)
        for sheet in writer.book:
            sheet.freeze_panes = "A2"
            sheet.auto_filter.ref = sheet.dimensions
            for cell in sheet[1]:
                sheet.column_dimensions[cell.column_letter].width = min(45, max(16, len(str(cell.value)) + 2))
    tmp.replace(destination)


def annotation_view(cfg: dict, paths: Paths) -> AtlasLabelView:
    geometry = read_json(paths.atlas_manifest())
    space = AtlasSpace(tuple(geometry["native_shape"]), tuple(geometry["factors_zyx"]), tuple(geometry["permute"]))
    return AtlasLabelView(load_atlas_array(paths.annotation()), space)


def run(cfg: dict, subject: str) -> Path:
    from .engine.cell_analyzer import analyze_channel
    from .engine.double_positive_analyzer import analyze

    q = cfg["quantify"]
    paths = Paths(cfg, subject)
    channels = list(q["channels"])
    dp = q.get("double_positive")
    if not channels:
        raise ValueError("quantify.channels is empty")
    voxel_mm = tuple(v / 1000.0 for v in voxel_zyx_um(cfg))
    work = paths.quant_dir() / "_work"
    work.mkdir(parents=True, exist_ok=True)

    masks = {ch: open_volume(paths.mask(ch), z_chunk=q["z_per_slab"]) for ch in
             dict.fromkeys(channels + ([dp["objects"], dp["inside"]] if dp else []))}
    annotation = annotation_view(cfg, paths)
    shape = tuple(next(iter(masks.values())).shape)
    for ch, vol in masks.items():
        if tuple(vol.shape) != shape:
            raise ValueError(f"mask {ch} shape {tuple(vol.shape)} != {shape}")
    if annotation.shape != shape:
        raise ValueError(f"annotation native shape {annotation.shape} != mask shape {shape}")
    anno_dask = annotation.to_dask(q["z_per_slab"])

    def one(ch, gpu_id):
        analyze_channel(masks[ch], anno_dask, None, str(work / ch), str(paths.maxima(ch)), voxel_mm,
                        z_per_slab=q["z_per_slab"], backend=q["backend"], gpu_id=gpu_id,
                        gpu_memory_gb=q["gpu_memory_gb"], n_workers=q["n_workers"],
                        numba_threads=q["numba_threads"], chunk_size=q.get("chunk_size"),
                        structure_path=str(structures_csv(q.get("structures"))),
                        compression=cfg["tiff"]["compression"])

    devices = list(q.get("gpu_devices") or [0])
    if q["backend"] == "gpu" and len(devices) >= 2 and len(channels) >= 2:
        with ThreadPoolExecutor(max_workers=len(devices)) as pool:
            futures = [pool.submit(one, ch, devices[i % len(devices)]) for i, ch in enumerate(channels)]
            for f in futures:
                f.result()
    else:
        for ch in channels:
            one(ch, devices[0])

    rows = []
    component_backend = q.get("component_backend") or q["backend"]
    component_depth = q["z_per_slab"]
    if dp and component_backend == "gpu":
        # Same GPU memory bound as the original script.
        import cupy as cp
        from .engine.gpu_backend import bounded_component_depth, configure_gpu
        configure_gpu(devices[0], q["gpu_memory_gb"])
        cp.get_default_memory_pool().free_all_blocks()
        free_bytes, _ = cp.cuda.runtime.memGetInfo()
        component_depth = bounded_component_depth(shape, min(q["z_per_slab"], q.get("gpu_component_slab", 1)),
                                                  q["gpu_memory_gb"], free_bytes)
    if dp:
        rows = analyze(masks[dp["objects"]], masks[dp["inside"]], annotation, None,
                       slab_depth=component_depth, connectivity=q["connectivity"],
                       min_voxels=q["min_voxels"], backend=component_backend)
    # Every setting that affects the numbers, like the original vars(args) dump.
    params = dict(subject=subject,
                  **{f"{ch}_path": str(paths.mask(ch)) for ch in masks},
                  annotation_path=str(paths.annotation()), atlas_geometry=read_json(paths.atlas_manifest()),
                  voxel=list(voxel_mm), voxel_um=cfg["voxel_um"],
                  **{k: v for k, v in q.items()},
                  effective_component_slab=component_depth)
    build_report(work, channels, rows, dp, q, voxel_mm, paths.report(), params)
    write_json(paths.report().with_suffix(".json"), params)
    return paths.report()
