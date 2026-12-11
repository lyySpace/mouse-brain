"""Chulab-Signal_Segmentation models (Swin_UNETR, UNet, ...) through the original
patch/stitch inference engine, vendored unchanged in ``engine/``.

Output is written as series TIFF (one slice per raw slice, same file names), so
quantification can read it directly.
"""
from __future__ import annotations

import logging
import shutil
import sys
import tempfile
from pathlib import Path

DEFAULT_OUTPUTS = {"zarr": {"chunk_size": [128, 128, 128]},
                   "ome-zarr": {"n_level": 5, "resize_factor": 2, "chunk_size": [128, 128, 128]},
                   "scroll-tiff": {"axis": 1}, "single-tiff": {}}


def _alias_legacy_modules() -> None:
    """Checkpoints were saved with ``torch.save(model)``; their pickles refer to the
    original top-level packages ``models``, ``utils`` and ``IO``."""
    import importlib
    for name in ("models", "utils", "IO"):
        module = importlib.import_module(f"mousebrain.segment.engine.{name}")
        sys.modules.setdefault(name, module)
        for sub in list(sys.modules):
            if sub.startswith(f"mousebrain.segment.engine.{name}."):
                sys.modules.setdefault(sub.replace("mousebrain.segment.engine.", ""), sys.modules[sub])
    for sub in ("UNet", "AttentionUNet", "SwinUNETR", "VNet", "factory"):
        mod = importlib.import_module(f"mousebrain.segment.engine.models.{sub}")
        sys.modules.setdefault(f"models.{sub}", mod)


def engine_config(seg: dict) -> dict:
    """Translate a mousebrain segmenter entry into the engine's JSON-style config."""
    pre = seg.get("preprocess", {})
    return {
        "resources": seg.get("resources", {"numba_threads": 8, "dask_threads": 8, "io_workers": 4}),
        "outputs": DEFAULT_OUTPUTS,
        "inference": {
            "device": seg.get("device", "cuda:0"),
            "preprocess": {"normalize_mode": pre.get("method", "z-score"), "method": pre.get("method", "z-score"),
                           "sample_rate": pre.get("sample_rate", 1.0),
                           "low_cut": pre.get("low_cut"), "high_cut": pre.get("high_cut")},
            "batch_size": seg.get("batch_size", 16),
            "inference_patch_size": seg.get("patch_size", [64, 64, 64]),
            "inference_overlay": seg.get("overlap", [16, 16, 16]),
            "inference_resize_factor": seg.get("resize_factor", [1.0, 1.0, 1.0]),
            "output": {"type": "Scroll-Tiff", "dtype": seg.get("output_dtype", "uint16"), "resize_order": 0},
        },
    }


def run(seg: dict, raw: Path, out: Path, cfg: dict) -> Path:
    import torch

    from .engine.inference import load_checkpoint, process_volume
    from .engine.utils.concurrency import initialize_concurrency

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    full = engine_config(seg)
    initialize_concurrency(full)
    _alias_legacy_modules()
    device = torch.device(full["inference"]["device"] if torch.cuda.is_available() else "cpu")
    model_path = Path(seg["model_path"])
    logging.info("Loading model %s", model_path.name)
    model = load_checkpoint(str(model_path)).to(device)
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent, prefix=".partial_") as tmp:
        process_volume(Path(raw), Path(tmp), "mask", model, device, full)
        produced = Path(tmp) / "mask.scroll-tiff"
        if not produced.is_dir():
            raise RuntimeError(f"engine did not produce {produced}")
        if out.exists():
            shutil.rmtree(out)
        shutil.move(str(produced), str(out))
    return out
