"""Segmentation stage. Every segmenter writes a native-space series-TIFF mask folder."""
from __future__ import annotations

import os
from pathlib import Path

from ..naming import Paths


def run(cfg: dict, subject: str, channel: str) -> Path:
    paths = Paths(cfg, subject)
    key = cfg["channels"][channel].get("segmenter")
    if not key:
        raise ValueError(f"channel {channel} has no segmenter")
    seg = cfg["segmenters"][key]
    if seg.get("gpu") is not None:
        # Same as prefixing CUDA_VISIBLE_DEVICES=<id>; must happen before torch is imported.
        os.environ["CUDA_VISIBLE_DEVICES"] = str(seg["gpu"])
    kind = seg.get("type")
    if kind == "chulab":
        from .chulab import run as impl
    elif kind == "nnunet2d":
        from .nnunet2d import run as impl
    else:
        raise ValueError(f"segmenter {key}: unknown type '{kind}' (chulab | nnunet2d)")
    return impl(seg, paths.raw(channel), paths.mask(channel), cfg)
