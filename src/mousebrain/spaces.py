"""The two coordinate spaces of the pipeline and the only resampling code in the repo.

native : original acquisition grid, (Z, Y, X), horizontal sections.
atlas  : native downsampled by ``factors_zyx`` (default Z/2, Y/5, X/5), then axes
         permuted by ``permute`` (default (1, 0, 2): swap Z and Y -> coronal).
         This is the grid BIRDS works in.

Sizes follow the BIRDS preparation rule so that every atlas-space file lines up
with the BIRDS annotation: Y and X use round-half-up division, Z uses ceiling.

Three resampling kinds:
  intensity : X/Y area averaging (OpenCV INTER_AREA), Z mean of consecutive groups
  sparse    : block maximum (keeps single-voxel maxima and thin masks visible)
  label     : nearest neighbour at pixel centres (atlas labels, never mixed)
"""
from __future__ import annotations

import math
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import numpy as np

KINDS = ("intensity", "sparse", "label")


def round_half_up_div(value: int, divisor: int) -> int:
    return max(1, (value + divisor // 2) // divisor)


def center_nearest_indices(source_size: int, target_size: int) -> np.ndarray:
    """For each target pixel centre, the nearest source index (BIRDS restore rule)."""
    positions = (np.arange(target_size, dtype=np.float64) + 0.5) * source_size / target_size
    return np.clip(np.floor(positions).astype(np.int64), 0, source_size - 1)


def block_starts(source_size: int, target_size: int) -> np.ndarray:
    """Start index of the source block that feeds each target pixel (for block max)."""
    return np.floor(np.arange(target_size) * source_size / target_size).astype(np.int64)


@dataclass(frozen=True)
class AtlasSpace:
    native_shape: tuple[int, int, int]
    factors_zyx: tuple[int, int, int] = (2, 5, 5)
    permute: tuple[int, int, int] = (1, 0, 2)

    @classmethod
    def from_config(cls, cfg: dict, native_shape) -> "AtlasSpace":
        a = cfg["atlas_space"]
        return cls(tuple(int(s) for s in native_shape), tuple(int(f) for f in a["factors_zyx"]),
                   tuple(int(p) for p in a["permute"]))

    @property
    def low_shape(self) -> tuple[int, int, int]:
        """Downsampled shape before the axis permutation (Z, Y, X)."""
        z0, y0, x0 = self.native_shape
        fz, fy, fx = self.factors_zyx
        return (math.ceil(z0 / fz), round_half_up_div(y0, fy), round_half_up_div(x0, fx))

    @property
    def shape(self) -> tuple[int, int, int]:
        low = self.low_shape
        return tuple(low[i] for i in self.permute)

    def native_spacing_to_atlas(self, spacing_zyx):
        low = [s * n / m for s, n, m in zip(spacing_zyx, self.native_shape, self.low_shape)]
        return tuple(low[i] for i in self.permute)

    # ------------------------------------------------------------- points --
    def maps(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """native index -> low index, per axis (nearest pixel centre)."""
        return tuple(center_nearest_indices(m, n) for m, n in zip(self.low_shape, self.native_shape))

    def native_to_atlas_index(self, points: np.ndarray) -> np.ndarray:
        points = np.asarray(points, dtype=np.int64).reshape(-1, 3)
        maps = self.maps()
        low = np.stack([maps[a][points[:, a]] for a in range(3)], axis=1)
        return low[:, list(self.permute)]

    def to_dict(self) -> dict:
        return dict(native_shape=list(self.native_shape), factors_zyx=list(self.factors_zyx),
                    permute=list(self.permute), low_shape=list(self.low_shape), atlas_shape=list(self.shape))


# ------------------------------------------------------------ downsample ----

def _xy_reduce(plane: np.ndarray, space: AtlasSpace, kind: str) -> np.ndarray:
    _, yd, xd = space.low_shape
    _, y0, x0 = space.native_shape
    if kind == "intensity":
        import cv2
        return cv2.resize(plane, (xd, yd), interpolation=cv2.INTER_AREA).astype(np.float32, copy=False)
    if kind == "sparse":
        p = plane if plane.dtype != bool else plane.astype(np.uint8)
        p = np.maximum.reduceat(p, block_starts(x0, xd), axis=1)
        return np.maximum.reduceat(p, block_starts(y0, yd), axis=0)
    ymap = center_nearest_indices(y0, yd)
    xmap = center_nearest_indices(x0, xd)
    return plane[np.ix_(ymap, xmap)]


def iter_low_planes(volume, space: AtlasSpace, kind: str, z_batch: int = 8) -> Iterator[np.ndarray]:
    """Yield downsampled horizontal planes (before permutation), in low-Z order."""
    if kind not in KINDS:
        raise ValueError(f"kind must be one of {KINDS}")
    z0 = space.native_shape[0]
    zd = space.low_shape[0]
    fz = space.factors_zyx[0]
    dtype = np.dtype(volume.dtype)
    if tuple(volume.shape) != space.native_shape:
        raise ValueError(f"volume shape {tuple(volume.shape)} != native shape {space.native_shape}")
    if kind == "label":
        zmap = center_nearest_indices(z0, zd)
        for z in zmap:
            plane = volume[int(z)]
            yield _xy_reduce(np.asarray(plane.compute() if hasattr(plane, "compute") else plane), space, kind)
        return
    for low_z in range(zd):
        a, b = low_z * fz, min(low_z * fz + fz, z0)
        block = volume[a:b]
        block = np.asarray(block.compute() if hasattr(block, "compute") else block)
        reduced = [_xy_reduce(p, space, kind) for p in block]
        if kind == "intensity":
            mean = np.mean(reduced, axis=0, dtype=np.float32)
            if np.issubdtype(dtype, np.integer):
                info = np.iinfo(dtype)
                mean = np.clip(np.rint(mean), info.min, info.max)
            yield mean.astype(dtype)
        else:
            yield np.maximum.reduce(reduced).astype(np.uint8 if dtype == bool else dtype)


def write_atlas(volume, space: AtlasSpace, kind: str, output: str | Path, *,
                spacing_native_zyx=None, imagej: bool = False, compression: str | None = "zlib",
                work_dir: str | Path | None = None, metadata: dict | None = None) -> Path:
    """Downsample + permute a native volume and write it as one atlas-space TIFF.

    The low-resolution volume is staged in a temporary ``.npy`` memmap, so peak
    memory stays at a few planes regardless of brain size.
    """
    from .volume import write_tiff_stack

    dtype = np.dtype(volume.dtype)
    out_dtype = np.dtype(np.uint8) if dtype == bool else dtype
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=work_dir or output.parent, prefix=".atlas_") as tmp:
        low = np.lib.format.open_memmap(Path(tmp) / "low.npy", mode="w+", dtype=out_dtype, shape=space.low_shape)
        for z, plane in enumerate(iter_low_planes(volume, space, kind)):
            low[z] = plane
        low.flush()
        atlas = low.transpose(space.permute)
        spacing = space.native_spacing_to_atlas(spacing_native_zyx) if spacing_native_zyx else None
        write_tiff_stack(output, (atlas[i] for i in range(atlas.shape[0])), atlas.shape, out_dtype,
                         spacing_zyx_um=spacing, imagej=imagej, compression=compression, metadata=metadata)
        del atlas, low
    return output


# ------------------------------------------------------ atlas -> native ----

class AtlasLabelView:
    """Native-resolution, read-only view of an atlas-space label volume.

    Nothing is upsampled on disk: slices and point lookups are mapped to the
    atlas array with the BIRDS nearest-centre rule. Supports ``view[z]``,
    ``view[z0:z1]``, ``view[(z, y, x)]``, ``.sample(points)`` and ``.to_dask()``.
    """

    def __init__(self, atlas: np.ndarray, space: AtlasSpace):
        if tuple(atlas.shape) != space.shape:
            raise ValueError(f"atlas annotation shape {tuple(atlas.shape)} != expected {space.shape}. "
                             "Was BIRDS run on the prepared atlas input?")
        inverse = np.argsort(space.permute)
        self.low = atlas.transpose(inverse)          # (Zd, Yd, Xd) view, no copy
        self.space = space
        self.shape = space.native_shape
        self.dtype = np.dtype(atlas.dtype)
        self.ndim = 3
        self.zmap, self.ymap, self.xmap = space.maps()

    def _planes(self, zs) -> np.ndarray:
        low = np.asarray(self.low[self.zmap[zs]])
        return low[:, self.ymap][:, :, self.xmap]

    def __getitem__(self, key):
        if isinstance(key, tuple) and len(key) == 3 and all(isinstance(k, (int, np.integer)) for k in key):
            z, y, x = key
            return self.low[self.zmap[z], self.ymap[y], self.xmap[x]]
        if not isinstance(key, tuple):
            key = (key,)
        key = key + (slice(None),) * (3 - len(key))
        if isinstance(key[0], (int, np.integer)):
            return self._planes([int(key[0])])[0][key[1], key[2]]
        zs = np.arange(*key[0].indices(self.shape[0]))
        return self._planes(zs)[:, key[1], key[2]]

    def sample(self, points: np.ndarray) -> np.ndarray:
        p = np.asarray(points, dtype=np.int64).reshape(-1, 3)
        return np.asarray(self.low[self.zmap[p[:, 0]], self.ymap[p[:, 1]], self.xmap[p[:, 2]]])

    def to_dask(self, z_chunk: int = 16):
        import dask.array as da
        z, y, x = self.shape
        chunks = (tuple(min(z_chunk, z - s) for s in range(0, z, z_chunk)), (y,), (x,))

        def load(block_info=None):
            (z0, z1), _, _ = block_info[None]["array-location"]
            return self._planes(np.arange(z0, z1))

        return da.map_blocks(load, chunks=chunks, dtype=self.dtype, meta=np.empty((0, 0, 0), self.dtype))


def load_atlas_array(path: str | Path) -> np.ndarray:
    """Load an atlas-space TIFF (e.g. the BIRDS annotation) without copying when possible."""
    import tifffile
    try:
        return tifffile.memmap(str(path), mode="r")
    except Exception:  # compressed or non-contiguous TIFF
        return tifffile.imread(str(path))
