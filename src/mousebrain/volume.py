"""Format-agnostic volume access. Every reader returns a lazy (Z, Y, X) array.

Supported inputs
  * folder of 2-D TIFF slices (natural sort order)          -> "series tiff"
  * multi-page / 3-D TIFF, OME-TIFF, BigTIFF
  * Zarr array, OME-Zarr group (component "0" by default)
  * NIfTI (.nii / .nii.gz), stored (X, Y, Z) -> transposed to (Z, Y, X)
  * .npy

Nothing is converted on disk: callers slice the returned dask array and only
the touched Z planes are read.
"""
from __future__ import annotations

import json
import re
import shutil
import tempfile
from pathlib import Path
from typing import Iterable, Iterator

import dask.array as da
import numpy as np
import tifffile

TIFF_SUFFIXES = {".tif", ".tiff"}


def natural_key(path: Path) -> list:
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", path.name)]


def tiff_slices(folder: Path) -> list[Path]:
    files = sorted((p for p in Path(folder).iterdir()
                    if p.is_file() and p.suffix.lower() in TIFF_SUFFIXES and not p.name.startswith(".")),
                   key=natural_key)
    if not files:
        raise FileNotFoundError(f"no TIFF slices in {folder}")
    return files


def is_zarr(path: Path) -> bool:
    path = Path(path)
    return path.suffix == ".zarr" or (path.is_dir() and any(
        (path / m).exists() for m in (".zarray", ".zgroup", "zarr.json")))


class SeriesTiff:
    """Array-like view on a folder of 2-D TIFF slices; reads one plane per Z index."""

    def __init__(self, folder: Path):
        self.files = tiff_slices(folder)
        with tifffile.TiffFile(self.files[0]) as tif:
            page = tif.pages[0]
            yx, self.dtype = tuple(page.shape), np.dtype(page.dtype)
        if len(yx) != 2:
            raise ValueError(f"{self.files[0]}: slices must be 2-D, got {yx}")
        self.shape = (len(self.files), *yx)
        self.ndim = 3

    def plane(self, z: int) -> np.ndarray:
        image = tifffile.imread(self.files[z])
        if image.shape != self.shape[1:]:
            raise ValueError(f"{self.files[z]}: shape {image.shape} != {self.shape[1:]}")
        return image

    def __getitem__(self, key):
        if not isinstance(key, tuple):
            key = (key,)
        key = key + (slice(None),) * (3 - len(key))
        zs = range(*key[0].indices(self.shape[0])) if isinstance(key[0], slice) else [key[0]]
        planes = np.stack([self.plane(z)[key[1], key[2]] for z in zs]) if zs else \
            np.empty((0, *np.empty(self.shape[1:])[key[1], key[2]].shape), self.dtype)
        return planes if isinstance(key[0], slice) else planes[0]


def _series_to_dask(series: SeriesTiff, z_chunk: int) -> da.Array:
    z, y, x = series.shape
    chunks = (tuple(min(z_chunk, z - s) for s in range(0, z, z_chunk)), (y,), (x,))

    def load(block_info=None):
        (z0, z1), _, _ = block_info[None]["array-location"]
        return np.stack([series.plane(i) for i in range(z0, z1)])

    return da.map_blocks(load, chunks=chunks, dtype=series.dtype, meta=np.empty((0, 0, 0), series.dtype))


class TiffStack:
    """Array-like view on a multi-page TIFF; reads one page per Z index."""

    def __init__(self, path: Path):
        self.path = Path(path)
        with tifffile.TiffFile(self.path) as tif:
            series = tif.series[0]
            shape, self.dtype = tuple(series.shape), np.dtype(series.dtype)
            self.n_pages = len(tif.pages)
        if len(shape) == 2:
            shape = (1, *shape)
        if len(shape) != 3:
            raise ValueError(f"{self.path}: expected 2-D/3-D TIFF, got {shape}")
        self.shape, self.ndim = shape, 3

    def plane(self, z: int) -> np.ndarray:
        with tifffile.TiffFile(self.path) as tif:
            return tif.pages[z].asarray()


def _tiff_stack_to_dask(path: Path, z_chunk: int) -> da.Array:
    try:  # uncompressed, contiguous: zero-copy memory map
        mm = tifffile.memmap(str(path), mode="r")
        if mm.ndim == 2:
            mm = mm[None]
        if mm.ndim == 3:
            return da.from_array(mm, chunks=(z_chunk, -1, -1))
    except Exception:
        pass
    stack = TiffStack(path)
    if stack.n_pages == stack.shape[0]:
        return _series_to_dask(stack, z_chunk)
    data = tifffile.imread(str(path))
    return da.from_array(data.reshape(stack.shape), chunks=(z_chunk, -1, -1))


def open_volume(path: str | Path, component: str | None = None, z_chunk: int = 16) -> da.Array:
    """Open any supported volume lazily as a (Z, Y, X) dask array."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(path)
    if is_zarr(path):
        import zarr
        node = zarr.open(str(path), mode="r")
        if component is None and not hasattr(node, "shape"):
            component = "0"
        arr = node[component] if component else node
        if arr.ndim != 3:
            raise ValueError(f"{path}: expected 3-D array, got {arr.shape}")
        return da.from_zarr(arr)
    if path.is_dir():
        return _series_to_dask(SeriesTiff(path), z_chunk)
    name = path.name.lower()
    if name.endswith((".nii", ".nii.gz")):
        import nibabel as nib
        img = nib.load(str(path))
        arr = np.asarray(img.dataobj)
        if arr.ndim == 2:
            arr = arr[:, :, None]
        return da.from_array(np.ascontiguousarray(arr.transpose(2, 1, 0)), chunks=(z_chunk, -1, -1))
    if path.suffix == ".npy":
        return da.from_array(np.load(path, mmap_mode="r"), chunks=(z_chunk, -1, -1))
    if path.suffix.lower() in TIFF_SUFFIXES:
        return _tiff_stack_to_dask(path, z_chunk)
    raise ValueError(f"unsupported volume: {path}")


def volume_shape(path: str | Path) -> tuple[int, int, int]:
    return tuple(int(s) for s in open_volume(path).shape)


def iter_planes(volume: da.Array, z_batch: int = 8) -> Iterator[np.ndarray]:
    """Yield Z planes in order, computing ``z_batch`` planes at a time."""
    for z0 in range(0, volume.shape[0], z_batch):
        block = np.asarray(volume[z0:z0 + z_batch].compute())
        yield from block


def sample_points(volume, points: np.ndarray) -> np.ndarray:
    """Values of ``volume`` at integer (z, y, x) ``points``; each needed plane is read once."""
    points = np.asarray(points, dtype=np.int64).reshape(-1, 3)
    out = np.zeros(len(points), dtype=np.dtype(volume.dtype))
    if not len(points):
        return out
    if hasattr(volume, "sample"):
        return volume.sample(points)
    order = np.argsort(points[:, 0], kind="stable")
    zs = points[order, 0]
    for z in np.unique(zs):
        sel = order[zs == z]
        plane = volume[int(z)]
        plane = np.asarray(plane.compute() if hasattr(plane, "compute") else plane)
        out[sel] = plane[points[sel, 1], points[sel, 2]]
    return out


# ---------------------------------------------------------------- writers ----

def _publish(tmp: Path, final: Path) -> None:
    """Move a finished temporary output into place (never leaves partial files)."""
    if final.exists():
        shutil.rmtree(final) if final.is_dir() else final.unlink()
    final.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(str(tmp), str(final))


def write_tiff_stack(path: str | Path, planes: Iterable[np.ndarray], shape: tuple[int, int, int], dtype,
                     spacing_zyx_um: tuple[float, float, float] | None = None, imagej: bool = False,
                     compression: str | None = "zlib", metadata: dict | None = None) -> Path:
    """Stream planes into one (Big)TIFF without holding the volume in memory."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    dtype = np.dtype(dtype)
    kwargs: dict = {"photometric": "minisblack"}
    if spacing_zyx_um:
        sz, sy, sx = spacing_zyx_um
        kwargs["resolution"] = (1.0 / sx, 1.0 / sy)
    if imagej:
        kwargs["imagej"] = True
        kwargs["metadata"] = {"axes": "ZYX", "unit": "um", **({"spacing": spacing_zyx_um[0]} if spacing_zyx_um else {})}
    else:
        kwargs["bigtiff"] = True
        kwargs["metadata"] = {"axes": "ZYX", **(metadata or {})}
        if compression and compression != "none":
            kwargs["compression"] = compression
    with tempfile.TemporaryDirectory(dir=path.parent, prefix=".partial_") as tmp:
        tmp_file = Path(tmp) / path.name
        tifffile.imwrite(tmp_file, data=(np.asarray(p, dtype=dtype) for p in planes),
                         shape=tuple(shape), dtype=dtype, **kwargs)
        _publish(tmp_file, path)
    return path


class SeriesWriter:
    """Write a folder of 2-D TIFF slices atomically (folder appears only when complete)."""

    def __init__(self, folder: str | Path, names: list[str] | None = None, compression: str | None = "zlib"):
        self.final = Path(folder)
        self.final.parent.mkdir(parents=True, exist_ok=True)
        self.tmp = Path(tempfile.mkdtemp(dir=self.final.parent, prefix=".partial_"))
        self.names, self.count = names, 0
        self.compression = None if compression in (None, "none") else compression

    def write(self, plane: np.ndarray) -> None:
        name = self.names[self.count] if self.names else f"Z{self.count:05d}.tif"
        tifffile.imwrite(self.tmp / Path(name).with_suffix(".tif").name, plane, compression=self.compression)
        self.count += 1

    def close(self) -> Path:
        _publish(self.tmp, self.final)
        return self.final

    def abort(self) -> None:
        shutil.rmtree(self.tmp, ignore_errors=True)


def write_json(path: str | Path, data: dict) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    return path


def read_json(path: str | Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))
