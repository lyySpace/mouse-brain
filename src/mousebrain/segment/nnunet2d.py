"""nnU-Net v2 2-D model applied slice by slice, fed with NumPy arrays.

Replaces convert_to_nnunetv2.py + nnUNetv2_predict + nii.gz -> tiff conversion:
raw slices go straight into the predictor and the mask is written as series TIFF.

Orientation: convert_to_nnunetv2.py stored each TIFF (Y, X) as a 2-D NIfTI (X, Y).
nnU-Net's default reader for .nii.gz (SimpleITK) gives that file back as (Y, X),
i.e. the original TIFF orientation, so ``transpose_xy`` defaults to false. If the
model's dataset.json forces NibabelIO, set ``transpose_xy: true``. Verify once
with ``mousebrain nnunet-check`` against an old nnUNetv2_predict result.
"""
from __future__ import annotations

import logging
import os
from pathlib import Path

import numpy as np

from ..volume import SeriesTiff, SeriesWriter, open_volume


def resolve_model_dir(seg: dict) -> Path:
    """Trained-model folder, given either directly or the nnUNetv2_predict way.

    ``model_dir: /.../nnUNetTrainer__nnUNetPlans__2d``  or
    ``dataset: 222, configuration: 2d, trainer: nnUNetTrainer, plans: nnUNetPlans``
    (results_dir defaults to the ``nnUNet_results`` environment variable, as in nnU-Net).
    Same lookup as ``nnUNetv2_predict -d -c -tr -p``.
    """
    if seg.get("model_dir"):
        folder = Path(seg["model_dir"])
    else:
        if seg.get("dataset") is None:
            raise ValueError("nnunet2d segmenter needs model_dir or dataset")
        results = seg.get("results_dir") or os.environ.get("nnUNet_results")
        if not results:
            raise ValueError("nnunet2d: set results_dir in the config or the nnUNet_results environment variable")
        dataset = str(seg["dataset"])
        if dataset.isdigit():
            hits = sorted(Path(results).glob(f"Dataset{int(dataset):03d}_*"))
            if len(hits) != 1:
                raise FileNotFoundError(f"nnunet2d: expected one Dataset{int(dataset):03d}_* in {results}, found {len(hits)}")
            dataset_dir = hits[0]
        else:
            dataset_dir = Path(results) / dataset
        folder = dataset_dir / (f"{seg.get('trainer', 'nnUNetTrainer')}__{seg.get('plans', 'nnUNetPlans')}"
                                f"__{seg.get('configuration', '2d')}")
    if not (folder / "plans.json").exists():
        raise FileNotFoundError(f"nnunet2d: no trained model (plans.json) in {folder}")
    return folder


def _folds(value):
    """Like nnUNetv2_predict -f: list of fold numbers, a single number, or 'all'."""
    value = [value] if isinstance(value, (int, str)) else list(value)
    return tuple(v if str(v) == "all" else int(v) for v in value)


class NnUNet2D:
    def __init__(self, seg: dict):
        import torch
        from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor

        device = seg.get("device", "cuda:0")
        self.predictor = nnUNetPredictor(
            tile_step_size=seg.get("tile_step_size", 0.5), use_gaussian=True,
            use_mirroring=seg.get("use_mirroring", True),
            perform_everything_on_device=torch.cuda.is_available(),
            device=torch.device(device if torch.cuda.is_available() else "cpu"),
            verbose=False, allow_tqdm=False)
        self.predictor.initialize_from_trained_model_folder(
            str(resolve_model_dir(seg)), use_folds=_folds(seg.get("folds", [0])),
            checkpoint_name=seg.get("checkpoint", "checkpoint_final.pth"))
        self.transpose = bool(seg.get("transpose_xy", False))
        sy, sx = seg.get("spacing_yx", [1.0, 1.0])
        self.spacing = [999.0, float(sx), float(sy)] if self.transpose else [999.0, float(sy), float(sx)]

    def predict_block(self, block_zyx: np.ndarray) -> np.ndarray:
        """(z, Y, X) raw -> (z, Y, X) labels. A 2-D model predicts each z independently."""
        img = block_zyx.transpose(0, 2, 1) if self.transpose else block_zyx
        seg = self.predictor.predict_single_npy_array(img[None].astype(np.float32), {"spacing": self.spacing})
        seg = np.asarray(seg)
        return seg.transpose(0, 2, 1) if self.transpose else seg


def run(seg: dict, raw: Path, out: Path, cfg: dict) -> Path:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    model = NnUNet2D(seg)
    raw = Path(raw)
    names = [p.name for p in SeriesTiff(raw).files] if raw.is_dir() else None
    volume = open_volume(raw)
    z_batch = int(seg.get("z_batch", 16))
    dtype = np.dtype(seg.get("output_dtype", "uint8"))
    writer = SeriesWriter(out, names=names, compression=cfg["tiff"]["compression"])
    try:
        for z0 in range(0, volume.shape[0], z_batch):
            block = np.asarray(volume[z0:z0 + z_batch].compute())
            for plane in model.predict_block(block):
                writer.write(plane.astype(dtype))
            logging.info("nnU-Net slices %d/%d", min(z0 + z_batch, volume.shape[0]), volume.shape[0])
        return writer.close()
    except BaseException:
        writer.abort()
        raise


def check(seg: dict, raw_slice: Path, reference_nii: Path) -> dict:
    """Predict one raw TIFF slice and compare with an old nnUNetv2_predict output (.nii.gz)."""
    import nibabel as nib
    import tifffile

    model = NnUNet2D(seg)
    image = tifffile.imread(raw_slice)
    pred = model.predict_block(image[None])[0]
    ref = np.asarray(nib.load(str(reference_nii)).dataobj).squeeze()
    ref_yx = ref.T  # convert_to_nnunetv2 stored (X, Y)
    if ref_yx.shape != pred.shape:
        return {"match": False, "reason": f"shape {pred.shape} vs reference {ref_yx.shape}"}
    agree = float(np.mean((pred > 0) == (ref_yx > 0)))
    return {"match": agree > 0.999, "pixel_agreement": agree, "transpose_xy": model.transpose,
            "hint": "if agreement is low, flip transpose_xy in the config and run again"}
