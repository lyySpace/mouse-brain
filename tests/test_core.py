import numpy as np
import pytest
import tifffile

from mousebrain.naming import build_path, parse_path
from mousebrain.spaces import AtlasLabelView, AtlasSpace, center_nearest_indices, iter_low_planes, write_atlas
from mousebrain.volume import open_volume, sample_points

from conftest import write_series


def test_birds_size_rule():
    space = AtlasSpace((1201, 7346, 10083))
    assert space.low_shape == (601, 1469, 2017)       # Z ceil, Y/X round-half-up (BIRDS prepare-raw)
    assert space.shape == (1469, 601, 2017)           # Z and Y swapped


def test_naming_roundtrip():
    p = build_path("/out", "quant", "s01", "maxima", channel="cFOS", space="native", ext=".zarr")
    assert p.name == "s01_ch-cFOS_desc-maxima_space-native.zarr"
    e = parse_path(p)
    assert (e.subject, e.channel, e.desc, e.space, e.ext) == ("s01", "cFOS", "maxima", "native", ".zarr")
    with pytest.raises(ValueError):
        build_path("/out", "quant", "bad_name", "x")


def test_open_volume_formats(tmp_path, rng):
    vol = rng.integers(0, 1000, (5, 7, 9), dtype=np.uint16)
    series = write_series(tmp_path / "series", vol)
    tifffile.imwrite(tmp_path / "stack.tif", vol)
    np.save(tmp_path / "v.npy", vol)
    import nibabel as nib
    nib.save(nib.Nifti1Image(vol.transpose(2, 1, 0), np.eye(4)), tmp_path / "v.nii.gz")
    import zarr
    zarr.save_array(str(tmp_path / "v.zarr"), vol)
    for p in (series, tmp_path / "stack.tif", tmp_path / "v.npy", tmp_path / "v.nii.gz", tmp_path / "v.zarr"):
        np.testing.assert_array_equal(open_volume(p).compute(), vol, err_msg=str(p))
    pts = np.array([[0, 0, 0], [4, 6, 8], [2, 3, 1], [2, 0, 5]])
    np.testing.assert_array_equal(sample_points(open_volume(series), pts), vol[tuple(pts.T)])


def test_label_view_equals_restored_annotation(rng):
    space = AtlasSpace((11, 23, 31), (2, 5, 5), (1, 0, 2))
    atlas = rng.integers(0, 50, space.shape, dtype=np.uint16)
    # explicit restore exactly as BirdsPreprocessRestore.restore_annotation did
    low = atlas.transpose(1, 0, 2)
    zm, ym, xm = (center_nearest_indices(l, n) for l, n in zip(space.low_shape, space.native_shape))
    restored = low[zm][:, ym][:, :, xm]
    view = AtlasLabelView(atlas, space)
    np.testing.assert_array_equal(view[0:11], restored)
    np.testing.assert_array_equal(view.to_dask(4).compute(), restored)
    pts = np.stack([rng.integers(0, n, 40) for n in space.native_shape], axis=1)
    np.testing.assert_array_equal(view.sample(pts), restored[tuple(pts.T)])
    assert view[(3, 4, 5)] == restored[3, 4, 5]


def test_downsample_kinds(rng):
    space = AtlasSpace((4, 10, 10), (2, 5, 5), (1, 0, 2))
    mask = np.zeros(space.native_shape, np.uint8)
    mask[1, 7, 3] = 1                                   # single maxima voxel must survive
    planes = list(iter_low_planes(mask, space, "sparse"))
    assert planes[0][1, 0] == 1 and sum(int(p.sum()) for p in planes) == 1
    raw = np.full(space.native_shape, 10, np.uint16)
    assert all((p == 10).all() for p in iter_low_planes(raw, space, "intensity"))


def test_write_atlas_layout(tmp_path, rng):
    space = AtlasSpace((6, 15, 20), (2, 5, 5), (1, 0, 2))
    vol = rng.integers(0, 3, space.native_shape).astype(np.uint16)
    out = write_atlas(vol, space, "label", tmp_path / "a.tif")
    data = tifffile.imread(out)
    assert data.shape == space.shape
    low = np.stack(list(iter_low_planes(vol, space, "label")))
    np.testing.assert_array_equal(data, low.transpose(1, 0, 2))


def test_nnunet_model_lookup(tmp_path, monkeypatch):
    """dataset/configuration/trainer/plans resolve like nnUNetv2_predict -d -c -tr -p."""
    from mousebrain.segment.nnunet2d import _folds, resolve_model_dir
    model = tmp_path / "Dataset222_TH" / "nnUNetTrainer__nnUNetPlans__2d"
    model.mkdir(parents=True)
    (model / "plans.json").write_text("{}")
    monkeypatch.setenv("nnUNet_results", str(tmp_path))
    assert resolve_model_dir({"dataset": 222, "configuration": "2d"}) == model
    assert resolve_model_dir({"dataset": "Dataset222_TH", "results_dir": str(tmp_path)}) == model
    assert resolve_model_dir({"model_dir": str(model)}) == model
    assert _folds([5]) == (5,) and _folds("all") == ("all",)
