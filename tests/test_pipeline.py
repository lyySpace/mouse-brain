"""End-to-end run on a tiny synthetic brain (segmentation masks are given, BIRDS is faked)."""
import numpy as np
import pandas as pd
import tifffile
import yaml

from mousebrain.cli import main
from mousebrain.config import load_config
from mousebrain.naming import Paths
from mousebrain.register.ontology import descendant_ids, region_id

from conftest import write_series


def test_full_pipeline(tmp_path, rng, monkeypatch):
    data, out = tmp_path / "data", tmp_path / "out"
    shape = (12, 40, 50)
    raw_c = rng.integers(0, 500, shape, dtype=np.uint16)
    raw_t = rng.integers(0, 500, shape, dtype=np.uint16)
    write_series(data / "folderA" / "cfos_raw", raw_c)
    write_series(data / "folderA" / "th_raw", raw_t)
    cfg_dict = {
        "data_root": str(data), "output_root": str(out), "subjects": {"s01": {"folder": "folderA"}},
        "voxel_um": {"z": 4.0, "y": 1.82, "x": 1.82},
        "channels": {"cFOS": {"raw": "cfos_raw"}, "TH": {"raw": "th_raw"}},
        "registration": {"channel": "TH"},
        "quantify": {"channels": ["cFOS", "TH"], "double_positive": {"objects": "cFOS", "inside": "TH"},
                     "selected_acronyms": ["SCm"], "z_per_slab": 4, "chunk_size": [6, 20, 25]},
        "visualize": {"layers": [{"channel": "cFOS", "desc": "raw"}, {"channel": "cFOS", "desc": "maxima"}],
                      "regions": ["SCm", {"acronym": "SCm", "descendants": False},
                                  {"name": "SCmCP", "acronyms": ["SCm", "CP"]}]},
    }
    cfg_file = tmp_path / "project.yaml"
    cfg_file.write_text(yaml.safe_dump(cfg_dict))
    cfg = load_config(cfg_file)
    paths = Paths(cfg, "s01")

    # masks as the segmentation stage would write them: cubes of cFOS cells, TH covers left half
    cfos = np.zeros(shape, np.uint8)
    centers = [(3, 8, 8), (3, 8, 40), (8, 30, 12), (8, 30, 44)]
    for z, y, x in centers:
        cfos[z - 1:z + 2, y - 1:y + 2, x - 1:x + 2] = 255
    th = np.zeros(shape, np.uint8)
    th[:, :, :25] = 255
    write_series(paths.mask("cFOS"), cfos)
    write_series(paths.mask("TH"), th)

    assert main(["birds-prepare", "--config", str(cfg_file)]) == 0
    prepared = tifffile.imread(paths.atlas_input())
    geometry = yaml.safe_load(paths.atlas_manifest().read_text())
    assert list(prepared.shape) == geometry["atlas_shape"]

    # fake BIRDS: top half (native Y < 20) = SCm child id, rest = another region
    scm = [i for i in descendant_ids("SCm") if i != region_id("SCm")][0]   # a subregion of SCm
    atlas = np.full(prepared.shape, 672, np.uint16)        # 672 = CP
    atlas[: prepared.shape[0] // 2] = scm                  # atlas axis 0 = native Y
    paths.annotation().parent.mkdir(parents=True, exist_ok=True)
    tifffile.imwrite(paths.annotation(), atlas)
    assert main(["birds-check", "--config", str(cfg_file)]) == 0

    assert main(["quantify", "--config", str(cfg_file)]) == 0
    overview = pd.read_excel(paths.report(), sheet_name="Overview")
    full = overview.iloc[0]
    assert full["cFOS_component_count"] == 4
    assert full["double_positive_count"] == 2               # cells at x=8 and x=12 are inside TH
    assert full["cFOS_original_count"] == 4
    brain = pd.read_excel(paths.report(), sheet_name="full_brain")
    assert int(brain.loc[brain.acronym == "SCm", "cFOS_original_count"].iloc[0]) == 2

    assert main(["visualize", "--config", str(cfg_file)]) == 0
    for p in (paths.vis_layer("TH", "raw"), paths.vis_layer("cFOS", "raw"),
              paths.vis_layer("cFOS", "maxima"), paths.vis_region("SCm")):
        assert tifffile.imread(p).shape == prepared.shape, p
    maxima_vis = tifffile.imread(paths.vis_layer("cFOS", "maxima"))
    assert int((maxima_vis > 0).sum()) == 4
    region = tifffile.imread(paths.vis_region("SCm"))
    assert region[: prepared.shape[0] // 2].all() and not region[prepared.shape[0] // 2:].any()
    exact = tifffile.imread(paths.vis_region("SCm-only"))
    assert exact.sum() == 0              # fake atlas uses a child id of SCm, never the SCm id itself
    merged = tifffile.imread(paths.vis_region("SCmCP"))
    assert merged.all()                                     # SCm half + CP half


def test_register_on_other_channel(tmp_path, rng):
    """registration.channel decides which raw goes to BIRDS; names follow automatically."""
    data, out = tmp_path / "data", tmp_path / "out"
    shape = (6, 20, 25)
    write_series(data / "A" / "c", rng.integers(0, 500, shape, dtype=np.uint16))
    write_series(data / "A" / "t", rng.integers(0, 500, shape, dtype=np.uint16))
    cfg = {"data_root": str(data), "output_root": str(out), "subjects": ["A"],
           "channels": {"cFOS": {"raw": "c"}, "TH": {"raw": "t"}},
           "registration": {"channel": "cFOS"},
           "visualize": {"layers": [{"channel": "TH", "desc": "raw"}]}}
    f = tmp_path / "c.yaml"
    f.write_text(yaml.safe_dump(cfg))
    paths = Paths(load_config(f), "A")
    assert main(["birds-prepare", "--config", str(f)]) == 0
    assert paths.atlas_input().name == "A_ch-cFOS_desc-raw_space-atlas.tif"
    atlas = tifffile.imread(paths.atlas_input())
    paths.annotation().parent.mkdir(parents=True, exist_ok=True)
    tifffile.imwrite(paths.annotation(), np.full(atlas.shape, 672, np.uint16))
    assert main(["birds-check", "--config", str(f)]) == 0
    assert main(["visualize", "--config", str(f)]) == 0
    assert tifffile.imread(paths.vis_layer("cFOS", "raw")).shape == atlas.shape   # [5] now cFOS
    assert tifffile.imread(paths.vis_layer("TH", "raw")).shape == atlas.shape     # [10] now TH
