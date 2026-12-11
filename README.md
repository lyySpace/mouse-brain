# mouse brain

Whole-brain light-sheet pipeline: segmentation (cFOS, TH or any other channel) → BIRDS registration →
quantification report → Imaris visualization, in one package. Everything project-specific (channels,
models, regions, voxel size, paths) lives in a YAML config; the code contains no machine paths.

```
raw (series tiff) ──► segment ──► mask (series tiff) ─────────────┐
      │                                                           ▼
      └─► birds-prepare ──► atlas-space raw ──► BIRDS (manual, Fiji) ──► annotation
                                   │                                │
                                   │              quantify ◄────────┘ (atlas labels mapped lazily to native resolution)
                                   │                 │ report.xlsx, maxima masks
                                   ▼                 ▼
                              visualize ──► vis/*.tif ──► Windows: ImarisConvert ──► .ims
```

Design points:

* **No format conversion.** One reader opens series TIFF, TIFF stacks, Zarr, OME-Zarr and NIfTI directly.
* **No full-resolution annotation file.** Quantification maps the BIRDS atlas labels back to native
  resolution on the fly (nearest pixel centre), so a huge restored annotation is never written.
* **One resampling module** (`mousebrain/spaces.py`): raw uses block averaging, masks/maxima use block
  maximum, labels use nearest neighbour. Sizes follow the BIRDS preparation rule, so every atlas-space file
  lines up.
* **Nothing is computed twice.** Snakemake tracks files; an interrupted run resumes where it stopped.

---

## 1. Layout

```
mouse-brain/
├─ README.md
├─ LICENSE                   # MIT
├─ pyproject.toml              # pip install -e . provides the `mousebrain` command
├─ envs/core.yaml              # CPU env: I/O, registration pre/post-processing, quantification, Snakemake
├─ envs/seg.yaml               # GPU env: PyTorch + MONAI + nnU-Net v2
├─ configs/example.yaml        # config template (tracked by git)
├─ configs/local/              # your real configs (ignored by git)
├─ workflow/Snakefile          # the whole pipeline
├─ scripts/imaris_convert.ps1  # batch .ims conversion on Windows
├─ scripts/check_private.py    # blocks commits containing paths or private words
├─ src/mousebrain/
│  ├─ config.py  naming.py  volume.py  spaces.py  cli.py
│  ├─ segment/   chulab.py (Swin_UNETR etc.)  nnunet2d.py  engine/ (3D segmentation engine)
│  ├─ register/  birds.py  ontology.py
│  ├─ quantify/  run.py  engine/ (cell counting algorithms)
│  ├─ visualize/ export.py
│  └─ data/structures.csv     # Allen brain structure ontology
└─ tests/                      # synthetic-data tests, including a full pipeline run
```

## 2. Installation on a new machine (Linux server)

Requirements: Linux, conda (Miniforge or Miniconda), an NVIDIA GPU with drivers (for segmentation).

```bash
# 2.1 Get the code
git clone <repo-url> mouse-brain      # or unzip mouse-brain.zip
cd mouse-brain

# 2.2 CPU environment (quantification, registration pre/post-processing, Snakemake)
conda env create -f envs/core.yaml
conda activate mousebrain
pip install -e ".[dev]"
pytest -q                              # expect: 9 passed

# 2.3 GPU environment (segmentation)
conda env create -f envs/seg.yaml
conda activate mousebrain-seg
# Install PyTorch for your CUDA version (command from https://pytorch.org/get-started/locally/), e.g.:
pip install torch --index-url https://download.pytorch.org/whl/cu121
pip install -e ".[seg]"
python -c "import torch; print(torch.cuda.is_available())"   # expect: True

# 2.4 (optional) GPU quantification, in the mousebrain env
conda activate mousebrain
pip install -e ".[gpu]"                # CuPy for CUDA 12.x
```

If you rename the environments, update `envs:` in your config.

## 3. Configuration

### 3.1 Environment variables (real paths stay on the machine)

There are two independent groups of variables. Add both to `~/.bashrc`, then run `source ~/.bashrc`
(or open a new terminal) before `conda activate`, so they reach both environments.

**A. mouse-brain variables (defined by this repo).** Optional: they are only referenced as
`${...}` in your project config, so you may write real paths in `configs/local/*.yaml` instead.

```bash
export MOUSEBRAIN_DATA=/path/to/raw/data          # raw data root            -> data_root
export MOUSEBRAIN_OUT=/path/to/derived            # output root (can be the shared network drive) -> output_root
export MOUSEBRAIN_MODELS=/path/to/model/weights   # cFOS model weights       -> segmenters.<name>.model_path
```

**B. nnU-Net variables (official names fixed by nnU-Net, see
[nnU-Net: setting up paths](https://github.com/MIC-DKFZ/nnUNet/blob/master/documentation/set_environment_variables.md)).**
Usually already set on a machine where nnU-Net was installed; check with `echo $nnUNet_results`.

```bash
# >>> nnUNet_v1 path >>>   (nnU-Net v1 only; not used by this pipeline)
export nnUNet_raw_data_base="/path/to/nnUnetFrame/Dataset/v1/nnUNet_raw"
export nnUNet_preprocessed="/path/to/nnUnetFrame/Dataset/nnUNet_preprocessed"
export RESULTS_FOLDER="/path/to/nnUnetFrame/Dataset/v1/nnUNet_results"
# <<< nnUNet_v1 path <<<

# >>> nnUNet_v2 path >>>
export nnUNet_raw="/path/to/nnUnetFrame/Dataset/v2/nnUNet_raw"
export nnUNet_preprocessed="/path/to/nnUnetFrame/Dataset/nnUNet_preprocessed"
export nnUNet_results="/path/to/nnUnetFrame/Dataset/v2/nnUNet_results"   # holds Dataset222_*/
# <<< nnUNet_v2 path <<<
```

Of group B, this pipeline reads only `nnUNet_results`: with `results_dir: null`, the TH segmenter looks
for `$nnUNet_results/Dataset<id>_*/<trainer>__<plans>__<configuration>/fold_<f>/<checkpoint>`, exactly like
`nnUNetv2_predict`. The other lines are for nnU-Net training and do no harm. The TH model is therefore
**not** placed under `MOUSEBRAIN_MODELS`.

### 3.2 Model weights

Weights are not stored in git.

| Model type | Where it lives | Config fields |
| --- | --- | --- |
| `chulab` (Swin_UNETR, UNet, ...; PyTorch `.pth`) | any folder, e.g. under `$MOUSEBRAIN_MODELS` | `segmenters.<name>.model_path` |
| `nnunet2d` (nnU-Net v2, 2D) | your nnU-Net results folder, used in place | `segmenters.<name>.dataset` / `configuration` / `trainer` / `plans` / `folds` / `checkpoint` (or `model_dir`) |

The nnU-Net model is chosen exactly like `nnUNetv2_predict`, and nothing needs copying:

| `nnUNetv2_predict` | config key |
| --- | --- |
| `nnUNet_results` env variable | `results_dir` (null = use the env variable) |
| `-d 222` | `dataset: 222` |
| `-c 2d` | `configuration: 2d` |
| `-f 5` | `folds: [5]` (or `"all"`) |
| `-tr nnUNetTrainer` | `trainer: nnUNetTrainer` |
| `-p nnUNetPlans` | `plans: nnUNetPlans` |
| `-chk checkpoint_final.pth` | `checkpoint: checkpoint_final.pth` |
| `CUDA_VISIBLE_DEVICES=0` | `gpu: 0` |
| `-i` / `-o` | not needed: raw TIFF slices are read directly and the mask is written as TIFF slices |

### 3.3 Project config

```bash
cp configs/example.yaml configs/local/myproject.yaml
```

Edit:

* `subjects`: short ids (no `_`) mapped to raw folder names under `$MOUSEBRAIN_DATA`.
* `channels.<channel>.raw`: the series-TIFF folder inside each subject folder.
* `voxel_um`: native voxel size in µm.
* `segmenters`: model paths and inference parameters.
* `registration.channel`: the channel sent to BIRDS (e.g. `TH`). Set it to `cFOS` to register on cFOS
  instead; the BIRDS input then becomes `cache/<subject>_ch-cFOS_desc-raw_space-atlas.tif`, and you list
  `{channel: TH, desc: raw}` in `visualize.layers` to still export the other channel.
* `quantify`, `visualize`: channels to quantify, the double-positive pair, regions to export.
* `visualize.regions`: one mask file per entry; add or remove entries freely:

  ```yaml
  regions:
    - SCm                                   # SCm with all subregions      -> roi-SCm
    - RSPv                                  #                              -> roi-RSPv
    - {acronym: SCm, descendants: false}    # the SCm label only           -> roi-SCm-only
    - {name: RSP, acronyms: [RSPv, RSPd]}   # several regions in one mask  -> roi-RSP
  ```

  Acronyms and ids come from `src/mousebrain/data/structures.csv`; set `registration.structures` to use
  another ontology.

Check the config and every path:

```bash
conda activate mousebrain
mousebrain validate --config configs/local/myproject.yaml
```

## 4. Running

Run from the repo root in the `mousebrain` env. `--resources gpu=1` makes GPU steps run one at a time.
Put a target such as `birds_inputs` **before** the options: `--resources` takes several values and would
swallow a target written after it. Add `-n` for a dry run that only lists the steps.

### 4.1 Part 1: segmentation and BIRDS input

```bash
snakemake birds_inputs -s workflow/Snakefile --configfile configs/local/myproject.yaml \
          --cores 16 --resources gpu=1
```

Outputs:

* `<out>/<subject>/seg/<subject>_ch-<channel>_desc-mask_space-native/` (mask, series TIFF)
* `<out>/<subject>/cache/<subject>_ch-TH_desc-raw_space-atlas.tif` (the BIRDS input)
* `<out>/<subject>/cache/<subject>_desc-geometry_space-atlas.json` (geometry used by every later step)

### 4.2 Manual step: BIRDS

1. Open the BIRDS input (`cache/..._desc-raw_space-atlas.tif`) with BIRDS in Fiji and run the registration.
2. Export the annotation in the **same (resliced) dimensions**.
3. Save it as `<out>/<subject>/reg/<subject>_desc-annot_space-atlas.tif`.

`mousebrain validate` prints the exact path. If this step is missing, the pipeline stops and prints where
to save the file.

### 4.3 Part 2: quantification and visualization

```bash
snakemake -s workflow/Snakefile --configfile configs/local/myproject.yaml \
          --cores 16 --resources gpu=1
```

Outputs:

* `quant/<subject>_desc-report.xlsx`: Overview, full/left/right_brain, Selected_regions, Methods_parameters
* `quant/<subject>_desc-objects.csv.gz`: per-object details of the double-positive analysis
* `quant/<subject>_ch-<channel>_desc-maxima_space-native.tif`: detected cell centres per channel (one BigTIFF stack)
* `quant/_work/<channel>/`: per-channel reports (`cell_*_brain_report.xlsx/.csv`), `cell_counts.json`, `cell_coordinates.json`
* `quant/<subject>_desc-report.json`: the parameters used
* `vis/*_space-atlas*.tif`: raw, maxima and region masks for Imaris, all on the same atlas grid

### 4.4 Windows: convert to Imaris

`vis/` is on the shared network drive, so nothing needs uploading. In PowerShell on Windows:

```powershell
.\scripts\imaris_convert.ps1 -VisDir "\\server\share\...\s01\vis" `
    -ImarisConvert "C:\Program Files\Bitplane\ImarisConvert x64 10.x\ImarisConvert.exe"
```

Before the first run, check with `ImarisConvert.exe --help` that your version uses the `-i` and `-o` flags.
In Imaris, open the raw layer, add the others with Edit > Add Channels, then create Spots and Surfaces.

### 4.5 Single steps (without Snakemake)

```bash
conda run -n mousebrain-seg mousebrain segment --config C --subject s01 --channel cFOS
mousebrain birds-prepare --config C --subject s01
mousebrain birds-check   --config C --subject s01
mousebrain quantify      --config C --subject s01
mousebrain visualize     --config C --subject s01
```

Without `--subject`, every subject in the config is processed.

## 5. Checks before production use

1. **nnU-Net orientation.** The pipeline feeds TIFF slices to nnU-Net directly. Once per model, compare one
   slice with a reference `nnUNetv2_predict` prediction (.nii.gz) of the same slice:

   ```bash
   conda activate mousebrain-seg
   mousebrain nnunet-check --config C --segmenter nnunet_th \
       --raw-slice /path/to/TH_raw/Z0500.tif --reference /path/to/reference_pred/case500.nii.gz
   ```

   `pixel_agreement` should be close to 1. If it is low, set `transpose_xy: true` and compare again.
## 6. File names

```
<output_root>/<subject>/<stage>/<subject>[_ch-<channel>]_desc-<content>_space-<native|atlas>[_roi-<region>].<ext>
```

| Stage | File | Content |
| --- | --- | --- |
| raw | set by `channels.<channel>.raw` | raw data folders are never modified |
| seg | `s01_ch-cFOS_desc-mask_space-native/` | segmentation mask, series TIFF |
| cache | `s01_ch-TH_desc-raw_space-atlas.tif` | downsampled raw of the registration channel (BIRDS input) |
| cache | `s01_desc-geometry_space-atlas.json` | native ↔ atlas geometry |
| reg | `s01_desc-annot_space-atlas.tif` | BIRDS annotation (saved by you) |
| quant | `s01_desc-report.xlsx`, `s01_desc-objects.csv.gz` | report and per-object details |
| quant | `s01_ch-cFOS_desc-maxima_space-native.tif` | detected cell centres (one BigTIFF stack) |
| vis | `s01_ch-cFOS_desc-raw_space-atlas.tif`, `s01_ch-cFOS_desc-maxima_space-atlas.tif` | layers for Imaris |
| vis | `s01_desc-annot_space-atlas_roi-SCm.tif` | one mask per entry of `visualize.regions` |

## 7. Rules for a public repository

* Real paths live only in environment variables and `configs/local/` (git-ignored).
* Weights, logs and images never go into git.
* Install the commit checks:

  ```bash
  pre-commit install
  mkdir -p ~/.config/mousebrain
  nano ~/.config/mousebrain/private_words.txt   # one per line: person, machine, project and sample names
  ```

  Every commit runs gitleaks for secrets and `scripts/check_private.py`, which blocks `/mnt/`, `/home/`,
  `/Users/` and the words in that list. The list stays outside the repo. GitHub Actions runs the same checks.

## 8. Troubleshooting

### Installation

| Problem | Fix |
| --- | --- |
| `conda env create` fails with `PackagesNotFoundError: snakemake-minimal` | use the current `envs/core.yaml`: Snakemake is installed with pip, so no bioconda channel is needed |
| Snakemake will not install, or needs Python >= 3.11 | the environments must use Python 3.11 (`python=3.11` in `envs/*.yaml`); remove the old env with `conda env remove -n mousebrain` and create it again |
| Anaconda notices about Python 3.10 or `main-x` during install | information only, not an error |
| `torch.cuda.is_available()` prints `False` | install the PyTorch build that matches your CUDA driver (`nvidia-smi` shows the version), see section 2.3 |
| `pytest -q` does not show `9 passed` | run `pip install -e ".[dev]"` again inside the `mousebrain` env, then rerun |

### Configuration

| Problem | Fix |
| --- | --- |
| `Environment variable ${MOUSEBRAIN_DATA} is not set` | export the variables from section 3.1, `source ~/.bashrc`, then `conda activate` again; or write the real path in `configs/local/*.yaml` |
| `mousebrain validate` shows `MISSING` for a raw channel | the raw folder is not at `<data_root>/<folder>/<raw>`; fix `data_root`, `subjects.<id>.folder` or `channels.<channel>.raw` |
| Outputs end up one folder too deep | `output_root` should be the parent folder; each subject gets its own `<output_root>/<subject>/` |
| Subject id rejected or file names look wrong | subject ids must be short and contain no `_` |
| `unknown segmenter` | `channels.<channel>.segmenter` must match a name under `segmenters:` |

### Segmentation

| Problem | Fix |
| --- | --- |
| `nnunet2d: set results_dir ... or the nnUNet_results environment variable` | `echo $nnUNet_results` is empty: set it (section 3.1) or write `results_dir:` in the config |
| `expected one Dataset222_* in ...` | wrong `dataset` id, or `nnUNet_results` points to the v1 results folder; use the v2 folder |
| `no trained model (plans.json) in ...` | check `trainer`, `plans` and `configuration` match the folder name `<trainer>__<plans>__<configuration>` |
| `fold_5` or checkpoint not found | `folds` and `checkpoint` must match what exists in the model folder |
| nnU-Net mask looks rotated or mirrored | run `mousebrain nnunet-check` (section 5) and set `transpose_xy: true` if agreement is low |
| Wrong GPU is used | with `gpu: N` only that card is visible and it is called `cuda:0`, so set `device: cuda:0`; without `gpu:`, choose the card with `device: cuda:N` |
| Out of memory in segmentation | lower `segmenters.<name>.batch_size` (3D models) or `z_batch` (nnU-Net) |
| `ValueError: dictionary update sequence element #1 has length 1` | a target (e.g. `birds_inputs`) was written after `--resources gpu=1`; put it first: `snakemake birds_inputs -s ...` |
| `conda run` cannot find the environment | check that `envs.seg` matches the real environment name (`conda env list`) |

### Registration, quantification, visualization

| Problem | Fix |
| --- | --- |
| Pipeline stops at `birds_check` and prints a path | save the BIRDS annotation as in section 4.2, then run again |
| `BIRDS annotation shape ... != prepared input` | export from BIRDS in the same (resliced) dimensions as the BIRDS input |
| BIRDS annotation replaced | just run again; Snakemake sees the new file time and redoes quantification and visualization |
| `backend: gpu` fails with `No module named cupy` | `pip install -e ".[gpu]"` in the `mousebrain` env |
| Out of memory in quantification | lower `quantify.z_per_slab` or `quantify.chunk_size`; on GPU lower `gpu_memory_gb` |
| `Selected regions absent from full_brain: ...` | those acronyms have no voxels in this brain; the rest of the report is complete |
| left_brain / right_brain sheets are empty | expected: no hemisphere input is used |
| A step was interrupted | run the same command again; finished files are kept and only missing steps run |
| ImarisConvert fails on Windows | check the flags with `ImarisConvert.exe --help` (section 4.4) |

## 9. License and data attribution

The code is released under the [MIT License](LICENSE).

`src/mousebrain/data/structures.csv` is the brain structure ontology of the Allen Mouse Brain Common
Coordinate Framework (© Allen Institute for Brain Science), redistributed under the
[Allen Institute Terms of Use](https://alleninstitute.org/terms-of-use/). When publishing results, cite:
Wang Q. et al. (2020) *The Allen Mouse Brain Common Coordinate Framework: A 3D Reference Atlas.* Cell 181(4):936-953.

Third-party packages (PyTorch, MONAI, nnU-Net, etc.) are installed separately and keep their own licenses.
