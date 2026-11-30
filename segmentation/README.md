# Paved-surface segmentation (Stage 3)

This folder holds the point-cloud segmentation step of the staged human-in-the-loop UAV–SfM pipeline:
the trained Point Transformer Lite checkpoint used in the paper, the training code, and the
configurations of the five-backbone comparison (Section 3.3, Tables 9 and 10). The segmenter labels
each point of the dense SfM cloud as paved parking surface or background; its output is the input that
the operator outlines at Gate 1 before the DEM is rasterised.

## Contents

```
segmentation/
├── checkpoints/
│   └── pt_lite_bs8_ep80_seed42.pt      # trained Point Transformer Lite (bs8 / ep80), seed 42
├── bridge_segment/                     # training / evaluation / inference package
│   ├── model.py                        # all five backbones (build_model)
│   ├── dataset.py, train.py, evaluate.py, metrics.py, config.py
│   └── infer.py, preprocess.py, pc_io.py
├── configs/
│   ├── *_retrain20260916.json          # seed-42 run of each backbone (as reported)
│   └── parking_area_*.json             # base configs; multiseed_parking.py derives seeds 7, 123, 2024
├── scripts/
│   ├── prepare_parking_binary_dataset.py   # PLY reading, voxel matching and block helpers
│   ├── prepare_parking_natural_dataset.py  # builds the block dataset the configs train on
│   ├── retrain_parking_instrumented.py     # trains the five backbones, seed 42, one at a time
│   ├── multiseed_parking.py                # seeds 7, 123 and 2024 for all five backbones
│   ├── benchmark_parking_checkpoints.py    # inference timing (Table 9)
│   └── infer_parking_full_scene.py         # segments a complete scene cloud
└── requirements.txt
```

The package is named `bridge_segment` because it comes from the authors' general point-cloud
segmentation code base; the name is kept so that the commands below and the configuration stored inside
the checkpoint stay valid.

## The checkpoint

| Item | Value |
|---|---|
| File | `checkpoints/pt_lite_bs8_ep80_seed42.pt` (3,976,662 bytes) |
| SHA-256 | `ce237fd48701d9a7c566c0d685e1415ef2ece05f143c34ce06c328fb9e02d56c` |
| Backbone | Point Transformer Lite, 0.98 M parameters, k = 16, dropout 0.15 |
| Training | batch 8, 80 epochs, AdamW, cosine 1e-3 → 1e-5, mixed precision, seed 42 |
| Selection | highest validation mIoU, reached at epoch 43 of 80 (validation mIoU 0.8596) |
| Input | 4,096-point blocks of 10 m, features XYZ (locally normalised) + RGB + normals |
| Classes | 0 = background, 1 = parking_area (paved surface) |
| Trained on | PyTorch 2.12 + CUDA 13.0, NVIDIA RTX 5090, 0.23 h |

This is the configuration marked as chosen in Table 10. The table reports the mean and standard
deviation over seeds 42, 7, 123 and 2024; this file is the seed-42 run.

The checkpoint is a dictionary with `model_state`, `config`, the label mapping and run metadata
(GPU, software versions, timestamps). The weights are published exactly as trained; the workstation
name and local file paths were removed from the metadata.

Loading it:

```python
import torch
from bridge_segment.model import build_model

ckpt = torch.load("checkpoints/pt_lite_bs8_ep80_seed42.pt", map_location="cpu", weights_only=False)
model = build_model(ckpt["config"]["model"], input_channels=ckpt["input_channels"],
                    num_classes=ckpt["num_classes"])
model.load_state_dict(ckpt["model_state"])
model.eval()
```

## Data

The raw point clouds are not public because they contain commercially confidential site information
(see the Data availability statement of the paper), so the processed training blocks are not included
either. Scene identifiers in the scripts are anonymised (`scene_1` … `scene_6`). To train on your own
data, place for each scene

- `data/raw/all/<scene>.ply`: the complete dense cloud, binary PLY with `x y z`, `red green blue` and
  `nx ny nz`;
- `data/raw/gt/<scene>_gt.ply`: the subset of that cloud that is paved parking surface.

Points of the complete cloud that fall in a 0.10 m voxel occupied by the subset are labelled
`parking_area`. Edit `DEFAULT_PAIRS` in `scripts/prepare_parking_binary_dataset.py` to list your
scenes, or pass `--scenes`.

## Usage

Run all commands from this `segmentation/` folder.

```bash
pip install -r requirements.txt

# 1. build the block dataset (80/10/10 block split, seed 42)
python scripts/prepare_parking_natural_dataset.py

# 2. train one configuration
python -m bridge_segment.train --config configs/parking_area_point_transformer_lite_natural_ep80_retrain20260916.json

# 2b. or the whole comparison: five backbones at seed 42, then seeds 7, 123 and 2024
python scripts/retrain_parking_instrumented.py
python scripts/multiseed_parking.py --seeds 7 123 2024

# 3. segment a complete scene with the released checkpoint
python scripts/infer_parking_full_scene.py \
  --source data/raw/all/scene_1.ply \
  --config configs/parking_area_point_transformer_lite_natural_ep80_retrain20260916.json \
  --checkpoint checkpoints/pt_lite_bs8_ep80_seed42.pt \
  --output outputs/scene_1_pred.ply --preview outputs/scene_1_preview.png \
  --summary outputs/scene_1_summary.json --cache-dir outputs/cache_scene_1
```

The original runs were not deterministic (`deterministic: false`), so retraining reproduces the
reported figures up to seed-to-seed variation rather than exactly.

## Changes from the code as run

The code is published as it was used, with these edits only: default input and output paths changed
from the authors' workstation to relative paths (the dataset script's default output now matches the
`processed_dir` in the configs), scene identifiers anonymised, the two run scripts call the current
Python interpreter instead of a Windows virtual environment, and the internal `_retrain_note` in the
seed-42 configs replaced by the `_note` described above.
