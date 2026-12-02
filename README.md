<h1 align="center">Test-Time Adaptation for 3D Hand Reconstruction via Feature and Geometry Alignment</h1>

<p align="center">
  Haoran Duan &middot; Shilong Jin &middot; Wanjun Lv &middot; Liuxin Zhang &middot; Qianyin Wang &middot; Jungong Han
</p>

<p align="center">
  <a href="#installation">Installation</a> &nbsp;&middot;&nbsp;
  <a href="#data-preparation">Data Preparation</a> &nbsp;&middot;&nbsp;
  <a href="#source-preparation">Source Preparation</a> &nbsp;&middot;&nbsp;
  <a href="#adaptation">Adaptation</a> &nbsp;&middot;&nbsp;
  <a href="#evaluation">Evaluation</a>
</p>

## Overview

Adapt pretrained 3D hand reconstruction models to unlabelled target images through feature alignment and teacher–student consistency. The code supports **FastMETRO, HaMeR, Hamba and WiLoR**, with source feature statistics, H-Net training, optional Depth Pro enhancement and paired evaluation.

![Project overview](./fig.png)


## Installation

Use Python 3.10 or later and run the commands from the repository root. Install compatible PyTorch and torchvision builds for your platform, then install the remaining dependencies.

~~~sh
python -m pip install -r requirements.txt
~~~

Obtain the matching checkpoint and model YAML from the [upstream projects](third_party/README.md). Use trusted checkpoints and model assets. Create a JSON configuration with a `model` object. Paths can be absolute or relative to the JSON file.

~~~json
{
  "model": {
    "name": "wilor",
    "checkpoint": "<Path of WiLoR Checkpoint>",
    "model_config": "<Path of WiLoR Model YAML>",
    "mano_dir": "<Path of MANO Directory>",
    "mano_mean_params": "<Path of MANO Mean Parameters>"
  }
}
~~~

| Backbone | Configuration |
| --- | --- |
| **FastMETRO** | Set `name: fastmetro` and use the FastMETRO-L-H64 checkpoint. Set `model_config` to the HRNet-W64 YAML and `assets_dir` to the directory containing `mano_downsampling.npz` and the three `mano_195_adjmat_*.pt` files. Omit `mano_mean_params`. |
| **HaMeR** | Set `name: hamer` and use the matching checkpoint and model YAML. |
| **Hamba** | Set `name: hamba` and use CUDA. Install Triton for your PyTorch build and build the Oflex selective scan extension following the upstream instructions. If the extension is already compiled, set `kernel_dir` to its directory. |
| **WiLoR** | Use the released checkpoint, its model YAML and MANO mean parameters. |

For every backbone, `mano_dir` contains `MANO_RIGHT.pkl`. An optional `readout` selects the feature module. Use the same readout for source preparation and target adaptation.

## Data Preparation

Create a JSON Lines manifest with one square RGB crop per hand and a unique string ID for each record. Relative image paths are resolved against the manifest directory.

~~~jsonl
{"id":"<Sample ID>","image":"<Path of Hand Crop>","right":true}
~~~

Flip left-hand crops to canonical right-hand orientation before creating the manifest, then mark those records with `"right": false`. An optional `teacher_image` points to a registered enhanced crop of the same hand.

## Source Preparation

### Feature Statistics

Extract pooled source features and fit a principal component analysis (PCA) basis with per-axis statistics.

~~~sh
python -m hand_tta source --config '<Path of Model JSON>' \
  --manifest '<Path of Source Manifest>' --device cuda --batch-size '<Batch Size>' \
  --statistics '<Path of Source Statistics NPZ>' --rank '<PCA Rank>'
~~~

### H-Net Training

Run the source command on separate training and validation manifests, adding `--features '<Path of Paired Features NPZ>'` and `--labels '<Path of Source Annotation NPZ>'` to each run. These archives pair source features with geometric descriptors for H-Net training.

The source annotation archive contains `ids`, `joints` (N × 21 × 3) and `vertices` (N × 778 × 3), in metres and in the original handedness. Order joints as wrist, then thumb, index, middle, ring and little finger, from base to tip. Vertices follow MANO correspondence.

~~~sh
python -m hand_tta.hnet --train '<Path of Training Pairs>' \
  --validation '<Path of Validation Pairs>' --output '<Path of H-Net Checkpoint>' \
  --device cuda --batch-size '<Batch Size>' --epochs '<Epoch Count>' \
  --hidden-dim '<Hidden Width>' --depth '<Block Count>' --dropout '<Dropout>' \
  --learning-rate '<Learning Rate>' --weight-decay '<Weight Decay>' --seed '<Seed>'
~~~

## Adaptation

### Select Parameters

List candidate normalisation parameters and save the chosen names in a text file, one per line.

~~~sh
python -m hand_tta parameters --config '<Path of Model JSON>' --device cuda
~~~

### Configure Adaptation

Add an `adaptation` object alongside `model` in the JSON configuration. Replace each placeholder with its path or numeric value.

~~~text
"adaptation": {
  "parameters": "<Path of Selected Parameter Names>",
  "statistics": "<Path of Source Statistics NPZ>",
  "learning_rate": <Learning Rate>,
  "ema_decay": <EMA Decay>,
  "feature_weight": <Feature Loss Weight>,
  "variance_floor": <Positive Variance Floor>,
  "geometry_weight": <Geometry Loss Weight>,
  "geometry_terms": {"joints": <Joint Loss Weight>, "crop_uv": <Projection Loss Weight>}
}
~~~

Set a branch weight to zero to disable it. Geometry terms support `joints`, `vertices` and `crop_uv`. MANO regressors also supply `pose` and `shape`.

Add an `hnet` checkpoint path to weight teacher geometry using H-Net. The teacher uses RGB by default. For enhanced inputs, add `depth_checkpoint` and `depth_strength` for Depth Pro, or provide `teacher_image` in the manifest.

### Predict and Adapt

Run the baseline and adaptation commands on the same target manifest. Start a separate adaptation run for each target domain. Final predictions use the current EMA weights on original RGB. With feature alignment enabled, a final batch containing one hand uses EMA prediction without an adaptation update.

~~~sh
python -m hand_tta predict --config '<Path of Run JSON>' \
  --manifest '<Path of Target Manifest>' --device cuda --batch-size '<Batch Size>' \
  --output '<Path of Baseline Predictions NPZ>'
python -m hand_tta adapt --config '<Path of Run JSON>' \
  --manifest '<Path of Target Manifest>' --device cuda --batch-size '<Batch Size>' \
  --output '<Path of Adapted Predictions NPZ>'
~~~

## Evaluation

Predictions contain sample IDs, 3D joints and vertices in metres, and keypoints in model crop pixels. The evaluators match predictions to annotations by sample ID.

### 3D Reconstruction

Compare baseline and adapted predictions against the same reference archive. The 3D evaluator uses wrist-relative joints by default. Include `joint_mask` to mark annotated joints and `vertices` to report mesh errors.

~~~sh
python -m hand_tta.evaluation --baseline '<Path of Baseline Predictions NPZ>' \
  --adapted '<Path of Adapted Predictions NPZ>' --ground-truth '<Path of Reference NPZ>'
~~~

### 2D Keypoint Localisation

The 2D reference archive contains `ids`, `joints_2d` in original pixels, `confidence`, `box_side` and `crop_to_image`. The last array holds one 2 × 3 affine transform per sample, mapping model crop pixels to original pixels. Include the handedness flip in this transform where applicable.

~~~sh
python -m hand_tta.evaluation.pck --baseline '<Path of Baseline Predictions NPZ>' \
  --adapted '<Path of Adapted Predictions NPZ>' --ground-truth '<Path of 2D Reference NPZ>' \
  --thresholds '<PCK Threshold>'
~~~

## Project Structure

| Directory or Module | Purpose |
| --- | --- |
| [third_party/](third_party/) | Backbone and Depth Pro source, licences and upstream revisions |
| [hand_tta/backbones/](hand_tta/backbones/) | Shared prediction interface for the four backbones |
| [source_stats.py](hand_tta/source_stats.py) | Source PCA and per-axis statistics |
| [hnet.py](hand_tta/hnet.py) | H-Net training on labelled source hands |
| [adaptation.py](hand_tta/adaptation.py) | Feature alignment, teacher consistency and RGB EMA prediction |
| [depth_view.py](hand_tta/depth_view.py) | Depth-enhanced teacher inputs |
| [hand_tta/evaluation/](hand_tta/evaluation/) | 3D joint and mesh errors and 2D PCK |
