# Morphology-guided landslide segmentation

PyTorch reference implementation for **Landslide Segmentation in Optical Remote Sensing Images of Loess Regions Based on Morphology-Guided Deformable Curvilinear Attention**.

The model takes an RGB image and predicts a binary mask of landslide and background pixels. The implementation combines a YOLO11 encoder with three components.

| Component | Role |
| --- | --- |
| **DCAM** · Deformable Curvilinear Attention | Samples features along curved spatial patterns at the P4 and P5 stages. |
| **SDAR** · Semantic–Detail Adaptive Recomposition | Uses spatial gates to combine semantic context and local detail during decoding. |
| **BDSC** · Boundary-Aware Deep–Shallow Consistency | Supervises auxiliary predictions during training. Deployment checkpoints omit the auxiliary heads. |

This release reconstructs the core method and experiment driver from the manuscript and model components. It includes training, ablations, evaluation and single-image inference. The original training data, split manifests, trained weights, historical results and external comparison models are outside this release. The examples below demonstrate the interface. Exact reproduction of published scores requires the corresponding data, splits and run settings.

## Quick start

Use Python 3.10 or newer in a fresh environment. Run commands from the directory containing these four files. The driver imports modules by filename, so keep the **`(2)`** suffix and remove any extra download suffix such as `(1)`.

| File | Purpose |
| --- | --- |
| `main(2).py` | Command-line interface, split validation, training and reporting |
| `yolo_yuyi_1(2).py` | YOLO11 encoder, DCAM, SDAR, segmentation head and losses |
| `landslide_seg_ablation(2).py` | Model variants, deployment parameter counts and structural checks |
| `landslide_best_inference_class(2).py` | Checkpoint loading, prediction and evaluation metrics |

Install a compatible PyTorch and torchvision pair for your hardware. For a CUDA build, select the appropriate command from the [PyTorch installation guide](https://pytorch.org/get-started/locally/). A default installation is shown below.

```bash
python -m pip install torch torchvision
python -m pip install "ultralytics==8.3.203" numpy scipy "Pillow>=9.1" "albumentations==2.0.8"
python "main(2).py" check --scale s
```

The CPU check uses a small synthetic input and requires no dataset or checkpoint. It checks gradients, gate normalization, the consistency schedule and agreement between training and deployment architectures in evaluation mode. On success, it prints `PASS: tensor checks only, no test-set evaluation` followed by parameter counts.

To inspect deployment parameter counts alone, run `python "main(2).py" counts --scale s`. Supported YOLO11 scales are `n`, `s`, `m`, `l` and `x`.

## Prepare the dataset

Create a UTF-8 CSV with one row per image–mask pair. Paths are relative to the CSV file. This excerpt illustrates the schema.

```csv
source,sample_id,group_id,split,image,mask
Huo,scene_001,site_001,train,images/scene_001.jpg,masks/scene_001.png
Hu,scene_002,site_002,val,images/scene_002.jpg,masks/scene_002.png
Hu,scene_003,site_003,test,images/scene_003.jpg,masks/scene_003.png
```

- Pair each RGB image with a single-channel mask of the same dimensions. Use 0 for background and 1 or 255 for landslide.
- Use `train`, `val` or `test` for the split. Assign each spatial group within a source to exactly one split. Derive group IDs from the original spatial records.
- Supply both sources for each selected domain. The driver reads your assignments and checks the number of samples and unique spatial groups against `COUNTS` in `main(2).py`.

### Manifest requirements

Each entry below is **samples / spatial groups** as required by the reference driver. For a new dataset, adapt `DOMAINS` and `COUNTS` to the verified split before training. The manifest checks rely on the supplied IDs and do not calculate geographic overlap.

| Domain | Source | Train | Validation | Test |
| --- | --- | ---: | ---: | ---: |
| `loess` | Huo | 16 / 16 | 3 / 3 | 5 / 5 |
| `loess` | Hu | 214 / 214 | 46 / 46 | 47 / 47 |
| `loess_like` | Hokkaido | 270 / 135 | 57 / 29 | 59 / 30 |
| `loess_like` | Moxizheng | 366 / 183 | 78 / 39 | 79 / 40 |

## Train and evaluate

Choose a **new output directory** for each run. The scale, image dimensions and boundary distances in this example are illustrative.

```bash
python "main(2).py" train split.csv runs/full --domain loess --scale s --variant full --size 512 512 --band 2 --tolerance 3
```

| Option | Meaning |
| --- | --- |
| `--domain` | `loess`, `loess_like` or `both`. With `both`, training and validation pool both domains and test results are reported separately. |
| `--size HEIGHT WIDTH` | Training crop and evaluation grid in pixels. Each dimension must be at least 32. |
| `--band` | Inner boundary-band radius for Boundary IoU, in evaluation-grid pixels. |
| `--tolerance` | Maximum Euclidean distance for a Boundary F1 contour match, in evaluation-grid pixels. |
| `--kappa`, `--eta` | DCAM curvature limit and residual offset coefficient. Defaults are 0.25 and 0.40. |

The driver trains from scratch for 100 epochs per seed with batch size 4. Seeds are 42, 123, 2025, 3407 and 5201. Each run selects the checkpoint with the highest validation mIoU and evaluates it on the selected test set(s).

### Ablations

Change `--variant` and the output directory while keeping the manifest and evaluation settings fixed.

| Experiment | Accepted variants |
| --- | --- |
| Baseline and sampling control | `baseline`, `dcnv2` |
| Single component | `dcam`, `sdar`, `bdsc` |
| Two components | `dcam_sdar`, `dcam_bdsc`, `sdar_bdsc` |
| Full method | `full` |
| DCAM component controls | `no_curvature`, `no_offset`, `no_attention` |

### Outputs

| File | Contents |
| --- | --- |
| `protocol.json` | Run configuration |
| `validation_<seed>.csv` | Per-epoch validation mIoU as a fraction |
| `deploy_<seed>.pt` | Selected deployment weights, architecture and input size |
| `runs.json` | Per-seed test metrics by domain, in percent |
| `summary.json` | Mean and sample standard deviation across the five runs |

Precision, Recall and F1 refer to landslide pixels. mIoU averages the landslide and background IoUs. Boundary IoU measures overlap between inner boundary bands. Boundary F1 combines contour matching in both directions. Counts are pooled across each test set before computing scores.

## Predict a single image

Use a deployment checkpoint produced by this driver and a fresh PNG output path.

```bash
python "main(2).py" predict runs/full/deploy_42.pt image.jpg prediction.png
```

The predictor restores the class scores to the original image dimensions before selecting the highest-scoring class at each pixel. The output is a single-channel PNG with background in black (0) and landslide in white (255).

## Manuscript

Ruhu Gao, Ximan Xia, Liangzhi Li, Wenkai Shi, and Zheng Han. *Landslide Segmentation in Optical Remote Sensing Images of Loess Regions Based on Morphology-Guided Deformable Curvilinear Attention*.
