# Detection-Guided Adaptive Surface Sampling for Patient-Level Malignancy-Suspicion Classification in Lung CT

This repository contains the code for patient-level malignancy-suspicion classification from LUNA16/LIDC-IDRI CT volumes. The method uses a 3D nodule detector to guide the construction of a compact, patient-specific 2D representation that can be classified with standard 2D backbones.

## Method

The pipeline:

1. preprocesses each CT volume to isotropic spacing and a lung-focused field of view;
2. detects candidate pulmonary nodules with CPMNetv2;
3. retains the highest-confidence candidates at the selected operating point;
4. converts candidate centers and contours into control points for an adaptive RBF surface;
5. samples the CT volume along that surface to create a three-channel sampled image; and
6. predicts patient-level malignancy with a 2D classifier.

![Detection-guided adaptive surface sampling pipeline](assets/figure2_method.png)

*Figure 2. Detection-guided adaptive surface sampling. Detector candidates define the control points of the RBF surface; sampling the CT along this surface concentrates spatially separated abnormalities into one inspectable 2D representation.*

## Paper results

Pooled out-of-fold performance over the 10 patient-level LUNA16 test folds (`n = 796`). AUC uses continuous prediction scores; MCC, F1, and accuracy use the saved binary predictions. The soft slice-attention experiment used an actual batch size of 8.

| Family | Approach | AUC | MCC | F1 | Accuracy |
|---|---|---:|---:|---:|---:|
| Detector-guided adaptive | **Adaptive RBF (EfficientNetV2-S)** | **0.8149** | **0.4780** | **0.6806** | **0.7513** |
| Detector-guided adaptive | Adaptive Shepard (EfficientNetV2-S) | 0.7793 | 0.4308 | 0.6283 | 0.7324 |
| Non-adaptive 2D/2.5D | MIP axial (EfficientNetV2-S) | 0.6075 | 0.1604 | 0.5061 | 0.5930 |
| Non-adaptive 2D/2.5D | MIP tri-view (EfficientNetV2-S) | 0.6175 | 0.1556 | 0.5008 | 0.5917 |
| Non-adaptive 2D/2.5D | Central axial slice (EfficientNetV2-S) | 0.6153 | 0.1610 | 0.4668 | 0.6068 |
| Non-adaptive 2D/2.5D | Soft slice attention (EfficientNet-B0, half-frozen, batch 8) | 0.5482 | 0.0685 | 0.3908 | 0.5691 |
| Detector/geometric ablation | Detector top-score axial slice (EfficientNetV2-S) | 0.7632 | 0.4183 | 0.6267 | 0.7261 |
| Detector/geometric ablation | Fixed-control RBF | 0.5878 | 0.1109 | 0.4499 | 0.5791 |
| Detector/geometric ablation | Random-control RBF | 0.6105 | 0.1877 | 0.5207 | 0.6068 |
| Volumetric | 3D ResNet18 | 0.5659 | 0.0989 | 0.4870 | 0.5553 |
| Foundation model | Rad-JEPA-3D resize-32 | 0.5640 | 0.1248 | 0.4799 | 0.5779 |
| Foundation model | Rad-JEPA-3D sliding mean | 0.5791 | 0.1482 | 0.4906 | 0.5905 |
| Foundation model | Rad-JEPA-3D sliding max | 0.5678 | 0.1580 | 0.5155 | 0.5867 |
| Foundation model | Rad-JEPA-3D sliding mean+max | 0.5876 | 0.1503 | 0.5159 | 0.5804 |
| Foundation model | 3DINO-ViT partial fine-tuning, mean+max | 0.5169 | 0.0338 | 0.4097 | 0.5402 |

Adaptive RBF was the strongest evaluated configuration. Paired DeLong and exact McNemar tests against the planned comparators are reported in the paper.

## Repository layout

```text
bash/                         Experiment launchers, one folder per src/ package (see bash/README.md)
assets/                       Figures displayed in this README
src/det/CPMNetv2/             3D nodule detector
src/luna16_synthetic_2d/      Adaptive surface sampling and 2D classifiers
src/luna16_slice_attention_2p5d/  Full-volume soft slice-attention baseline
src/luna16_volume_3d/         3D ResNet18 volumetric baseline
src/luna16_radjepa_3d/        Frozen Rad-JEPA-3D linear-probe baseline
src/luna16_3dino_3d/          Partially fine-tuned 3DINO-ViT baseline
src/prs/                      Preprocessing and label-generation utilities
```

Large datasets, model checkpoints, generated outputs, experiment reports, and manuscript files are kept locally and excluded from Git.

## Installation

```bash
python3.10 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

Use Python 3.10 (the local validation environment). `requirements.txt` includes
CT preprocessing, NIfTI and LIDC annotation dependencies. GPU-enabled PyTorch
may need to be adapted to the local CUDA installation. Configure `pylidc`
with the local LIDC-IDRI DICOM location before rebuilding reader annotations.
See [foundation-model setup](FOUNDATION_MODELS.md) for external code, teacher
weights and the separate Rad-JEPA extraction environment.

## Data

Raw and preprocessed medical images are not distributed with the repository. The experiments expect local LUNA16/LIDC-IDRI volumes and patient-level split CSVs. The same patient grouping and labels are used across all 10 folds.

The fold assignments used in the paper are released in [`splits/`](splits/) (`luna16_classification_fold{0..9}.csv`). Fold `k` uses LUNA16 `subset{k}` as test set, `subset{k+1 mod 10}` as validation set and the other eight subsets for training. Each CSV lists all 888 LUNA16 scans with `seriesuid`, `lidc_id`, `split`, the scan-level label (`target`: 0 negative, 1 positive, 2 indeterminate and excluded) and the malignancy scores it was derived from; image paths are relative to `DATA_ROOT`. To use them, set `SPLITS_DIR=splits` or copy them to `data/processed/cv_splits/`. Trained model weights are available from the corresponding author upon reasonable request.

Typical local paths are:

```text
data/raw/LUNA16/              raw LUNA16 subsets and annotations
data/processed/               preprocessed volumes and masks (DATA_ROOT)
data/processed/cv_splits/     patient-level fold CSVs (SPLITS_DIR)
data/synthetic_2d/            sampled 2D images (SYNTHETIC_ROOT)
data/2d_baselines/            MIP / central-slice baseline images
outputs/                      checkpoints, predictions and metrics
```

Each entry can be a symlink to a larger disk; the launchers read these locations through the environment variables shown.

### Rebuilding LUNA16 malignancy labels and folds

The classification score uses LIDC-IDRI reader ratings **only for nodules matched
to the official LUNA16 references** in `annotations.csv`. A scan without a
LUNA16 reference receives an operational score of zero. The binary classifier
excludes scans whose maximum nodule mean is exactly 3. The intermediate
malignancy CSV can also contain an inherited `target` column from its mapping
input; the classification-fold generator ignores that column and computes its
own `target` and `target_name` from the score.

With the LUNA16 `.mhd` subsets, LIDC-IDRI `pylidc` database, and preprocessed
volumes available locally, run:

```bash
python -m src.prs.generate_luna16_scan_mapping \
  --luna-mhd-root data/raw/LUNA16 \
  --output-csv data/raw/LUNA16/luna16_all_seriesuid_to_lidc_id.csv
python -m src.prs.generate_luna_malignancy_csv \
  --match-source pylidc_mhd \
  --mapping-csv data/raw/LUNA16/luna16_all_seriesuid_to_lidc_id.csv \
  --annotations-csv data/raw/LUNA16/annotations/annotations.csv \
  --luna-mhd-root data/raw/LUNA16 \
  --recover-unmatched-nearest --allow-unmatched \
  --output-csv data/raw/LUNA16/luna16_mean_nodule_malignancy.csv
python -m src.det.SCPMNet.prepare_luna16_cv_splits \
  --preprocessed-root data/processed \
  --annotations-csv data/raw/LUNA16/annotations/annotations.csv \
  --output-dir data/processed/cv_splits
python -m src.prs.generate_luna16_classification_folds \
  --scores-csv data/raw/LUNA16/luna16_mean_nodule_malignancy.csv \
  --annotations-csv data/raw/LUNA16/annotations/annotations.csv \
  --detection-splits-dir data/processed/cv_splits \
  --output-dir data/processed/cv_splits
```

The detector fold CSVs contain all 888 scans, including 1,186 positive
reference-nodule rows and 287 negative-scan rows. The classification fold CSVs
also retain all 888 scans; the classifier skips the 92 `uncertain` rows. Local
CSV artifacts predate this documented rebuild sequence: the regenerated
classification fold labels agree with all 888 stored labels, while the numeric
score differs for one scan (`LIDC-IDRI-0340`). Rebuilding from the current
intermediate malignancy CSV gives that scan a score of 3.25 instead of the
stored 3.4; both scores yield the malignant class.

## Main experiments

The principal detector-guided experiment uses CPMNetv2 candidates with probability threshold `0.50` and `top-k = 4`, followed by RBF surface sampling and EfficientNetV2-S classification. It runs end to end with:

```bash
bash bash/preprocessing/luna16_preprocessing.sh
bash bash/preprocessing/reorganize_luna16_subsets.sh
bash bash/cpmnetv2/train_10fold.sh
bash bash/cpmnetv2/export_synthesis_predictions.sh
bash bash/luna16_synthetic_2d/generate_top4_minprob0.5_rbf.sh
bash bash/luna16_synthetic_2d/train_top4_minprob0.5_rbf.sh
```

The export step converts `test_predictions_test.csv` box dimensions to
`test_predictions.csv` radii (`max(w, h, d) / 2`), retaining voxel coordinates
on the processed CT grid and every candidate score. It checks that predictions
belong to the detector test fold. `DETECTOR_OUTPUT_DIR` selects the training
output root and `DETECTOR_PREDICTIONS` the normalized output root. A pooled
candidate CSV is also written for the frozen 3DINO detector-crop probe.

Every baseline in the results table has its own launcher; [`bash/README.md`](bash/README.md) maps scripts to experiments and lists the environment variables used to point them at local data and GPUs.

The soft slice attention baseline reported in the paper uses EfficientNet-B0 with approximately half of the backbone frozen (batch size 8, bf16 mixed precision, 100 epochs). The launcher defaults to an unfrozen EfficientNetV2-S, so the reported configuration is obtained with:

```bash
BACKBONE=efficientnet_b0 FREEZE_HALF_BACKBONE=1 CACHE_WRITE_FIRST_EPOCH_ONLY=1 \
OUTPUT_DIR=outputs/luna16_slice_attention_2p5d_effnetb0_half_frozen_v100_bs2 \
bash bash/luna16_slice_attention_2p5d/run_slice_attention_effnetv2s.sh
```

Grad-CAM explanations can be generated with `bash bash/luna16_synthetic_2d/gradcam_top4_minprob0.5_rbf.sh`, or directly with:

```bash
python -m src.luna16_synthetic_2d.explain_gradcam \
  --checkpoint /path/to/best.ckpt \
  --synthetic-images-dir /path/to/synthetic/images \
  --split-csv data/processed/cv_splits/luna16_classification_fold0.csv \
  --fold 0 \
  --backbone efficientnet_v2_s \
  --processed-dir /path/to/LUNA16_preprocessed \
  --clip-gt-to-lung \
  --require-gt-inside-visible-lung \
  --target-class predicted
```

The Rad-JEPA-3D baseline evaluates frozen whole-volume and sliding-window embeddings using linear probes trained with a 100-epoch maximum and validation-MCC early stopping (patience 30). The 3DINO-ViT baseline partially fine-tunes the final 12 transformer blocks and aggregates overlapping `112^3` windows through mean+max pooling. Neither foundation-model baseline uses detector candidates, nodule coordinates, or masks.

## Additional reproducibility tools

- [Paired DeLong/McNemar comparisons and Grad-CAM nodule-energy analysis](src/luna16_synthetic_2d/README.md#explanations-and-statistical-comparisons): commands, required inputs, and configurable prediction manifests.
- [Frozen 3DINO probes](src/luna16_3dino_3d/README_frozen_probe.md): whole-volume and detector-crop feature extraction, head training and pooled evaluation. These are additional analyses; the results table above reports the partial-fine-tuning experiment.

These tools consume local predictions, masks and checkpoints; generated
artifacts and patient data are not included in Git.
