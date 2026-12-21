# Cervi-LVSI

Official PyTorch implementation of **Cervi-LVSI**, a two-stage multi-sequence MRI deep learning framework combining an adapted **Hierarchical Uncertainty-Aware SegFormer (HUA-Seg)** tumor segmentation teacher with an **ROI-guided slice-level classification network** for noninvasive preoperative prediction of lymphovascular space invasion (LVSI) in cervical cancer.

## Framework Overview

1. **Stage 1 — Adapted HUA-Seg Tumor Segmentation Teacher (`HUA-Seg/`)**
   - Backbone: SegFormer MiT-B2 (`512 × 512`, 2 classes: background/tumor) trained across sagittal T2WI, axial DWI, and sagittal CE-T1WI slices containing manually delineated tumors (`fg_pixels > 0`, with tumor-free background slices excluded).
   - Uncertainty-aware adaptation parameters: encoder attention modulation `α = 1.2`, decoder feature refinement `β = 0.6`, lowest-variance quantile threshold `τ = 0.7`, and multi-scale uncertainty supervision weight `λ = 0.5`.
   - Training/validation uses the same LVSI-stratified slice-level 8:2 split (seed 42) as Stage 2, saved in a shared local manifest. Once trained, all HUA-Seg parameters are frozen for downstream LVSI classification.

2. **Stage 2 — ROI-Guided Slice Classification & Patient-Level Aggregation (`Cervi-LVSI/`)**
   - Independent SegFormer MiT-B2 classification encoder (without uncertainty modulation) processing single-sequence 2D MRI slices (`384 × 384`, ImageNet-normalized).
   - At each of the four encoder scales `s = 1..4`, the frozen HUA-Seg tumor probability map `R` is resized to `R_s`; dual independent `1 × 1 Conv–BN–GELU` branches produce global features `F_{g,s}` and ROI features `F_{r,s}` for global average pooling (`g_s`) and soft ROI-weighted pooling (`r_s = Σ R_{s,i} F_{r,s,i} / max(Σ R_{s,i}, 10^-6)`).
   - Cross-scale concatenation `z = Concat(g, r, |g - r|)` feeds a two-layer MLP classification head (`LayerNorm → Linear → GELU → Dropout(0.3) → Linear`) with softmax slice probability output.
   - Training uses label-smoothed cross-entropy (`0.05`) plus auxiliary global/ROI supervision (`weight = 0.3`), AdamW (`lr = 2e-4`, `weight_decay = 1e-4`), CosineAnnealingLR (`100` epochs, backbone frozen for the first `3` epochs), and an 8:2 LVSI-stratified slice-level split of tumor-containing slices (`seed = 42`).
   - Patient-level inference aggregates the top `min(32, N)` slices ranked by predicted LVSI-positive probability across available non-blank MRI slices without requiring manual tumor masks at inference.

3. **Stage 3 — Combined Clinical–Imaging Logistic Regression (`clinical_and_combined/`)**
   - L2-regularized multivariable logistic regression (`C = 1.0`, `lbfgs`) integrating z-score standardized patient-level Cervi-LVSI probability, ordinal FIGO stage group (`0–3`), and binary preoperative SCC-Ag (`>1.5` vs. `≤1.5 ng/mL`), fitted exclusively on the training cohort and applied to validation cohorts without refitting.

## Repository Structure

```text
Cervi-LVSI/
├── HUA-Seg/                        # Stage 1: Adapted HUA-Seg tumor segmentation teacher
│   ├── nets/
│   ├── utils/
│   ├── train.py
│   ├── eval_metrics.py
│   └── get_miou.py
├── Cervi-LVSI/                     # Stage 2: ROI-guided slice classifier & patient aggregation
│   ├── nets/
│   │   ├── backbone.py
│   │   ├── segformer.py
│   │   ├── segformer_cls.py
│   │   └── segformer_segcls.py
│   ├── utils/
│   ├── train_segformer_segcls_lvsi.py
│   ├── train_segformer_cls_lvsi.py  # Baseline classifier (patient-grouped split; not the main model)
│   └── screen_seg_teacher_lvsi.py
├── clinical_and_combined/          # Stage 3: Clinical & combined L2 logistic model evaluation
│   └── evaluate_combined_model.py
├── lvsi_split.py                   # Shared slice inventory, split and manifest
├── requirements.txt
├── .gitignore
├── LICENSE
└── README.md
```

## Installation

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Usage

### 1. Stage 1 — Train HUA-Seg Tumor Segmentation Teacher
Prepare VOC-style 2D tumor-containing slices (`HUA-Seg/VOCdevkit/VOC2007/JPEGImages/*.jpg` and binary masks `SegmentationClass/*.png` with pixel values 0/1), plus the patient LVSI label spreadsheet. The label columns default to patient ID in column 0 and LVSI in column 8 (zero-based); slice filenames start with the numeric patient ID and an underscore. Run from the repository root:

```bash
cd HUA-Seg
python voc_annotation.py --xls-path /path/to/labels.xls --sequence all --seed 42 --val-ratio 0.2
python train.py
cd ..
```

### 2. Stage 2 — Train ROI-Guided Cervi-LVSI Classifier
Provide the trained frozen HUA-Seg teacher checkpoint (`--teacher-ckpt`), pretrained SegFormer-B2 initialization (`--segformer-ckpt`), and the same slice directories and label spreadsheet as Stage 1. Pass the Stage 1 manifest to reuse the exact split. The manifest is local research data and must not be committed. Without a manifest, the same default seed and slice-stratification algorithm regenerate the split for an identical dataset. The split is slice-level, not an independent patient-level holdout.

```bash
cd Cervi-LVSI
python train_segformer_segcls_lvsi.py \
  --image-dir ../HUA-Seg/VOCdevkit/VOC2007/JPEGImages \
  --mask-dir ../HUA-Seg/VOCdevkit/VOC2007/SegmentationClass \
  --xls-path /path/to/labels.xls \
  --split-manifest ../HUA-Seg/VOCdevkit/VOC2007/ImageSets/Segmentation/split_manifest.csv \
  --sequence all \
  --input-mode image \
  --phi b2 \
  --teacher-phi b2 \
  --input-size 384 \
  --segformer-ckpt /path/to/segformer_b2_weights_voc.pth \
  --teacher-ckpt /path/to/teacher_hua_seg_mitb2_best.pth \
  --epochs 100 \
  --batch-size 16 \
  --lr 2e-4 \
  --weight-decay 1e-4 \
  --dropout 0.3 \
  --freeze-backbone-epochs 3 \
  --aux-cls-loss-weight 0.3 \
  --grad-clip-norm 1.0 \
  --label-smoothing 0.05 \
  --val-ratio 0.2 \
  --patient-pool topk_mean \
  --patient-topk 32 \
  --seed 42
cd ..
```

The separate `train_segformer_cls_lvsi.py` script is a baseline-only classifier without the frozen ROI teacher and intentionally retains a patient-grouped split; it is not the primary paper model entry point.

### 3. Stage 3 — Fit & Evaluate Combined Logistic Regression Model

```bash
python clinical_and_combined/evaluate_combined_model.py \
  --input-csv /path/to/patient_level_features.csv \
  --train-cohort TC \
  --cutoff 0.50 \
  --n-boot 1000 \
  --seed 2026
```

## Pretrained Model Weights

Trained model weights (`teacher_hua_seg_mitb2_best.pth` and `student_orig_fg_best_ep54.pth`) exceed GitHub's 100 MB single-file limit and should be distributed via **GitHub Releases** of this repository (without any patient imaging or clinical data).

## Data Availability

Patient-level MRI images and clinical records are not publicly available due to institutional privacy restrictions and ethics board regulations, but may be made available from the corresponding author upon reasonable request.

## License

This project is released under the MIT License. See [LICENSE](LICENSE) for details.
