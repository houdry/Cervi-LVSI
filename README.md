# Cervi-LVSI Fold01

Research code and model checkpoints for an MRI-based cervical cancer lymphovascular space invasion (LVSI) classifier. The model processes one two-dimensional MRI slice at a time. A frozen HUA-Seg teacher generates a tumor probability map for soft ROI pooling alongside features from a separate MiT-B2 encoder.

## Run inference

1. Download the release parts for `student_bg_lr5e5_best_ep22.pth` and `teacher_hua_seg_mitb2_best.pth` from the [Fold01 release](https://github.com/houdry/Cervi-LVSI/releases/tag/fold01-20261215). Put them in `models/` and restore the two checkpoints. The script verifies every part and the reconstructed files against the [model manifest](models/MODEL_WEIGHTS_MANIFEST.json).

   With the GitHub CLI, download both sets of parts in one command.

   ```bash
   gh release download fold01-20261215 --repo houdry/Cervi-LVSI --dir models \
     --pattern 'student_bg_lr5e5_best_ep22.pth.part*' \
     --pattern 'teacher_hua_seg_mitb2_best.pth.part*'
   ```

   ```bash
   python3 restore_weights.py student_bg_lr5e5_best_ep22.pth teacher_hua_seg_mitb2_best.pth
   ```

2. Set up the inference environment with Python 3.10 or later.

   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   python -m pip install -r requirements-inference.txt
   ```

3. Prepare 512 × 512 grayscale JPEG slices for one patient. The experiment used T2WI, DWI, and contrast-enhanced T1WI slices with per-slice min–max normalization. Use a separate invocation for each patient.

   ```bash
   python score_slices.py inputs/patient_a/*.jpg
   ```

The scorer bilinearly resizes the slices to 384 × 384, replicates grayscale to three channels, and applies ImageNet normalization. It returns probabilities in input order and an imaging score equal to the mean of the highest 32 slice probabilities, or all scores when fewer than 32 slices are available. The default device is CPU. Use `--device cuda` when available or `--checkpoint` to select a different released student. Each student pairs with the same frozen teacher. The scorer automatically uses the teacher file beside the student, or a path supplied with `--teacher`.

Download all release files and run `python3 restore_weights.py` without arguments to reconstruct and verify the complete model set. [The repository checksum list](models/SHA256SUMS.txt) records the reconstructed model file hashes. The Release checksum list covers individually downloadable assets.

## Code and checkpoints

- `code/HUA-Seg/` contains the segmentation teacher training code.
- `code/Cervi-LVSI/` holds the original classification source. `code/source_overlay/` is the Fold01 runtime used by the scorer.
- `code/scripts/` and `configs/` contain the archived run scripts and training settings. Reproducing the original cohort experiment requires institutionally authorized inputs supplied separately.
- The release provides five student checkpoints, one standalone segmentation teacher, and a VOC initialization checkpoint. All original parameter tensors are retained. The common teacher tensors are stored once in the standalone checkpoint, and the evaluator reconstructs the original model at load time. Local training paths and reported training metrics were removed from the student checkpoint metadata. The standalone weights match their archive versions. The teacher and student files are transferred in lossless parts.

[Training configuration](configs/hyperparameters_and_protocol.md) · [Model manifest](models/MODEL_WEIGHTS_MANIFEST.json) · [Classifier code license](code/Cervi-LVSI/LICENSE) · [Teacher code license](code/HUA-Seg/LICENSE)

Fold01 used a slice-level development split. These research checkpoints correspond to the archived Fold01 experiment. Patient images, masks, patient labels, predictions, and research result files are managed separately.
