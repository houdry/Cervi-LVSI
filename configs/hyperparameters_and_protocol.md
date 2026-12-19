# Fold01 training configuration

The HUA-Seg MiT-B2 teacher is trained on 512 × 512 slices with segmentation masks, then frozen. The classification student accepts one 384 × 384 slice per forward pass and combines global features with features pooled using the teacher's soft tumor probabilities.

| Setting | Shared teacher | Foreground-only student | Background-inclusive student |
| --- | --- | --- | --- |
| Training epochs | 100 | 100 | 30 |
| Batch size | 8 | 16 | 16 |
| Optimizer | AdamW | AdamW | AdamW |
| Configured initial learning rate | 1e-4 before batch scaling | 2e-4 | 5e-5 |
| Weight decay | 0.01 | 1e-4 | 1e-4 |
| Student backbone freeze | — | First 3 epochs | First 3 epochs |
| Student dropout | — | 0.30 | 0.30 |
| Student label smoothing | — | 0.05 | 0.05 |
| Student auxiliary loss weight | — | 0.30 | 0.30 |

The teacher objective uses cross-entropy, Dice loss, and a multi-scale uncertainty term. Each student uses label-smoothed cross-entropy with global and ROI auxiliary terms. The original training environment used Python 3.10.20, PyTorch 2.0.1 with CUDA 11.8, and torchvision 0.15.2. See [the machine-readable configuration](hyperparameters_and_protocol.json) for the run settings.
