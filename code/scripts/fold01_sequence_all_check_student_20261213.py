import csv
import sys
from pathlib import Path

import torch

root = Path(sys.argv[1]).resolve()
run = root / 'fold01/sequence_all'
cls = run / 'classification'
voc = run / 'segmentation/VOCdevkit/VOC2007'
sys.path.insert(0, str(cls / 'source_overlay'))
from train_segformer_segcls_lvsi import load_lvsi_slice_samples
from nets.segformer_segcls import SegFormerSegGuidedClassifier, load_partial_state_dict

torch.set_num_threads(1)
with (run / 'fold_assignment_PRIVATE.csv').open() as stream:
    labels = {row['image_id']: int(row['lvsi']) for row in csv.DictReader(stream)}
samples, _ = load_lvsi_slice_samples(str(voc / 'JPEGImages'), str(voc / 'SegmentationClass'), str(cls / 'labels_PRIVATE.xls'), 'Sheet1', 0, 8, r'^(\d+)_', 'all')
assert len(samples) == len(labels) and {sample.image_id: int(sample.label) for sample in samples} == labels
print('LABEL_ALIGNMENT_OK', len(labels), flush=True)
model = SegFormerSegGuidedClassifier(phi='b2', pretrained_backbone=False).eval()
info = load_partial_state_dict(model, str(root / 'incoming/segformer_b2_weights_voc.pth'))
parameters = {name for name, _ in model.named_parameters() if not name.startswith('teacher.')}
backbone = {name for name in parameters if name.startswith('backbone.')}
loaded = set(info['loaded_keys'])
assert backbone <= loaded and not info['skipped_shape']
print('VOC_STUDENT_INIT', len(backbone & loaded), '/', len(backbone), 'student tensors', len(parameters & loaded), '/', len(parameters), 'skip', info['skipped_no_target'], flush=True)
with torch.no_grad():
    logits, roi = model(torch.zeros((1, 3, 384, 384)))
assert logits.shape == (1, 2) and roi.shape == (1, 1, 384, 384)
assert torch.isfinite(roi).all() and float(roi.min()) >= 0 and float(roi.max()) <= 1
assert not model.teacher.training and all(not param.requires_grad for param in model.teacher.parameters())
print('JPG_ONLY_INPUT_CONTRACT_OK', tuple(logits.shape), tuple(roi.shape), flush=True)
