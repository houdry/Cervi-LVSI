import csv
import hashlib
import json
import os
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms import InterpolationMode
from torchvision.transforms import functional as TF

COHORTS = ('EVC1', 'EVC2', 'EVC3', 'PVC')
MODALITIES = {'T2': 'sagt2', 'DWI': 'axdwi', 'CE': 'sag_c'}
CHECKPOINTS = (
    ('ep10', 'ckpt_ep10.pth', 10), ('ep20', 'ckpt_ep20.pth', 20),
    ('ep30', 'ckpt_ep30.pth', 30), ('ep50', 'ckpt_ep50.pth', 50),
    ('ep80', 'ckpt_ep80.pth', 80), ('best', 'segcls_b2_all_image_best.pth', None),
    ('last', 'segcls_b2_all_image_last.pth', 100),
)


def sha(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1048576), b''):
            digest.update(block)
    return digest.hexdigest()


class JPGDataset(Dataset):
    def __init__(self, data, rows):
        self.data = data
        self.rows = rows

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        cohort, case, label, modality, stem = self.rows[index]
        path = self.data / MODALITIES[modality] / 'JPEGImages' / (stem + '.jpg')
        with Image.open(path) as image:
            if image.mode != 'L' or image.size != (512, 512):
                raise ValueError('unexpected native JPG dimensions or channels')
            resized = TF.resize(image.convert('RGB'), [384, 384], interpolation=InterpolationMode.BILINEAR)
        tensor = TF.normalize(TF.to_tensor(resized), [0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        return tensor, index


def main():
    root = Path(sys.argv[1]).resolve()
    cls = root / 'fold01/sequence_all/classification'
    ckpt_dir = cls / 'checkpoints'
    sealed = dict((line.split()[1], line.split()[0]) for line in (ckpt_dir / 'SHA256SUMS.txt').read_text().splitlines())
    assert set(sealed) == {name for _, name, _ in CHECKPOINTS}
    assert all(sha(ckpt_dir / name) == digest for name, digest in sealed.items())
    sys.path.insert(0, str(cls / 'source_overlay'))
    from nets.segformer_segcls import SegFormerSegGuidedClassifier, assemble_student_state, inspect_segmentation_checkpoint
    from train_segformer_cls_lvsi import aggregate_patient_probs, binary_auc_score

    data = root / 'data/LVSI_Native_2DMinMax512_Full_20261213'
    conflicts = json.loads((data / 'summary.json').read_text())['label_conflicts']
    excluded = {(r['cohort'], str(r['case']).lstrip('0')) for r in conflicts if r['cohort'] == 'EVC2'}
    assert len(excluded) == 1
    rows = []
    labels = {}
    stems = set()
    with (data / 'slice_usage_PRIVATE.csv').open(newline='') as stream:
        for row in csv.DictReader(stream):
            cohort, case = row['cohort'], row['case']
            if cohort not in COHORTS or (cohort, case.lstrip('0')) in excluded:
                continue
            modality, name = row['modality'], row['jpg_stem']
            label = int(row['lvsi'])
            assert label in (0, 1) and labels.setdefault((cohort, case), label) == label
            assert (modality, name) not in stems
            stems.add((modality, name))
            rows.append((cohort, case, label, modality, name))
    assert {row[0] for row in rows} == set(COHORTS)
    loader = DataLoader(JPGDataset(data, rows), batch_size=16, shuffle=False, num_workers=4, pin_memory=True)
    out = cls / 'external_readout'
    out.mkdir()
    teacher_file = root / 'fold01/sequence_all/segmentation/logs/best_epoch_weights.pth'
    teacher_meta = inspect_segmentation_checkpoint(str(teacher_file), default_num_classes=2)
    net = SegFormerSegGuidedClassifier(phi='b2', pretrained_backbone=False, teacher_phi='b2',
        teacher_num_classes=int(teacher_meta['num_classes']),
        teacher_uncertainty_constraint=bool(teacher_meta['uncertainty_constraint'])).cuda().eval()
    results = []
    for tag, name, epoch in CHECKPOINTS:
        ckpt = torch.load(str(ckpt_dir / name), map_location='cpu')
        actual_epoch = int(ckpt['epoch'])
        assert (epoch is None or epoch == actual_epoch) and ckpt['args']['sequence'] == 'all'
        net.load_state_dict(assemble_student_state(ckpt, teacher_file), strict=True)
        del ckpt
        net.eval()
        scores = np.empty(len(rows), dtype=np.float64)
        foreground = np.empty(len(rows), dtype=np.int64)
        with torch.no_grad():
            for x, indices in loader:
                logits, r = net(x.cuda(non_blocking=True))
                where = indices.numpy()
                scores[where] = torch.softmax(logits, dim=1)[:, 1].cpu().numpy()
                foreground[where] = (r >= 0.5).flatten(1).sum(1).cpu().numpy()
        assert np.isfinite(scores).all()
        with (out / (tag + '_slice_predictions_PRIVATE.csv')).open('w', newline='') as stream:
            writer = csv.writer(stream)
            writer.writerow(['cohort', 'case', 'lvsi', 'modality', 'jpg_stem', 'probability', 'teacher_fg_pixels'])
            for row, prob, fg in zip(rows, scores, foreground):
                writer.writerow((*row, prob, fg))
        for cohort in COHORTS:
            all_indices = [i for i, row in enumerate(rows) if row[0] == cohort]
            by_case = defaultdict(list)
            for i in all_indices:
                by_case[rows[i][1]].append(i)
            restricted = []
            fallbacks = 0
            for indices in by_case.values():
                filtered = [i for i in indices if foreground[i] > 0]
                fallbacks += not filtered
                restricted.extend(filtered or indices)
            case_labels = Counter(labels[(cohort, case)] for case in by_case)
            for mode, k, indices, label in [('topk_mean', 32, all_indices, 'top32_all'),
                ('mean', 3, all_indices, 'mean_all'), ('topk_mean', 3, all_indices, 'top3_all'),
                ('topk_mean', 32, restricted, 'top32_teacher_fg_or_all')]:
                y, p = aggregate_patient_probs([rows[i][1] for i in indices],
                    np.array([rows[i][2] for i in indices]), scores[indices], mode, k)
                assert len(y) == len(by_case) and len(set(y)) == 2
                results.append((tag, actual_epoch, cohort, label, len(y), case_labels[0], case_labels[1],
                    len(indices), fallbacks if indices is restricted else 0, binary_auc_score(y, p), sealed[name]))
        print('EXTERNAL_READOUT_OK', tag, actual_epoch, flush=True)
    with (out / 'AUC_trajectory.csv').open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['checkpoint', 'epoch', 'cohort', 'aggregation', 'n_patients', 'n_negative', 'n_positive',
            'n_slices', 'n_fallback_patients', 'auc', 'sha256'])
        writer.writerows(results)


if __name__ == '__main__':
    main()
