import ast
import csv
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image


def sha(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1048576), b''):
            digest.update(block)
    return digest.hexdigest()


root = Path(sys.argv[1]).resolve()
run = root / 'fold01' / 'sequence_all'
assert not run.exists(), 'run already exists'
source = root / 'source'
weights = root / 'incoming' / 'segformer_b2_weights_voc.pth'
assert sha(weights) == '06342710d277e115cabfc1cc8c293f353e3e766218987b01aa7bcc86b38267bf'
assert sha(source / 'HUA-Seg' / 'eval_metrics.py') == '9562aa003cbcd3be2e1edfbfe8f534cde3acfe4727f57d0a4228764ad4dd81ec'
source_files = [path for path in source.rglob('*')
                if path.is_file() and '__pycache__' not in path.parts]

data = root / 'data' / 'LVSI_Native_2DMinMax512_Full_20261213'
manifest = data / 'slice_usage_PRIVATE.csv'
modalities = {'T2': 'sagt2', 'DWI': 'axdwi', 'CE': 'sag_c'}
roster = {}
roster_labels = {}
with (data / 'case_modalities_PRIVATE.csv').open(newline='') as stream:
    for row in csv.DictReader(stream):
        if row['cohort'] in ('TC', 'IVC'):
            case = row['case']
            assert roster.setdefault(case, row['cohort']) == row['cohort']
            assert roster_labels.setdefault(case, row['label']) == row['label']
assert Counter(roster.values()) == {'TC': 391, 'IVC': 168}
rows = []
labels = {}
case_cohort = {}
with manifest.open(newline='') as stream:
    for row in csv.DictReader(stream):
        if row['cohort'] not in ('TC', 'IVC'):
            continue
        case = row['case']
        assert case_cohort.setdefault(case, row['cohort']) == row['cohort']
        if row['has_mask_file'] != '1' or int(row['fg_pixels'] or '0') <= 0:
            continue
        label = int(row['lvsi'])
        assert label in (0, 1) and roster[case] == row['cohort'] and int(roster_labels[case]) == label
        assert labels.setdefault(case, label) == label
        assert row['has_mask_file'] == '1' and row['segmentation'] == '1'
        rows.append(row)
assert Counter(case_cohort.values()) == {'TC': 390, 'IVC': 167}, Counter(case_cohort.values())
assert len(rows) == len({row['jpg_stem'] for row in rows}) == 14290
rows.sort(key=lambda row: row['jpg_stem'])
y = np.array([int(row['lvsi']) for row in rows])
assert Counter(y) == {0: 6707, 1: 7583}
# Match sklearn StratifiedKFold(shuffle=True, random_state=42) allocation.
_, first, inverse = np.unique(y, return_index=True, return_inverse=True)
_, encode = np.unique(first, return_inverse=True)
y_encoded = encode[inverse]
y_order = np.sort(y_encoded)
allocation = np.array([np.bincount(y_order[index::5], minlength=2) for index in range(5)])
rng = np.random.RandomState(42)
folds = np.empty(len(y), dtype=int)
for label in range(2):
    assignments = np.arange(5).repeat(allocation[:, label])
    rng.shuffle(assignments)
    folds[y_encoded == label] = assignments
assert np.bincount(folds).tolist() == [2858] * 5

helper = root / 'scripts/preflight_source_entry.py'
helper_tree = ast.parse(helper.read_text())
writer = next(node for node in helper_tree.body if isinstance(node, ast.FunctionDef) and node.name == 'make_xls')
helper_ns = {'tempfile': tempfile, 'csv': csv, 'subprocess': subprocess, 'Path': Path}
exec(compile(ast.Module(body=[writer], type_ignores=[]), str(helper), 'exec'), helper_ns)
aliases = {case: index for index, case in enumerate(sorted(labels), 1)}
run.parent.mkdir(parents=True, exist_ok=True)
stage = Path(tempfile.mkdtemp(prefix='.sequence_all_prepare_', dir=str(run.parent)))
voc = stage / 'segmentation' / 'VOCdevkit' / 'VOC2007'
image_dir = voc / 'JPEGImages'
mask_dir = voc / 'SegmentationClass'
sets = voc / 'ImageSets' / 'Segmentation'
for directory in (image_dir, mask_dir, sets, stage / 'folds', stage / 'segmentation/model_data', stage / 'classification/checkpoints'):
    directory.mkdir(parents=True)
(stage / 'segmentation/model_data' / weights.name).symlink_to(weights)
(stage / 'segmentation/logs').mkdir()

stems = []
examples = set()
for row in rows:
    case = row['case']
    modality = row['modality']
    src = data / modalities[modality]
    stem = '{:06d}_{}_{}'.format(aliases[case], modalities[modality], row['jpg_stem'])
    jpg = src / 'JPEGImages' / (row['jpg_stem'] + '.jpg')
    png = src / 'SegmentationClass' / (row['jpg_stem'] + '.png')
    assert sha(jpg) == row['jpg_sha256'] and sha(png) == row['png_sha256']
    if modality not in examples:
        with Image.open(jpg) as image, Image.open(png) as mask:
            assert image.mode == 'L' and image.size == mask.size == (512, 512)
            target = np.asarray(mask)
            assert set(np.unique(target)) <= {0, 1} and int(np.count_nonzero(target)) == int(row['fg_pixels'])
        examples.add(modality)
    (image_dir / (stem + '.jpg')).symlink_to(jpg)
    (mask_dir / (stem + '.png')).symlink_to(png)
    stems.append(stem)
with (stage / 'fold_assignment_PRIVATE.csv').open('w', newline='') as stream:
    output = csv.writer(stream)
    output.writerow(['image_id', 'case', 'cohort', 'modality', 'slice_idx', 'lvsi', 'val_fold'])
    for stem, row, fold in zip(stems, rows, folds):
        output.writerow([stem] + [row[key] for key in ('case', 'cohort', 'modality', 'slice_idx', 'lvsi')] + [int(fold) + 1])
fold_audit = []
for fold in range(5):
    fold_dir = stage / 'folds' / ('fold{:02d}'.format(fold + 1))
    fold_dir.mkdir()
    partition = {}
    patient_sets = {}
    for split, where in [('train', folds != fold), ('val', folds == fold)]:
        selection = np.flatnonzero(where)
        selected = [stems[index] for index in selection]
        split_path = fold_dir / (split + '.txt')
        split_path.write_text(''.join(stem + '\n' for stem in selected))
        partition[split] = {'n': len(selected), 'by_label': dict(Counter(int(y[index]) for index in selection)), 'modalities': dict(Counter(rows[index]['modality'] for index in selection)), 'sha256': sha(split_path)}
        patient_sets[split] = {rows[index]['case'] for index in selection}
        if fold == 0:
            shutil.copyfile(str(split_path), str(sets / split_path.name))
    partition['shared_patients'] = len(patient_sets['train'] & patient_sets['val'])
    fold_audit.append(partition)
xls = stage / 'classification' / 'labels_PRIVATE.xls'
helper_ns['make_xls'](xls, {alias: labels[case] for case, alias in aliases.items()})
# Check original loader finds the exact input pairs, IDs and labels.
sys.path.insert(0, str(source / 'Cervi-LVSI'))
from train_segformer_segcls_lvsi import load_lvsi_slice_samples
samples, _ = load_lvsi_slice_samples(str(image_dir), str(mask_dir), str(xls), 'Sheet1', 0, 8, r'^(\d+)_', 'all')
assert len(samples) == len(stems) and {sample.image_id for sample in samples} == set(stems)
print('SOURCE_LOADER_MATCH', len(samples), flush=True)
audit = {'source_verified_entries': len(source_files), 'voc_sha256': sha(weights), 'manifest_sha256': sha(manifest), 'internal_candidate_patients': dict(Counter(roster.values())), 'internal_image_patients': dict(Counter(case_cohort.values())), 'foreground_patients': dict(Counter(case_cohort[case] for case in labels)), 'foreground_slices': len(stems), 'folds': fold_audit, 'seed': 42}
(stage / 'preflight.json').write_text(json.dumps(audit, indent=2) + '\n')
stage.rename(run)
print('FOLDS_FROZEN', json.dumps(fold_audit[0]), flush=True)
