import csv
import hashlib
import json
import re
import shlex
import shutil
import sys
import tempfile
from collections import Counter
from pathlib import Path

from PIL import Image
from sklearn.model_selection import StratifiedKFold

parent = Path(sys.argv[1]).resolve()
base = parent / 'lvsi_original_source_slice_v1'
root = parent / 'lvsi_background_slice_v1'
relative_run = Path('fold01/sequence_all')
old = base / relative_run
src_cls = old / 'classification'
old_voc = old / 'segmentation/VOCdevkit/VOC2007'
archive = base / 'data/LVSI_Native_2DMinMax512_Full_20261213'
assert not root.exists(), str(root)
stage = Path(tempfile.mkdtemp(prefix='.lvsi_background_preflight_', dir=parent))
print('Staging path:', stage, flush=True)
run = stage / relative_run
cls = run / 'classification'
cls.mkdir(parents=True)
imgs, masks = cls / 'JPEGImages', cls / 'SegmentationClass'
for folder in (imgs, masks, cls / 'checkpoints'):
    folder.mkdir()
for name in ('labels_PRIVATE.xls', 'source_overlay', 'evaluate_external_after_seal.py'):
    (cls / name).symlink_to(src_cls / name)
(stage / 'data').symlink_to(base / 'data', target_is_directory=True)
teacher = old / 'segmentation/logs/best_epoch_weights.pth'
teacher_link = run / 'segmentation/logs/best_epoch_weights.pth'
teacher_link.parent.mkdir(parents=True)
teacher_link.symlink_to(teacher)
voc_weight = base / 'incoming/segformer_b2_weights_voc.pth'
assert teacher.stat().st_size > 0 and voc_weight.stat().st_size > 0

def read_records(path):
    with path.open(newline='') as stream:
        return list(csv.DictReader(stream))

def slice_key(row):
    return row['cohort'], row['case'], row['modality'], int(row['slice_idx'])

def label(row):
    out = int(row['lvsi'])
    assert out in (0, 1)
    return out

original = read_records(old / 'fold_assignment_PRIVATE.csv')
assert len(original) == 14290
foreground = {slice_key(row): row for row in original}
assert len(foreground) == len(original)
case_to_prefix = {}
prefix_to_case = {}
for row in original:
    case = row['cohort'], row['case']
    prefix = row['image_id'].split('_', 1)[0]
    assert prefix.isdecimal()
    assert case_to_prefix.setdefault(case, prefix) == prefix
    assert prefix_to_case.setdefault(int(prefix), case) == case

rows = [row for row in read_records(archive / 'slice_usage_PRIVATE.csv')
        if row['cohort'] in ('TC', 'IVC') and row['classification'] == '1' and row['has_mask_file'] == '1']
assert len(rows) == 60155 and len({slice_key(r) for r in rows}) == len(rows)
assert {slice_key(r) for r in rows if int(r['fg_pixels']) > 0} == foreground.keys()
scopes = {'CE': 'sag_c', 'DWI': 'axdwi', 'T2': 'sagt2'}
background = []
records = {}
examples = {}
for row in rows:
    cohort, case, modality, index = slice_key(row)
    scope = scopes[modality]
    jpg_stem = row['jpg_stem']
    assert re.fullmatch(r'[A-Za-z0-9_]+', jpg_stem)
    pixels = int(row['fg_pixels'])
    assert pixels >= 0
    if pixels:
        previous = foreground[slice_key(row)]
        image_id = previous['image_id']
        assert label(previous) == label(row) and image_id.endswith(jpg_stem)
        targets = [old_voc / 'JPEGImages' / f'{image_id}.jpg', old_voc / 'SegmentationClass' / f'{image_id}.png']
        fold = int(previous['val_fold'])
    else:
        image_id = f'{case_to_prefix[cohort, case]}_{scope}_{jpg_stem}'
        targets = [archive / scope / 'JPEGImages' / f'{jpg_stem}.jpg', archive / scope / 'SegmentationClass' / f'{jpg_stem}.png']
        fold = 0
        background.append(image_id)
        examples.setdefault((cohort, modality, label(row)), targets)
    assert image_id not in records and all(x.is_file() for x in targets)
    (imgs / f'{image_id}.jpg').symlink_to(targets[0])
    (masks / f'{image_id}.png').symlink_to(targets[1])
    records[image_id] = dict(image_id=image_id, case=case, cohort=cohort, modality=modality,
                             slice_idx=index, lvsi=label(row), fg_pixels=pixels, val_fold=fold)

for jpg, png in examples.values():
    with Image.open(jpg) as image, Image.open(png) as mask:
        assert image.size == mask.size == (512, 512) and image.mode == 'L'
        assert image.getextrema()[1] > 0 and mask.convert('L').getextrema() == (0, 0)

background.sort()
new_fold = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
for fold, (_, val_indices) in enumerate(new_fold.split(background, [records[i]['lvsi'] for i in background]), 1):
    for index in val_indices:
        records[background[index]]['val_fold'] = fold

summary = {}
for fold in range(1, 6):
    folder = run / 'folds' / f'fold{fold:02d}'
    folder.mkdir(parents=True)
    summary[fold] = {}
    split_ids = {}
    for name in ('train', 'val'):
        file = f'{name}.txt'
        kept = (old / 'folds' / folder.name / file).read_text().splitlines()
        belongs = lambda i: (records[i]['val_fold'] == fold) == (name == 'val')
        assert set(kept) == {i for i in records if records[i]['fg_pixels'] > 0 and belongs(i)}
        assert len(kept) == (2858 if name == 'val' else 11432)
        added = [i for i in background if belongs(i)]
        all_ids = kept + added
        split_ids[name] = set(all_ids)
        assert len(split_ids[name]) == len(all_ids)
        (folder / file).write_text('\n'.join(all_ids) + '\n')
        lab = Counter(records[i]['lvsi'] for i in all_ids)
        summary[fold][name] = dict(total=len(all_ids), foreground=len(kept), background=len(added),
                                   lvsi_negative=lab[0], lvsi_positive=lab[1])
    assert not (split_ids['train'] & split_ids['val']) and (split_ids['train'] | split_ids['val']) == records.keys()

sys.path.insert(0, str(src_cls / 'source_overlay'))
from train_segformer_cls_lvsi import load_lvsi_slice_samples
samples, _ = load_lvsi_slice_samples(image_dir=str(imgs), mask_dir=str(masks),
    xls_path=str(cls / 'labels_PRIVATE.xls'), sheet_name='Sheet1', id_col=0, lvsi_col=8,
    filename_regex=r'^(\d+)_', sequence='all')
assert len(samples) == len(records) and {s.image_id for s in samples} == records.keys()
assert all(s.label == records[s.image_id]['lvsi'] and
           prefix_to_case[int(s.patient_id)] == (records[s.image_id]['cohort'], records[s.image_id]['case']) for s in samples)
print('SOURCE_LOADER_LABEL_ALIGNMENT_OK', len(samples), flush=True)

with (run / 'fold_assignment_PRIVATE.csv').open('w', newline='') as stream:
    writer = csv.DictWriter(stream, fieldnames=list(next(iter(records.values()))))
    writer.writeheader()
    writer.writerows(records.values())

def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest() if hasattr(hashlib, 'file_digest') else digest_310(stream)

def digest_310(stream):
    hash_value = hashlib.sha256()
    for block in iter(lambda: stream.read(1024 * 1024), b''):
        hash_value.update(block)
    return hash_value.hexdigest()

command = shlex.split((src_cls / 'train_command.txt').read_text())
assert command[1].endswith('source_overlay/train_segformer_segcls_lvsi.py')
assert '--amp' in command and '--classifier-init-ckpt' not in command
assert command[command.index('--teacher-ckpt') + 1] == str(teacher)
assert command[command.index('--segformer-ckpt') + 1] == str(voc_weight)
new = root / relative_run / 'classification'
replacements = {'--image-dir': new/'JPEGImages', '--mask-dir': new/'SegmentationClass',
                '--xls-path': new/'labels_PRIVATE.xls', '--train-split': new.parent/'folds/fold01/train.txt',
                '--val-split': new.parent/'folds/fold01/val.txt', '--save-dir': new/'checkpoints'}
for flag, value in replacements.items():
    command[command.index(flag) + 1] = str(value)
command[1] = str(src_cls / 'source_overlay/train_segformer_segcls_lvsi.py')
command[1:1] = ['-B', '-u']
(cls / 'train_command.txt').write_text(shlex.join(command) + '\n')
print('FOLD1', json.dumps(summary[1]), flush=True)
(run / 'preflight.json').write_text(json.dumps(dict(classification_patients=len(case_to_prefix),
    classification_slices=len(rows), foreground_slices=len(original), background_slices=len(background),
    sample_filter='TC+IVC with native manifest classification=1 and paired PNG; includes fg_pixels=0',
    fold_rule='Preserve all foreground memberships; separately stratify sorted background by patient LVSI; seed 42',
    loader_match=len(samples), background_examples_checked=len(examples), folds=summary,
    teacher_sha256=sha(teacher), voc_sha256=sha(voc_weight), assignment_sha256=sha(run/'fold_assignment_PRIVATE.csv'),
    original_folds_sha256=sha(old/'fold_assignment_PRIVATE.csv'), labels_sha256=sha(src_cls/'labels_PRIVATE.xls')), indent=2) + '\n')
shutil.copyfile(__file__, run / 'prepare_background.py')
assert not root.exists()
stage.rename(root)
print('PREFLIGHT_OK', root, flush=True)
