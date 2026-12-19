import difflib
import shutil
import sys
from pathlib import Path

root = Path(sys.argv[1]).resolve()
orig = root / 'source' / 'Cervi-LVSI'
run = root / 'fold01/sequence_all/classification'
copy = run / 'source_overlay'
assert not copy.exists()
shutil.copytree(str(orig), str(copy), ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))


def replace_once(text, old, new):
    assert text.count(old) == 1, old
    return text.replace(old, new, 1)


patches = []
name = 'train_segformer_segcls_lvsi.py'
original = (orig / name).read_text()
code = replace_once(original, '    args = parser.parse_args()\n', '''    parser.add_argument("--train-split", type=str, required=True)
    parser.add_argument("--val-split", type=str, required=True)
    args = parser.parse_args()
    if not args.segformer_ckpt or not args.teacher_ckpt or args.classifier_init_ckpt:
        parser.error("this run requires VOC student initialization and a fold-matched teacher")
''')
code = replace_once(code, '    train_samples, val_samples = stratified_split(samples, args.val_ratio, args.seed)\n', '''    samples_by_id = {sample.image_id: sample for sample in samples}
    with open(args.train_split) as handle:
        train_ids = handle.read().splitlines()
    with open(args.val_split) as handle:
        val_ids = handle.read().splitlines()
    train_set, val_set = set(train_ids), set(val_ids)
    if (len(samples_by_id) != len(samples) or len(train_set) != len(train_ids)
            or len(val_set) != len(val_ids) or train_set & val_set
            or train_set | val_set != set(samples_by_id)):
        raise ValueError("frozen slice split differs from source loader output")
    train_samples = [samples_by_id[image_id] for image_id in train_ids]
    val_samples = [samples_by_id[image_id] for image_id in val_ids]
''')
code = replace_once(code, '        ckpt_info = load_partial_state_dict(model, args.segformer_ckpt, map_location="cpu")\n', '''        ckpt_info = load_partial_state_dict(model, args.segformer_ckpt, map_location="cpu")
        backbone_names = {name for name, _ in model.named_parameters() if name.startswith("backbone.")}
        loaded_names = set(ckpt_info["loaded_keys"])
        if not backbone_names <= loaded_names or ckpt_info["skipped_shape"]:
            raise ValueError("student VOC checkpoint does not cover the full backbone")
        print(f"STUDENT_INIT_AUDIT backbone={len(backbone_names & loaded_names)}/{len(backbone_names)} "
              f"student_parameters={sum(key in loaded_names for key, _ in model.named_parameters() if not key.startswith('teacher.'))}/"
              f"{sum(1 for key, _ in model.named_parameters() if not key.startswith('teacher.'))} "
              f"skipped_no_target={ckpt_info['skipped_no_target']} skipped_shape_keys={ckpt_info['skipped_shape_keys']}")
''')
code = replace_once(code, '        teacher_info = load_fixed_segmentation_teacher_checkpoint(model, args.teacher_ckpt, map_location="cpu")\n', '''        teacher_info = load_fixed_segmentation_teacher_checkpoint(model, args.teacher_ckpt, map_location="cpu")
        if (teacher_info["missing_after_load"] or teacher_info["unexpected_after_load"]
                or teacher_info["skipped_shape"] or teacher_info["skipped_no_target"]
                or any(param.requires_grad for param in model.teacher.parameters()) or model.teacher.training):
            raise ValueError(f"incomplete or unfrozen fold teacher: {teacher_info}")
        print(f"TEACHER_INIT_AUDIT matched={teacher_info['loaded']}/{len(model.teacher.state_dict())} frozen=1 eval=1")
''')
code = replace_once(code, '            "val_slice_metrics": val_slice_metrics,\n', '            "train_slice_metrics": train_metrics,\n            "val_slice_metrics": val_slice_metrics,\n')
code = replace_once(code, '            torch.save(checkpoint, best_val_path)\n', '')
code = replace_once(code, 'checkpoint to {best_val_path}', 'checkpoint to {best_path}')
code = replace_once(code, '        torch.save(checkpoint, last_path)\n', '''        if epoch in {10, 20, 30, 50, 80}:
            torch.save(checkpoint, os.path.join(args.save_dir, f"ckpt_ep{epoch}.pth"))
        torch.save(checkpoint, last_path)
''')
compile(code, name, 'exec')
(copy / name).write_text(code)
patches.extend(difflib.unified_diff(original.splitlines(True), code.splitlines(True), 'original/' + name, 'overlay/' + name))

name = 'nets/segformer_segcls.py'
original = (orig / name).read_text()
prefix, sep, remaining = original.partition('def load_partial_state_dict(')
func, sep_next, rest = remaining.partition('\n\nclass MultiScaleFeatureBranch')
assert sep and sep_next
func = replace_once(func, '    skipped_shape = 0\n', '    skipped_shape = 0\n    skipped_no_target = []\n    skipped_shape_keys = []\n')
func = replace_once(func, '        if clean_key not in model_state:\n            continue\n', '        if clean_key not in model_state:\n            skipped_no_target.append(clean_key)\n            continue\n')
func = replace_once(func, '            skipped_shape += 1\n', '            skipped_shape += 1\n            skipped_shape_keys.append(clean_key)\n')
func = replace_once(func, '        "loaded": len(loadable),\n', '        "loaded": len(loadable),\n        "loaded_keys": sorted(loadable),\n        "skipped_no_target": sorted(skipped_no_target),\n        "skipped_shape_keys": sorted(skipped_shape_keys),\n')
code = prefix + sep + func + sep_next + rest
compile(code, name, 'exec')
(copy / name).write_text(code)
patches.extend(difflib.unified_diff(original.splitlines(True), code.splitlines(True), 'original/' + name, 'overlay/' + name))
(run / 'source_overlay.diff').write_text(''.join(patches))
print('STUDENT_OVERLAY_READY', len(patches), 'diff lines')
