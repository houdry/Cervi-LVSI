"""Read the delivered students using the original external evaluation engine."""
import importlib.util
from pathlib import Path
import sys

package, work = (Path(x).resolve() for x in sys.argv[1:3])
mode = sys.argv[3]
if mode == 'external-original':
    variant = 'original'
    choices = (('ep10', 'student_orig_fg_ckpt_ep10.pth', 10),
               ('best', 'student_orig_fg_best_ep54.pth', 54),
               ('last', 'student_orig_fg_last_ep100.pth', 100))
    script = 'evaluate_external_after_seal.py'
else:
    variant = 'background_lr5e5'
    choices = (('best', 'student_bg_lr5e5_best_ep22.pth', 22),
               ('last', 'student_bg_lr5e5_last_ep30.pth', 30))
    script = 'evaluate_external_reference.py'

root = work / ('readout_' + variant)
data = (work / 'lvsi_original_source_slice_v1' / 'data').resolve(strict=True)
cls = root / 'fold01/sequence_all/classification'
teacher = cls.parent / 'segmentation/logs/best_epoch_weights.pth'
ckpts = cls / 'checkpoints'
ckpts.mkdir(parents=True)
teacher.parent.mkdir(parents=True)
teacher.symlink_to(package / 'models/teacher_hua_seg_mitb2_best.pth')
(root / 'data').symlink_to(data, target_is_directory=True)
(cls / 'source_overlay').symlink_to(package / 'code/source_overlay', target_is_directory=True)
spec = importlib.util.spec_from_file_location('lvsi_external', package / 'code/scripts' / variant / script)
external = importlib.util.module_from_spec(spec)
spec.loader.exec_module(external)
external.CHECKPOINTS = choices
sums = []
for _, name, _ in choices:
    (ckpts / name).symlink_to(package / 'models' / name)
    sums.append(external.sha(ckpts / name) + '  ' + name + '\n')
(ckpts / 'SHA256SUMS.txt').write_text(''.join(sums), encoding='utf-8')
sys.argv = [str(spec.origin), str(root)]
external.main()
