"""Score preprocessed 2D JPEG slices from one patient with a Fold01 student."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image
import torch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'code' / 'source_overlay'))
from nets.segformer_segcls import (  # noqa: E402
    SegFormerSegGuidedClassifier,
    assemble_student_state,
    infer_num_classes,
    infer_uncertainty_constraint,
)

DEFAULT_STUDENT = ROOT / 'models' / 'student_bg_lr5e5_best_ep22.pth'
TEACHER_NAME = 'teacher_hua_seg_mitb2_best.pth'


def read_slice(path):
    with Image.open(path) as image:
        if image.format != 'JPEG' or image.mode != 'L' or image.size != (512, 512):
            raise ValueError(f'Expected a preprocessed 512 × 512 grayscale JPEG: {path}')
        resized = image.convert('RGB').resize((384, 384), Image.Resampling.BILINEAR)
        pixels = np.array(resized, dtype=np.uint8, copy=True)
    tensor = torch.from_numpy(pixels).permute(2, 0, 1).float().div_(255)
    mean = tensor.new_tensor((0.485, 0.456, 0.406)).view(3, 1, 1)
    std = tensor.new_tensor((0.229, 0.224, 0.225)).view(3, 1, 1)
    return (tensor - mean) / std


def load_student(path, device, teacher_path=None):
    checkpoint = torch.load(path, map_location='cpu', weights_only=True)
    if teacher_path is None:
        teacher_path = path.with_name(TEACHER_NAME)
    state = assemble_student_state(checkpoint, teacher_path)
    teacher = {key.removeprefix('teacher.'): value for key,value in state.items() if key.startswith('teacher.')}
    model = SegFormerSegGuidedClassifier(
        phi='b2',
        teacher_phi='b2',
        pretrained_backbone=False,
        teacher_num_classes=infer_num_classes(teacher, default_num_classes=2),
        teacher_uncertainty_constraint=infer_uncertainty_constraint(teacher),
    )
    model.load_state_dict(state, strict=True)
    return model.to(device).eval(), checkpoint['epoch']


@torch.inference_mode()
def score_slices(model, paths, device, batch_size):
    scores = []
    for offset in range(0, len(paths), batch_size):
        group = paths[offset:offset+batch_size]
        inputs = torch.stack([read_slice(path) for path in group]).to(device)
        logits, _ = model(inputs)
        scores.append(torch.softmax(logits, dim=1)[:, 1].cpu())
    return torch.cat(scores)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('slices', nargs='+', type=Path, help='Preprocessed JPEGs from one patient')
    parser.add_argument('--checkpoint', type=Path, default=DEFAULT_STUDENT)
    parser.add_argument('--teacher', type=Path, help='Override the shared teacher beside the student file')
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cpu')
    parser.add_argument('--batch-size', type=int, default=1)
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error('--batch-size must be at least 1')
    if args.device == 'cuda' and not torch.cuda.is_available():
        parser.error('CUDA is unavailable')
    if not args.checkpoint.is_file():
        parser.error(f'Checkpoint not found: {args.checkpoint}')
    if any(not path.is_file() for path in args.slices):
        parser.error('Every slice must be an existing JPEG file')
    if len({path.resolve() for path in args.slices}) != len(args.slices):
        parser.error('Provide each slice once')

    try:
        model, epoch = load_student(args.checkpoint, args.device, args.teacher)
        scores = score_slices(model, args.slices, args.device, args.batch_size)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    if not torch.isfinite(scores).all():
        parser.error('The model returned a non-finite score')
    k = min(32, scores.numel())
    patient_score = scores.topk(k).values.double().mean().item()
    print(json.dumps({
        'checkpoint': args.checkpoint.name,
        'epoch': epoch,
        'aggregation': 'top32_all',
        'number_of_slices': scores.numel(),
        'top_k': k,
        'patient_score': patient_score,
        'slice_scores': scores.tolist(),
    }, indent=2))


if __name__ == '__main__':
    main()
