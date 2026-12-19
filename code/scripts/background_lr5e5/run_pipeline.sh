#!/usr/bin/env bash
set -Eeuo pipefail
umask 077
base="${LVSI_RUNS:?Set LVSI_RUNS}"
ori="$base/lvsi_original_source_slice_v1"
old="$base/lvsi_background_slice_v1/fold01/sequence_all"
out="$base/lvsi_background_slice_lr5e5_v1/fold01/sequence_all/classification"
py="$ori/env/original_py37/bin/python"
teacher="$ori/fold01/sequence_all/segmentation/logs/best_epoch_weights.pth"
[[ $PWD == "$out" ]]
trap 'rc=$?; printf "%s\n" "$rc" > "$out/pipeline.exit"' EXIT
export PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$out/source_overlay"
export XDG_CACHE_HOME="$out/cache" CUDA_CACHE_PATH="$out/cache/cuda"
mkdir -p "$CUDA_CACHE_PATH"
printf 'TRAIN_START %s gpu=%s\n' "$(date -Is)" "$CUDA_VISIBLE_DEVICES"
cmd=("$py" -B -u "$out/train_segformer_segcls_lvsi_probe.py"
 --image-dir "$old/classification/JPEGImages" --mask-dir "$old/classification/SegmentationClass"
 --xls-path "$old/classification/labels_PRIVATE.xls"
 --train-split "$old/folds/fold01/train.txt" --val-split "$old/folds/fold01/val.txt"
 --sequence all --input-mode image --phi b2 --teacher-phi b2 --input-size 384
 --segformer-ckpt "$ori/incoming/segformer_b2_weights_voc.pth" --teacher-ckpt "$teacher"
 --device cuda --seed 42 --epochs 30 --batch-size 16 --num-workers 4 --lr 5e-5
 --weight-decay 1e-4 --dropout 0.3 --freeze-backbone-epochs 3 --aux-cls-loss-weight 0.3
 --grad-clip-norm 1.0 --label-smoothing 0.05 --amp
 --save-dir "$out/checkpoints" --save-name segcls_b2_all_image)
printf '%q ' "${cmd[@]}" > "$out/train_command.txt"
printf '\n' >> "$out/train_command.txt"
"${cmd[@]}" > "$out/train.log" 2>&1
printf 'TRAIN_COMPLETE %s\n' "$(date -Is)"
"$py" -B -u "$out/evaluate_after_train.py" > "$out/external_eval.log" 2>&1
printf 'PIPELINE_COMPLETE %s\n' "$(date -Is)"
