set -euo pipefail
r="$1"
devices="$2"
[[ "$devices" == 0 || "$devices" == 1 ]]
run="$r/fold01/sequence_all"
s="$run/segmentation"
cd "$run/classification"
exec 9>post_evaluation.lock
flock -n 9
printf '%s Waiting for student SHA-256 seal\n' "$(date -Is)"
flock train.lock true
[[ -s checkpoints/SHA256SUMS.txt && ! -e external_readout ]]
gpu_jobs=$(nvidia-smi -i "$devices" --query-compute-apps=pid --format=csv,noheader)
[[ -z "$gpu_jobs" ]]
export CUDA_VISIBLE_DEVICES="$devices" PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
"$r/env/original_py37/bin/python" -u evaluate_external_after_seal.py "$r" > external_readout.log 2>&1
"$r/env/original_py37/bin/python" -u "$r/source/HUA-Seg/eval_metrics.py" --model-path "$s/logs/best_epoch_weights.pth" --dataset-path "$s/VOCdevkit/VOC2007" --num-classes 2 --phi b2 --input-shape 512 512 --name-classes background,tumor > "$s/validation_micro_dice.log" 2>&1
printf '%s Fold01 post-evaluation complete\n' "$(date -Is)"
