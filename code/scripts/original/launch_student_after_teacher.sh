set -euo pipefail
r="$1"
devices="$2"
[[ "$devices" == 0 || "$devices" == 1 ]]
run="$r/fold01/sequence_all"
s="$run/segmentation"
cd "$run/classification"
[[ -s preflight.log && ! -e train.log ]]
grep -q '^JPG_ONLY_INPUT_CONTRACT_OK ' preflight.log
grep -q '^LABEL_ALIGNMENT_OK 14290$' preflight.log
exec 9>train.lock
flock -n 9
printf '%s Waiting for fold01 teacher\n' "$(date -Is)"
flock "$s/train.lock" true
grep -q '^Epoch:100/100' "$s/train.log"
[[ -s "$s/logs/last_epoch_weights.pth" && -s "$s/logs/best_epoch_weights.pth" ]]
if grep -q 'Traceback (most recent call last)' "$s/train.log"; then exit 2; fi
sha256sum "$s/logs/best_epoch_weights.pth" "$s/logs/last_epoch_weights.pth" > teacher_weights.sha256
gpu_jobs=$(nvidia-smi -i "$devices" --query-compute-apps=pid --format=csv,noheader)
[[ -z "$gpu_jobs" ]]
export CUDA_VISIBLE_DEVICES="$devices" PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
voc="$s/VOCdevkit/VOC2007"
args=(--image-dir "$voc/JPEGImages" --mask-dir "$voc/SegmentationClass" --xls-path "$PWD/labels_PRIVATE.xls"
      --train-split "$run/folds/fold01/train.txt" --val-split "$run/folds/fold01/val.txt"
      --sequence all --input-mode image --phi b2 --teacher-phi b2 --input-size 384
      --segformer-ckpt "$r/incoming/segformer_b2_weights_voc.pth" --teacher-ckpt "$s/logs/best_epoch_weights.pth"
      --device cuda --seed 42 --epochs 100 --batch-size 16 --num-workers 4 --lr 2e-4 --weight-decay 1e-4
      --dropout 0.3 --freeze-backbone-epochs 3 --aux-cls-loss-weight 0.3 --grad-clip-norm 1.0 --label-smoothing 0.05 --amp
      --save-dir "$PWD/checkpoints" --save-name segcls_b2_all_image)
printf '%q ' "$r/env/original_py37/bin/python" source_overlay/train_segformer_segcls_lvsi.py "${args[@]}" > train_command.txt
printf '\n' >> train_command.txt
"$r/env/original_py37/bin/python" -B -u source_overlay/train_segformer_segcls_lvsi.py "${args[@]}" > train.log 2>&1
grep -q 'Epoch \[100/100\]' train.log
cd checkpoints
expected=(segcls_b2_all_image_best.pth segcls_b2_all_image_last.pth ckpt_ep10.pth ckpt_ep20.pth ckpt_ep30.pth ckpt_ep50.pth ckpt_ep80.pth)
[[ $(find . -maxdepth 1 -name '*.pth' -type f | wc -l) -eq 7 ]]
for p in "${expected[@]}"; do [[ -s "$p" ]]; done
sha256sum "${expected[@]}" > SHA256SUMS.tmp
mv SHA256SUMS.tmp SHA256SUMS.txt
printf '%s Fold01 student weights sealed\n' "$(date -Is)"
