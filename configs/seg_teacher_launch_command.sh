set -euo pipefail
r="$1"
devices="$2"
[[ "$devices" == 0 || "$devices" == 1 || "$devices" == 0,1 ]]
cd "$r/fold01/sequence_all/segmentation"
[[ -s ../preflight.json && -s VOCdevkit/VOC2007/ImageSets/Segmentation/train.txt ]]
[[ ! -e train.log ]]
exec 9>train.lock
flock -n 9
IFS=, read -r -a gpu_ids <<< "$devices"
for gpu in "${gpu_ids[@]}"; do
    gpu_jobs=$(nvidia-smi -i "$gpu" --query-compute-apps=pid --format=csv,noheader)
    [[ -z "$gpu_jobs" ]]
done
export CUDA_VISIBLE_DEVICES="$devices" PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
printf 'host=%s gpu=%s parallel=source_DataParallel global_batch=8 fp16=True cudnn_benchmark=False pid=%s start=%s\n' "$(hostname)" "$devices" "$$" "$(date -Is)" > launch_receipt.txt
sha256sum "$r/source/HUA-Seg/train.py" >> launch_receipt.txt
exec "$r/env/original_py37/bin/python" -u "$PWD/teacher_amp_runtime_entry.py" "$r/source/HUA-Seg/train.py" > train.log 2>&1
