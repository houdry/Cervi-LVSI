#!/usr/bin/env bash
set -euo pipefail
umask 077
pkg=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)
mode=${1:?Usage: run_delivery.sh prepare|teacher|original|background|external-original|external-background}
export LVSI_RUNS=${LVSI_RUNS:?Set LVSI_RUNS to a writable work directory}
export PYTHONDONTWRITEBYTECODE=1
mkdir -p "$LVSI_RUNS"
LVSI_RUNS=$(cd "$LVSI_RUNS" && pwd)
ori="$LVSI_RUNS/lvsi_original_source_slice_v1"
bg="$LVSI_RUNS/lvsi_background_slice_v1"
lr="$LVSI_RUNS/lvsi_background_slice_lr5e5_v1"
fold=fold01/sequence_all
py=$(command -v python)
link() {
    if [[ -L "$2" ]]; then [[ $(readlink "$2") == "$1" ]]; else ln -s -- "$1" "$2"; fi
}
train_command() {
    local command_file=$1 target=$2
    mkdir -p "$target"
    "$py" - "$command_file" "$target/train_command.txt" <<'PY'
import os, shlex, sys
from pathlib import Path
src, dst = map(Path, sys.argv[1:])
args = [arg.replace('$LVSI_RUNS', os.environ['LVSI_RUNS']) for arg in shlex.split(src.read_text())]
args[0] = sys.executable
dst.write_text(shlex.join(args) + '\n')
PY
}
case "$mode" in
prepare)
    data=$(realpath "${2:?Pass the extracted LVSI_Native_2DMinMax512_Full_20261213 directory}")
    test -f "$data/summary.json"
    mkdir -p "$ori"/{incoming,data,env} "$lr/$fold/classification/checkpoints"
    link "$pkg/code" "$ori/source"
    link "$pkg/code/scripts" "$ori/scripts"
    link "$data" "$ori/data/$(basename "$data")"
    link "$pkg/models/pretrained_segformer_b2_voc.pth" "$ori/incoming/segformer_b2_weights_voc.pth"
    link "$(dirname "$(dirname "$py")")" "$ori/env/original_py37"
    "$py" "$pkg/code/scripts/fold01_sequence_all_prepare_20261213.py" "$ori"
    link "$pkg/code/source_overlay" "$ori/$fold/classification/source_overlay"
    link "$pkg/code/scripts/original/evaluate_external_after_seal.py" "$ori/$fold/classification/evaluate_external_after_seal.py"
    link "$pkg/code/scripts/teacher/teacher_amp_runtime_entry.py" "$ori/$fold/segmentation/teacher_amp_runtime_entry.py"
    link "$pkg/models/teacher_hua_seg_mitb2_best.pth" "$ori/$fold/segmentation/logs/best_epoch_weights.pth"
    train_command "$pkg/configs/cls_orig_fg_train_command.txt" "$ori/$fold/classification"
    train_command "$pkg/configs/cls_bg_lr5e5_train_command.txt" "$lr/$fold/classification"
    "$py" "$pkg/code/scripts/prepare_background.py" "$LVSI_RUNS"
    link "$pkg/code/source_overlay/train_segformer_segcls_lvsi_probe.py" "$lr/$fold/classification/train_segformer_segcls_lvsi_probe.py"
    ;;
teacher)
    seg="$ori/$fold/segmentation"
    if [[ -L "$seg/logs/best_epoch_weights.pth" ]] && [[ $(readlink "$seg/logs/best_epoch_weights.pth") == "$pkg/models/teacher_hua_seg_mitb2_best.pth" ]]; then
        unlink "$seg/logs/best_epoch_weights.pth"
    fi
    bash "$pkg/configs/seg_teacher_launch_command.sh" "$ori" "${2:-0,1}"
    ;;
original|background)
    target="$ori/$fold/classification"
    if [[ $mode == background ]]; then target="$lr/$fold/classification"; fi
    cd "$target"
    export PYTHONPATH="$pkg/code/source_overlay"
    bash ./train_command.txt
    ;;
external-original|external-background)
    "$py" "$pkg/code/scripts/evaluate_packaged.py" "$pkg" "$LVSI_RUNS" "$mode"
    ;;
*) echo 'Unknown mode' >&2; exit 2 ;;
esac
