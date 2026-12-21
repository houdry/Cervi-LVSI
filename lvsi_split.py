"""Shared LVSI slice inventory and reproducible split manifest (no PyTorch dependency)."""
import csv
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
from PIL import Image
import xlrd

@dataclass
class SliceSample:
    image_path: str
    mask_path: str
    label: int
    image_id: str
    patient_id: str


def load_lvsi_slice_samples(
    image_dir: str,
    mask_dir: str,
    xls_path: str,
    sheet_name: str,
    id_col: int,
    lvsi_col: int,
    filename_regex: str,
    sequence: str,
    foreground_only: bool = False,
) -> Tuple[List[SliceSample], List[str]]:
    if not os.path.isdir(image_dir):
        raise FileNotFoundError(f"Image directory not found: {image_dir}")
    if not os.path.isdir(mask_dir):
        raise FileNotFoundError(f"Mask directory not found: {mask_dir}")
    if not os.path.exists(xls_path):
        raise FileNotFoundError(f"XLS file not found: {xls_path}")

    book = xlrd.open_workbook(xls_path)
    if sheet_name not in book.sheet_names():
        raise ValueError(f"Sheet '{sheet_name}' not found in {xls_path}. Available: {book.sheet_names()}")

    sh = book.sheet_by_name(sheet_name)
    pid_to_label: Dict[int, int] = {}
    duplicate_same = 0
    duplicate_conflict = 0
    for row_idx in range(1, sh.nrows):
        row = sh.row_values(row_idx)
        if len(row) <= max(id_col, lvsi_col):
            continue
        try:
            pid = int(float(row[id_col]))
            label = int(float(row[lvsi_col]))
        except Exception:
            continue
        if label not in (0, 1):
            continue
        if pid in pid_to_label:
            if pid_to_label[pid] == label:
                duplicate_same += 1
            else:
                duplicate_conflict += 1
            continue
        pid_to_label[pid] = label

    valid_seq = {"all", "sag_c", "sagt2", "axdwi"}
    seq = sequence.strip().lower()
    if seq not in valid_seq:
        raise ValueError(f"Unsupported sequence '{sequence}'. Choose from {sorted(valid_seq)}")

    pattern = re.compile(filename_regex)
    samples: List[SliceSample] = []
    missing_label = 0
    missing_mask = 0
    unmatched_name = 0
    skipped_by_sequence = 0
    skipped_empty_mask = 0
    for fn in sorted(os.listdir(image_dir)):
        image_path = os.path.join(image_dir, fn)
        if not os.path.isfile(image_path) or not fn.lower().endswith((".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff")):
            continue
        fn_lower = fn.lower()
        if seq != "all" and f"_{seq}_" not in fn_lower:
            skipped_by_sequence += 1
            continue
        match = pattern.match(fn)
        if not match:
            unmatched_name += 1
            continue
        try:
            pid = int(match.group(1))
        except Exception:
            unmatched_name += 1
            continue
        if pid not in pid_to_label:
            missing_label += 1
            continue
        image_id = os.path.splitext(fn)[0]
        mask_path = os.path.join(mask_dir, image_id + ".png")
        if not os.path.exists(mask_path):
            missing_mask += 1
            continue
        if foreground_only:
            with Image.open(mask_path) as mask:
                mask_array = np.asarray(mask)
            if not np.any(mask_array > 0):
                skipped_empty_mask += 1
                continue
        samples.append(
            SliceSample(
                image_path=image_path,
                mask_path=mask_path,
                label=pid_to_label[pid],
                image_id=image_id,
                patient_id=str(pid),
            )
        )

    if not samples:
        raise ValueError("No matched LVSI slice samples were found.")
    if foreground_only and len({s.image_id for s in samples}) != len(samples):
        raise ValueError("Duplicate slice IDs in the dataset.")

    print(f"Unique patient labels in sheet: {len(pid_to_label)}")
    print(f"Duplicate rows with same label: {duplicate_same}, conflicting label: {duplicate_conflict}")
    print(f"Images skipped (sequence filter): {skipped_by_sequence}")
    print(f"Images skipped (filename mismatch): {unmatched_name}")
    print(f"Images skipped (missing label): {missing_label}")
    print(f"Images skipped (missing mask): {missing_mask}")
    if foreground_only:
        print(f"Images skipped (empty foreground mask): {skipped_empty_mask}")

    return samples, ["no_lvsi", "lvsi"]


def stratified_split(samples: Sequence[SliceSample], val_ratio: float, seed: int) -> Tuple[List[SliceSample], List[SliceSample]]:
    if not 0 < val_ratio < 1:
        raise ValueError("val_ratio must be between 0 and 1.")
    rng = np.random.RandomState(seed)
    by_class: Dict[int, List[int]] = {}
    for idx, sample in enumerate(samples):
        by_class.setdefault(sample.label, []).append(idx)

    train_idx: List[int] = []
    val_idx: List[int] = []
    for _, idxs in by_class.items():
        idxs = list(idxs)
        rng.shuffle(idxs)
        n_val = int(round(len(idxs) * val_ratio))
        if len(idxs) >= 2:
            n_val = min(max(n_val, 1), len(idxs) - 1)
        else:
            n_val = 0
        val_idx.extend(idxs[:n_val])
        train_idx.extend(idxs[n_val:])

    rng.shuffle(train_idx)
    rng.shuffle(val_idx)
    return [samples[i] for i in train_idx], [samples[i] for i in val_idx]


def write_split_manifest(path, train_samples: Sequence[SliceSample], val_samples: Sequence[SliceSample]) -> None:
    """Store private local slice assignments; do not publish patient-level manifests."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["image_id", "patient_id", "lvsi", "split"])
        writer.writeheader()
        for split, samples in (("train", train_samples), ("val", val_samples)):
            for sample in samples:
                writer.writerow({"image_id": sample.image_id, "patient_id": sample.patient_id,
                                 "lvsi": sample.label, "split": split})


def read_split_manifest(path, samples: Sequence[SliceSample]) -> Tuple[List[SliceSample], List[SliceSample]]:
    """Require exactly the same slice inventory and labels as the segmentation split."""
    by_id = {s.image_id: s for s in samples}
    if len(by_id) != len(samples):
        raise ValueError("Duplicate image_id in the current slice inventory.")
    assigned = set()
    groups = {"train": [], "val": []}
    with Path(path).open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        if not {"image_id", "patient_id", "lvsi", "split"}.issubset(reader.fieldnames or []):
            raise ValueError("Split manifest must contain image_id, patient_id, lvsi, split columns.")
        for row in reader:
            image_id = row["image_id"]
            if image_id in assigned:
                raise ValueError(f"Duplicate image_id in the split manifest: {image_id}")
            if image_id not in by_id:
                raise ValueError(f"Manifest slice not in current dataset: {image_id}")
            sample = by_id[image_id]
            if row["patient_id"] != sample.patient_id or int(row["lvsi"]) != sample.label:
                raise ValueError(f"Manifest patient/label mismatch: {image_id}")
            if row["split"] not in groups:
                raise ValueError(f"Invalid manifest split: {row['split']}")
            groups[row["split"]].append(sample)
            assigned.add(image_id)
    if assigned != set(by_id):
        raise ValueError(f"Manifest omits {len(set(by_id) - assigned)} current slices. "
                         "Use the same dataset/sequence as Stage 1.")
    if not groups["train"] or not groups["val"]:
        raise ValueError("Both train and validation splits must be non-empty.")
    return groups["train"], groups["val"]
