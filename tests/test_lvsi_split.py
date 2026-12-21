"""Synthetic regression tests for the shared Stage 1 / Stage 2 split."""
import csv
import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image

from lvsi_split import load_lvsi_slice_samples, read_split_manifest, stratified_split

ROOT = Path(__file__).resolve().parents[1]


class _Sheet:
    nrows = 5

    def row_values(self, index):
        return ["patient_id", *[""] * 7, "lvsi"] if index == 0 else [index, *[""] * 7, index % 2]


class _Workbook:
    def sheet_names(self):
        return ["Sheet1"]

    def sheet_by_name(self, name):
        return _Sheet()


class SharedSplitTest(unittest.TestCase):
    def test_voc_manifest_matches_classifier_split(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp) / "VOCdevkit"
            voc = base / "VOC2007"
            images, masks = voc / "JPEGImages", voc / "SegmentationClass"
            images.mkdir(parents=True)
            masks.mkdir()
            labels = Path(tmp) / "labels.xls"
            labels.touch()
            for patient in range(1, 5):
                for sl in range(11):
                    sid = f"{patient}_sagt2_{sl:02}"
                    Image.fromarray(np.full((16, 16), 128, dtype=np.uint8)).save(images / f"{sid}.jpg")
                    pixels = np.zeros((16, 16), dtype=np.uint8)
                    if sl != 10:
                        pixels[3:8, 3:8] = 1
                    Image.fromarray(pixels).save(masks / f"{sid}.png")

            spec = importlib.util.spec_from_file_location("voc_annotation", ROOT / "HUA-Seg" / "voc_annotation.py")
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            argv = ["voc_annotation.py", "--vocdevkit-path", str(base), "--xls-path", str(labels)]
            # Mock only the spreadsheet reader; the actual image/mask and manifest IO
            # and CLI entry point run normally.
            with patch("lvsi_split.xlrd.open_workbook", return_value=_Workbook()):
                with patch.object(sys, "argv", argv):
                    module.main()
                samples, _ = load_lvsi_slice_samples(str(images), str(masks), str(labels),
                    "Sheet1", 0, 8, r"^(\d+)_", "all", foreground_only=True)

            split_dir = voc / "ImageSets" / "Segmentation"
            manifest = split_dir / "split_manifest.csv"
            train, val = read_split_manifest(manifest, samples)
            recreated_train, recreated_val = stratified_split(samples, 0.2, 42)
            ids = lambda ss: [s.image_id for s in ss]
            self.assertEqual(len(samples), 40)
            self.assertEqual((len(train), len(val)), (32, 8))
            self.assertEqual(sum(s.label for s in train), 16)
            self.assertEqual(sum(s.label for s in val), 4)
            self.assertEqual(ids(train), ids(recreated_train))
            self.assertEqual(ids(val), ids(recreated_val))
            self.assertEqual(ids(train), (split_dir / "train.txt").read_text().splitlines())
            self.assertEqual(ids(val), (split_dir / "val.txt").read_text().splitlines())
            self.assertFalse(set(ids(train)) & set(ids(val)))

            # Never silently accept a dataset/label mismatch or a duplicate assignment.
            with self.assertRaises(ValueError):
                read_split_manifest(manifest, samples[:-1])
            with manifest.open(newline="") as f:
                rows = list(csv.DictReader(f))
            with manifest.open("a", newline="") as f:
                csv.DictWriter(f, fieldnames=["image_id", "patient_id", "lvsi", "split"]).writerow(rows[0])
            with self.assertRaises(ValueError):
                read_split_manifest(manifest, samples)


if __name__ == "__main__":
    unittest.main()
