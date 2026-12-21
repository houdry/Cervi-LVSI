"""Create VOC lists and the shared LVSI-stratified slice split (8:2, seed 42)."""
import argparse
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lvsi_split import load_lvsi_slice_samples, stratified_split, write_split_manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--vocdevkit-path", default="VOCdevkit")
    parser.add_argument("--xls-path", required=True, help="Patient LVSI labels (.xls)")
    parser.add_argument("--sheet-name", default="Sheet1")
    parser.add_argument("--id-col", type=int, default=0)
    parser.add_argument("--lvsi-col", type=int, default=8)
    parser.add_argument("--filename-regex", default=r"^(\d+)_")
    parser.add_argument("--sequence", default="all", choices=["all", "sag_c", "sagt2", "axdwi"])
    parser.add_argument("--val-ratio", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    voc = Path(args.vocdevkit_path) / "VOC2007"
    samples, _ = load_lvsi_slice_samples(
        image_dir=str(voc / "JPEGImages"),
        mask_dir=str(voc / "SegmentationClass"),
        xls_path=args.xls_path,
        sheet_name=args.sheet_name,
        id_col=args.id_col,
        lvsi_col=args.lvsi_col,
        filename_regex=args.filename_regex,
        sequence=args.sequence,
        foreground_only=True,
    )
    if len({s.image_id for s in samples}) != len(samples):
        raise ValueError("Duplicate slice IDs in the dataset.")
    for sample in samples:
        if Path(sample.image_path).suffix != ".jpg":
            raise ValueError(f"VOC training expects .jpg images: {sample.image_path}")
        with Image.open(sample.mask_path) as mask:
            pixels = np.asarray(mask)
            if pixels.ndim != 2 or not set(np.unique(pixels)).issubset({0, 1}):
                raise ValueError(f"VOC masks must use pixel values 0 (background) and 1 (tumor): {sample.mask_path}")

    train, val = stratified_split(samples, args.val_ratio, args.seed)
    if not train or not val:
        raise ValueError("Both train and validation splits must be non-empty.")
    out = voc / "ImageSets" / "Segmentation"
    out.mkdir(parents=True, exist_ok=True)
    for name, subset in (("train", train), ("val", val), ("trainval", train + val), ("test", [])):
        (out / f"{name}.txt").write_text("".join(f"{s.image_id}\n" for s in subset), encoding="utf-8")
    manifest = out / "split_manifest.csv"
    write_split_manifest(manifest, train, val)
    print(f"LVSI-stratified slice split: seed={args.seed}, val_ratio={args.val_ratio}")
    for name, subset in (("train", train), ("val", val)):
        print(f"{name}: {len(subset)} slices; LVSI-={sum(s.label == 0 for s in subset)}, "
              f"LVSI+={sum(s.label == 1 for s in subset)}")
    print(f"Shared Stage 1/Stage 2 manifest: {manifest}")


if __name__ == "__main__":
    main()
