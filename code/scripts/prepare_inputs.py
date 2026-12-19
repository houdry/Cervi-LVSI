"""Audit the frozen A2 release and build inputs before calling the original splitters."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import hashlib
from io import BytesIO
import json
from pathlib import Path
import shutil
import tempfile

import numpy as np
from PIL import Image


MODALITIES = ("T2", "DWI", "CE")
MODES = ("source", "paired", "classification", "segmentation")
COUNTS = (
    "missing_mask", "unreadable_mask", "non_binary_mask", "mask_size_mismatch",
    "empty_mask", "foreground_mask", "unreadable_image", "unreadable_valid",
    "non_binary_valid", "image_size_mismatch", "valid_size_mismatch",
    "empty_valid", "all_black", "black_in_valid", "classification_empty_mask",
    "classification_foreground_mask", "source_integrity_error",
)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def read_manifest(directory):
    content = (directory / "manifest_PRIVATE.json").read_bytes()
    admission = json.loads((directory / "ADMISSION.json").read_bytes())
    digest = sha(content)
    if digest != admission["materialized_manifest_sha256"]:
        raise ValueError("Frozen manifest digest differs from the admission receipt")
    rows = json.loads(content)["rows"]
    if len(rows) != admission["rows"] or len(rows) != len({r["slice_key"] for r in rows}):
        raise ValueError("Frozen manifest slice keys or row count are inconsistent")
    return rows, admission, digest


def read_pixels(directory, metadata, kind, errors):
    if metadata is None:
        return None, None
    path = directory / metadata["path"]
    if not path.is_relative_to(directory) or ".." in path.parts:
        raise ValueError("Frozen asset path escapes the release")
    try:
        content = path.read_bytes()
    except OSError:
        errors.add(f"unreadable_{kind}")
        return None, None
    if len(content) != metadata["bytes"] or sha(content) != metadata["sha256"]:
        errors.add("source_integrity_error")
    try:
        with Image.open(BytesIO(content)) as image:
            if kind == "image":
                if image.format != "JPEG":
                    raise ValueError("Expected a JPEG")
                image = image.convert("RGB")
            elif image.format != "PNG":
                raise ValueError("Expected a PNG")
            return path, np.asarray(image)
    except (OSError, ValueError, SyntaxError, Image.DecompressionBombError):
        errors.add(f"unreadable_{kind}")
        return path, None


def mask_binary(array, kind, errors):
    if array is None:
        return None, None
    values = set(np.unique(array).tolist())
    if array.ndim != 2 or not (values <= {0, 255} or values <= {0, 1}):
        errors.add(f"non_binary_{kind}")
        return None, sorted(values)
    return array != 0, sorted(values)


@dataclass
class AuditedSlice:
    row: dict
    stem: str
    image_path: Path | None
    mask_path: Path | None
    valid_count: int | None
    foreground_count: int | None
    foreground_valid_count: int | None
    mask_values: list | None
    errors: set
    members: set


def audit(job):
    row, image_root, mask_root, mask_row = job
    assets = row["assets"]
    mask_meta = mask_row.get("metadata") if mask_row is not None else assets.get("gt")
    errors = set()
    if mask_meta is None:
        errors.add("missing_mask")
    image_path, image = read_pixels(image_root, assets["image"], "image", errors)
    _, valid_raw = read_pixels(image_root, assets["valid"], "valid", errors)
    mask_path, mask_raw = read_pixels(mask_root, mask_meta, "mask", errors)
    valid, _ = mask_binary(valid_raw, "valid", errors)
    mask, mask_values = mask_binary(mask_raw, "mask", errors)

    expected_shape = tuple(row["shape_yx"])
    for name, value in (("image", image), ("valid", valid), ("mask", mask)):
        if value is not None and value.shape[:2] != expected_shape:
            errors.add(f"{name}_size_mismatch")
    valid_count = int(np.count_nonzero(valid)) if valid is not None else None
    foreground_count = int(np.count_nonzero(mask)) if mask is not None else None
    count_source = mask_row if mask_row is not None else row
    foreground_valid_count = None
    if valid is not None:
        if not valid_count:
            errors.add("empty_valid")
        if valid_count != row["valid_pixels"]:
            errors.add("source_integrity_error")
    if mask is not None:
        if foreground_count != count_source["foreground_total"]:
            errors.add("source_integrity_error")
        if valid is not None and valid.shape == mask.shape:
            foreground_valid_count = int(np.count_nonzero(mask & valid))
            if foreground_valid_count != count_source["foreground_in_valid"]:
                errors.add("source_integrity_error")
    if image is not None:
        image_nonzero = np.any(image != 0, axis=2)
        if not image_nonzero.any():
            errors.add("all_black")
        if valid_count and valid.shape == image_nonzero.shape and not (image_nonzero & valid).any():
            errors.add("black_in_valid")

    members = {"source"}
    if mask_meta is not None:
        members.add("paired")
    usable_pair = image is not None and mask is not None and not errors.intersection(
        {"image_size_mismatch", "mask_size_mismatch", "source_integrity_error"}
    )
    if usable_pair and foreground_count > 0:
        members.add("segmentation")
    if usable_pair and not errors.intersection(
        {"empty_valid", "unreadable_valid", "non_binary_valid", "valid_size_mismatch",
         "all_black", "black_in_valid"}
    ):
        members.add("classification")

    return AuditedSlice(
        row, sha(row["slice_key"].encode()), image_path, mask_path, valid_count,
        foreground_count, foreground_valid_count, mask_values, errors, members,
    )


def voc_root(output, cohort, modality):
    return output / "segmentation" / cohort / modality / "VOCdevkit" / "VOC2007"


def save_views(output, cohort, result):
    row = result.row
    patient, modality = row["patient_id"], row["modality"]
    stem = result.stem
    if "classification" in result.members:
        base = output / "classification" / cohort
        images = base / "images" / patient / modality
        masks = base / "masks" / patient / modality
        images.mkdir(parents=True, exist_ok=True)
        masks.mkdir(parents=True, exist_ok=True)
        (images / f"{stem}.jpg").symlink_to(result.image_path)
        (masks / f"{stem}.png").symlink_to(result.mask_path)
    if "segmentation" in result.members:
        base = voc_root(output, cohort, modality)
        (base / "JPEGImages" / f"{stem}.jpg").symlink_to(result.image_path)
        with Image.open(result.mask_path) as source:
            normalized = (np.asarray(source) != 0).astype(np.uint8)
        if np.count_nonzero(normalized) != result.foreground_count:
            raise ValueError("Normalized mask differs from the audited foreground count")
        png = base / "SegmentationClass" / f"{stem}.png"
        Image.fromarray(normalized).save(png)
        with Image.open(png) as saved:
            if saved.mode != "L" or not np.array_equal(np.asarray(saved), normalized):
                raise ValueError("Written VOC mask failed round-trip verification")


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")


def prepare(release, output, gold, gold_receipt, workers):
    inputs = {
        scope: read_manifest(release / scope)
        for scope in ("development", "IVC", "IVC_masks")
    }
    tc, ivc, external = (inputs[key][0] for key in ("development", "IVC", "IVC_masks"))
    external_masks = {r["slice_key"]: r for r in external}
    tc_labels = {}
    for row in tc:
        patient, label = row["patient_id"], row["LVSI"]
        if type(label) is not int or label not in (0, 1) or tc_labels.setdefault(patient, label) != label:
            raise ValueError("Inconsistent frozen TC LVSI labels")
    ivc_patients = {r["patient_id"] for r in ivc}
    if tc_labels.keys() & ivc_patients:
        raise ValueError("TC and IVC patient IDs overlap")
    if any(r["LVSI"] is not None for r in ivc):
        raise ValueError("IVC input manifest unexpectedly exposes LVSI labels")
    if len(tc_labels) != inputs["development"][1]["patients"] or len(ivc_patients) != inputs["IVC"][1]["patients"]:
        raise ValueError("Frozen manifest patient coverage differs from the admission receipt")
    if not external_masks.keys() <= {r["slice_key"] for r in ivc}:
        raise ValueError("IVC mask receipt contains unbound slice keys")
    if not all(r["patient_id"].isdigit() and r["modality"] in MODALITIES for r in tc + ivc):
        raise ValueError("Unexpected patient identifier format or modality")
    if not (gold.is_file() and gold_receipt.is_file()):
        raise ValueError("Frozen IVC gold or its SHA receipt is absent")
    gold_content = gold.read_bytes()
    gold_sha = sha(gold_content)
    if gold_sha != json.loads(gold_receipt.read_bytes())["IVC_gold_sha256"]:
        raise ValueError("IVC label digest differs from the frozen receipt")
    ivc_labels = json.loads(gold_content)
    if ivc_labels.keys() != ivc_patients or not all(type(x) is int and x in (0, 1) for x in ivc_labels.values()):
        raise ValueError("IVC label IDs or binary labels differ from the frozen IVC roster")

    write_json(output / "TC_labels_PRIVATE.json", tc_labels)
    summary = {
        "input_version": "computer3 frozen A2 derived JPG, original bytes",
        "release_manifest_sha256": {key: value[2] for key, value in inputs.items()},
        "ivc_gold_sha256": gold_sha,
        "patient_totals": {"TC": len(tc_labels), "IVC": len(ivc_patients), "overlap": 0},
        "split_status": "TC source splitters pending; IVC held out",
        "valid_image_rule": "Decode JPG and dimension-matched nonempty binary valid region; require a nonblack pixel within the valid region.",
        "segmentation_rule": "Decodable same-size JPEG and manual PNG with foreground anywhere; foreground pixels mapped to class 1.",
        "mask_link_rule": "Frozen slice_key joins the original JPG and PNG; the view gives each pair a shared SHA-256 stem.",
        "cohorts": {},
    }
    for cohort, rows, image_root, mask_root in (
        ("TC", tc, release / "development", release / "development"),
        ("IVC", ivc, release / "IVC", release / "IVC_masks"),
    ):
        cohort_summary = {}
        seen_stems = set()
        for modality in MODALITIES:
            base = voc_root(output, cohort, modality)
            for directory in ("JPEGImages", "SegmentationClass", "ImageSets/Segmentation"):
                (base / directory).mkdir(parents=True)
            selected = [r for r in rows if r["modality"] == modality]
            jobs = ((r, image_root, mask_root, external_masks.get(r["slice_key"])) for r in selected)
            counts = Counter({key: 0 for key in COUNTS})
            slices = Counter({mode: 0 for mode in MODES})
            patients = defaultdict(set)
            mask_values = Counter()
            tests = []
            with (output / f"{cohort}_{modality}_manifest_PRIVATE.jsonl").open("w") as manifest:
                with ThreadPoolExecutor(max_workers=workers) as pool:
                    for i, result in enumerate(pool.map(audit, jobs), start=1):
                        if result.stem in seen_stems:
                            raise ValueError("Duplicate input view stem")
                        seen_stems.add(result.stem)
                        counts.update(result.errors)
                        if result.foreground_count is not None:
                            mask_class = "foreground_mask" if result.foreground_count else "empty_mask"
                            counts[mask_class] += 1
                            if "classification" in result.members:
                                counts[f"classification_{mask_class}"] += 1
                        if result.mask_values is not None:
                            mask_values[",".join(map(str, result.mask_values))] += 1
                        for mode in result.members:
                            slices[mode] += 1
                            patients[mode].add(result.row["patient_id"])
                        if "segmentation" in result.members:
                            tests.append(result.stem)
                        save_views(output, cohort, result)
                        manifest.write(json.dumps({
                            "slice_key": result.row["slice_key"],
                            "stem": result.stem,
                            "patient_id": result.row["patient_id"],
                            "modality": modality,
                            "image_path": str(result.image_path) if result.image_path else None,
                            "image_sha256": result.row["assets"]["image"]["sha256"],
                            "mask_path": str(result.mask_path) if result.mask_path else None,
                            "shape_yx": result.row["shape_yx"],
                            "nonzero_valid_pixels": result.valid_count,
                            "foreground_pixels": result.foreground_count,
                            "foreground_pixels_in_valid": result.foreground_valid_count,
                            "mask_values": result.mask_values,
                            "flags": sorted(result.errors),
                            "views": sorted(result.members),
                        }) + "\n")
                        if i % 5000 == 0:
                            print(f"{cohort}/{modality} audited {i}/{len(selected)}", flush=True)
            if counts["source_integrity_error"]:
                raise ValueError(f"{cohort}/{modality}: frozen asset integrity failures {counts['source_integrity_error']}")
            if cohort == "IVC":
                (base / "ImageSets/Segmentation/test.txt").write_text("".join(f"{stem}\n" for stem in sorted(tests)))
            cohort_summary[modality] = {
                "views": {mode: {"slices": slices[mode], "patients": len(patients[mode])} for mode in MODES},
                "slice_counts": dict(counts),
                "original_png_pixel_sets": dict(mask_values),
            }
            print(f"{cohort}/{modality} complete: {dict(slices)}", flush=True)
        summary["cohorts"][cohort] = cohort_summary
    write_json(output / "audit_summary.json", summary)


def main():
    release_root = Path(__file__).resolve().parents[3] / "private/lvsi_full1030_tc_ivc_pub_v1"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--release", type=Path, default=release_root / "release")
    parser.add_argument("--gold", type=Path, default=release_root / "verified_transport/IVC_gold_PRIVATE.json")
    parser.add_argument("--gold-receipt", type=Path, default=release_root / "report/EVALUATION_DATA_UNLOCK.json")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    output = args.output.resolve()
    if output.exists():
        parser.exit(1, "Output already exists; keep it and use a new destination to rerun.\n")
    stage = Path(tempfile.mkdtemp(prefix=".input_stage_", dir=output.parent))
    try:
        prepare(args.release.resolve(), stage, args.gold, args.gold_receipt, args.workers)
        if output.exists():
            raise ValueError("Output was created during preparation")
        stage.rename(output)
    except Exception as error:
        # The manifest and exception context can hold private paths.
        detail = str(error) if isinstance(error, ValueError) else "inspect the private run environment"
        if "/" in detail and not detail.startswith(("TC/", "IVC/")):
            detail = "inspect the private run environment"
        parser.exit(1, f"Input preparation failed ({type(error).__name__}): {detail}\n")
    finally:
        if stage.exists():
            shutil.rmtree(stage)
    print("Input views published and audit complete", flush=True)


if __name__ == "__main__":
    main()
