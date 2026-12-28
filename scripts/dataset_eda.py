"""Validate and summarize the APTOS training dataset."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from PIL import Image, UnidentifiedImageError

EXPECTED_COLUMNS = {"id_code", "diagnosis"}
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_DIR = PROJECT_ROOT.parent / "CVIP DATASET"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "outputs"
sys.path.insert(0, str(PROJECT_ROOT / "src"))
from dr_app.labels import DR_GRADE_NAMES

GRADE_NAMES = dict(enumerate(DR_GRADE_NAMES))


def read_training_rows(csv_path: Path) -> list[dict[str, str]]:
    with csv_path.open("r", newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)
        if set(reader.fieldnames or ()) != EXPECTED_COLUMNS:
            raise ValueError(
                f"Expected CSV columns {sorted(EXPECTED_COLUMNS)}, "
                f"found {reader.fieldnames}"
            )
        return list(reader)


def inspect_dataset(data_dir: Path) -> dict[str, object]:
    csv_path = data_dir / "train.csv"
    image_dir = data_dir / "train_images"
    rows = read_training_rows(csv_path)

    image_files = sorted(path for path in image_dir.iterdir() if path.is_file())
    image_by_id: dict[str, Path] = {}
    duplicate_image_ids: set[str] = set()
    for path in image_files:
        if path.suffix.lower() == ".png":
            if path.stem in image_by_id:
                duplicate_image_ids.add(path.stem)
            image_by_id[path.stem] = path

    ids = [(row.get("id_code") or "").strip() for row in rows]
    duplicate_ids = sorted(
        image_id
        for image_id, count in Counter(image_id for image_id in ids if image_id).items()
        if count > 1
    )
    blank_rows = [
        row_number
        for row_number, row in enumerate(rows, start=2)
        if not (row.get("id_code") or "").strip()
        or not (row.get("diagnosis") or "").strip()
    ]
    invalid_labels = [
        {
            "row": row_number,
            "id_code": row.get("id_code") or "",
            "diagnosis": row.get("diagnosis") or "",
        }
        for row_number, row in enumerate(rows, start=2)
        if (row.get("diagnosis") or "").strip()
        not in {str(grade) for grade in GRADE_NAMES}
    ]
    missing_images = sorted(
        image_id for image_id in ids if image_id and image_id not in image_by_id
    )
    csv_ids = set(ids)
    unmatched_images = sorted(set(image_by_id) - csv_ids)
    unsupported_files = sorted(
        path.name for path in image_files if path.suffix.lower() != ".png"
    )

    if (
        duplicate_ids
        or duplicate_image_ids
        or blank_rows
        or invalid_labels
        or missing_images
        or unmatched_images
        or unsupported_files
    ):
        raise ValueError(
            "Dataset validation failed: "
            f"duplicate CSV IDs={len(duplicate_ids)}, "
            f"duplicate image IDs={len(duplicate_image_ids)}, "
            f"unsupported files={len(unsupported_files)}, blank rows={len(blank_rows)}, "
            f"invalid labels={len(invalid_labels)}, missing images={len(missing_images)}, "
            f"unmatched images={len(unmatched_images)}"
        )

    grade_counts = Counter(int(row["diagnosis"]) for row in rows)
    dimensions: Counter[str] = Counter()
    total_image_bytes = 0
    decode_failures: list[dict[str, str]] = []

    for image_id in ids:
        path = image_by_id[image_id]
        total_image_bytes += path.stat().st_size
        try:
            with Image.open(path) as image:
                image.verify()
            with Image.open(path) as image:
                width, height = image.size
        except (OSError, UnidentifiedImageError) as error:
            decode_failures.append(
                {"file": path.name, "error": f"{type(error).__name__}: {error}"}
            )
            continue
        dimensions[f"{width}x{height}"] += 1

    if decode_failures:
        raise ValueError(
            f"Found {len(decode_failures)} unreadable images; "
            f"examples: {decode_failures[:5]}"
        )

    return {
        "csv_path": str(csv_path),
        "image_directory": str(image_dir),
        "training_rows": len(rows),
        "training_images": len(image_by_id),
        "matched_images": len(rows) - len(missing_images),
        "duplicate_id_records": 0,
        "missing_images": 0,
        "unmatched_images": 0,
        "invalid_labels": 0,
        "blank_rows": 0,
        "unreadable_images": 0,
        "grade_mapping": {str(grade): name for grade, name in GRADE_NAMES.items()},
        "grade_counts": {
            str(grade): grade_counts.get(grade, 0) for grade in GRADE_NAMES
        },
        "image_dimensions": dict(sorted(dimensions.items())),
        "total_image_bytes": total_image_bytes,
        "mean_image_bytes": total_image_bytes / len(image_files) if image_files else 0,
    }


def save_class_distribution(report: dict[str, object], output_dir: Path) -> None:
    counts = report["grade_counts"]
    grades = list(GRADE_NAMES)
    values = [counts[str(grade)] for grade in grades]

    figure, axis = plt.subplots(figsize=(8, 5))
    bars = axis.bar(
        [f"{grade}: {GRADE_NAMES[grade]}" for grade in grades],
        values,
        color="#3478a8",
    )
    axis.set_title("APTOS 2019 training labels")
    axis.set_ylabel("Number of images")
    axis.tick_params(axis="x", rotation=18)
    axis.bar_label(bars, padding=3)
    figure.tight_layout()
    figure.savefig(output_dir / "dataset_class_distribution.png", dpi=160)
    plt.close(figure)


def save_dimension_distribution(report: dict[str, object], output_dir: Path) -> None:
    dimensions = report["image_dimensions"]
    labels = list(dimensions)
    counts = list(dimensions.values())

    figure, axis = plt.subplots(figsize=(10, 5))
    axis.bar(labels, counts, color="#3b8c75")
    axis.set_title("Source image dimensions")
    axis.set_xlabel("Width x height (pixels)")
    axis.set_ylabel("Number of images")
    axis.tick_params(axis="x", rotation=65)
    figure.tight_layout()
    figure.savefig(output_dir / "dataset_image_dimensions.png", dpi=160)
    plt.close(figure)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    try:
        report = inspect_dataset(args.data_dir)
    except (OSError, ValueError) as error:
        print(f"Dataset inspection failed: {error}", file=sys.stderr)
        return 1

    report_path = args.output_dir / "dataset_report.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    save_class_distribution(report, args.output_dir)
    save_dimension_distribution(report, args.output_dir)
    print(json.dumps(report, indent=2))
    print(f"\nEDA outputs saved to: {args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
