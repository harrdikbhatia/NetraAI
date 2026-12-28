"""Generate Grad-CAM comparisons for held-out validation images."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from dr_app.gradcam import compute_gradcam, save_gradcam_comparison

DEFAULT_DATA_DIR = PROJECT_ROOT.parent / "CVIP DATASET"
DEFAULT_SPLIT_PATH = PROJECT_ROOT / "outputs" / "split_manifest.json"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "outputs" / "gradcam"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--split-manifest", type=Path, default=DEFAULT_SPLIT_PATH)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--sample-count", type=int, default=3)
    args = parser.parse_args()
    if args.sample_count < 1:
        parser.error("--sample-count must be positive")

    split = json.loads(args.split_manifest.read_text(encoding="utf-8"))
    validation_ids = split["validation_ids"][: args.sample_count]
    if not validation_ids:
        parser.error("The split manifest contains no validation IDs")

    with (args.data_dir / "train.csv").open(
        "r", newline="", encoding="utf-8-sig"
    ) as file:
        rows = {row["id_code"]: int(row["diagnosis"]) for row in csv.DictReader(file)}

    results = []
    for image_id in validation_ids:
        if image_id not in rows:
            raise ValueError(f"Validation ID is absent from train.csv: {image_id}")
        image_path = args.data_dir / "train_images" / f"{image_id}.png"
        explanation = compute_gradcam(image_path)
        output_path = save_gradcam_comparison(
            explanation,
            args.output_dir / f"{image_id}_gradcam.png",
        )
        results.append(
            {
                "image_id": image_id,
                "true_grade": rows[image_id],
                "predicted_grade": explanation.prediction["predicted_grade"],
                "explanation_grade": explanation.explanation_grade,
                "target_layer": explanation.target_layer,
                "heatmap_range": [
                    float(explanation.heatmap.min()),
                    float(explanation.heatmap.max()),
                ],
                "comparison_path": str(output_path),
            }
        )

    print(json.dumps(results, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
