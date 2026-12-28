"""Run independent predictions on held-out APTOS validation images."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from dr_app.predict import predict_image

DEFAULT_DATA_DIR = PROJECT_ROOT.parent / "CVIP DATASET"
DEFAULT_SPLIT_PATH = PROJECT_ROOT / "outputs" / "split_manifest.json"
DEFAULT_MODEL_PATH = PROJECT_ROOT / "models" / "best_model.keras"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--split-manifest", type=Path, default=DEFAULT_SPLIT_PATH)
    parser.add_argument("--model-path", type=Path, default=DEFAULT_MODEL_PATH)
    parser.add_argument("--sample-count", type=int, default=5)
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
        result = predict_image(
            args.data_dir / "train_images" / f"{image_id}.png",
            model_path=args.model_path,
        )
        results.append(
            {
                "image_id": image_id,
                "true_grade": rows[image_id],
                **result,
            }
        )

    if any(len(result["class_probabilities"]) != 5 for result in results):
        raise RuntimeError("A prediction did not include probabilities for all five grades")
    print(json.dumps(results, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
