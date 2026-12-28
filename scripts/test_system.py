"""Verify backend predictions match the independent predictor on held-out images."""

from __future__ import annotations

import argparse
import base64
import csv
import json
import sys
from io import BytesIO
from pathlib import Path

from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from dr_app.api import create_app
from dr_app.model_loader import load_model
from dr_app.predict import predict_image

DEFAULT_DATA_DIR = PROJECT_ROOT.parent / "CVIP DATASET"
DEFAULT_SPLIT_PATH = PROJECT_ROOT / "outputs" / "split_manifest.json"
DEFAULT_MODEL_PATH = PROJECT_ROOT / "models" / "best_model.keras"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--split-manifest", type=Path, default=DEFAULT_SPLIT_PATH)
    parser.add_argument("--model-path", type=Path, default=DEFAULT_MODEL_PATH)
    parser.add_argument("--sample-count", type=int, default=3)
    args = parser.parse_args()
    if args.sample_count < 1:
        parser.error("--sample-count must be positive")

    manifest = json.loads(args.split_manifest.read_text(encoding="utf-8"))
    validation_ids = manifest["validation_ids"][: args.sample_count]
    with (args.data_dir / "train.csv").open(
        "r", newline="", encoding="utf-8-sig"
    ) as file:
        rows = {row["id_code"]: int(row["diagnosis"]) for row in csv.DictReader(file)}

    model = load_model(args.model_path)
    app = create_app(model=model)
    app.config.update(TESTING=True)
    client = app.test_client()
    results = []

    for image_id in validation_ids:
        if image_id not in rows:
            raise ValueError(f"Validation ID is absent from train.csv: {image_id}")
        image_path = args.data_dir / "train_images" / f"{image_id}.png"
        independent_result = predict_image(image_path, model=model)
        with image_path.open("rb") as image_file:
            response = client.post(
                "/api/predict",
                data={"image": (image_file, image_path.name)},
                content_type="multipart/form-data",
            )
        try:
            if response.status_code != 200:
                raise RuntimeError(
                    f"Backend failed for {image_id}: "
                    f"{response.status_code} {response.get_data(as_text=True)}"
                )
            backend_result = response.get_json()
            if backend_result is None:
                raise RuntimeError(f"Backend returned no JSON response for {image_id}")
            if (
                backend_result["predicted_grade"] != independent_result["predicted_grade"]
                or backend_result["stage_name"] != independent_result["stage_name"]
                or backend_result["class_probabilities"]
                != independent_result["class_probabilities"]
            ):
                raise AssertionError(
                    f"Backend and independent prediction differ for {image_id}"
                )

            comparison_bytes = base64.b64decode(
                backend_result["gradcam"]["comparison_png_base64"],
                validate=True,
            )
            with Image.open(BytesIO(comparison_bytes)) as comparison:
                if comparison.format != "PNG":
                    raise AssertionError(f"Grad-CAM output is not PNG for {image_id}")
                comparison.verify()

            report_bytes = base64.b64decode(
                backend_result["report_pdf_base64"],
                validate=True,
            )
            if not report_bytes.startswith(b"%PDF-"):
                raise AssertionError(f"Backend report is not a PDF for {image_id}")

            results.append(
                {
                    "image_id": image_id,
                    "true_grade": rows[image_id],
                    "predicted_grade": backend_result["predicted_grade"],
                    "stage_name": backend_result["stage_name"],
                    "confidence": backend_result["confidence"],
                    "backend_matches_independent": True,
                    "gradcam_png_bytes": len(comparison_bytes),
                    "report_pdf_bytes": len(report_bytes),
                }
            )
        finally:
            response.close()

    print(json.dumps(results, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
