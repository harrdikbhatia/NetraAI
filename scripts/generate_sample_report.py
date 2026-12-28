"""Generate a clearly marked example PDF from a held-out APTOS image."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from dr_app.gradcam import compute_gradcam, render_gradcam_comparison
from dr_app.screening_report import build_screening_report

DEFAULT_DATA_DIR = PROJECT_ROOT.parent / "CVIP DATASET"
DEFAULT_SPLIT_PATH = PROJECT_ROOT / "outputs" / "split_manifest.json"
DEFAULT_OUTPUT_PATH = PROJECT_ROOT / "outputs" / "sample_screening_report.pdf"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--split-manifest", type=Path, default=DEFAULT_SPLIT_PATH)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_PATH)
    args = parser.parse_args()

    manifest = json.loads(args.split_manifest.read_text(encoding="utf-8"))
    if not manifest["validation_ids"]:
        parser.error("The split manifest contains no validation IDs")

    image_id = manifest["validation_ids"][0]
    image_path = args.data_dir / "train_images" / f"{image_id}.png"
    explanation = compute_gradcam(image_path)
    comparison = render_gradcam_comparison(explanation)
    report_bytes = build_screening_report(
        f"DEMO ONLY - APTOS validation image {image_id}.png",
        explanation.prediction,
        comparison,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_bytes(report_bytes)
    print(
        json.dumps(
            {
                "demonstration_only": True,
                "image_id": image_id,
                "predicted_grade": explanation.prediction["predicted_grade"],
                "stage_name": explanation.prediction["stage_name"],
                "confidence": explanation.prediction["confidence"],
                "pdf_path": str(args.output),
                "pdf_bytes": len(report_bytes),
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
