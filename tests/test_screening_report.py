from __future__ import annotations

import unittest

from PIL import Image

from dr_app.labels import DR_GRADE_NAMES
from dr_app.screening_report import build_screening_report


class ScreeningReportTests(unittest.TestCase):
    def test_builds_a_pdf_with_canonical_probabilities(self) -> None:
        prediction = {
            "predicted_grade": 2,
            "stage_name": DR_GRADE_NAMES[2],
            "confidence": 0.6,
            "class_probabilities": [
                {"grade": grade, "stage_name": name, "probability": probability}
                for grade, (name, probability) in enumerate(
                    zip(DR_GRADE_NAMES, (0.05, 0.1, 0.6, 0.15, 0.1))
                )
            ],
        }

        report = build_screening_report(
            "retinal-example.png",
            prediction,
            Image.new("RGB", (1024, 548), color=(60, 90, 80)),
        )

        self.assertTrue(report.startswith(b"%PDF-"))
        self.assertGreater(len(report), 5_000)

    def test_rejects_misordered_grade_probabilities(self) -> None:
        prediction = {
            "predicted_grade": 0,
            "stage_name": DR_GRADE_NAMES[0],
            "confidence": 1.0,
            "class_probabilities": [
                {"grade": 1, "stage_name": DR_GRADE_NAMES[0], "probability": 1.0}
            ],
        }
        with self.assertRaisesRegex(ValueError, "all five DR grades"):
            build_screening_report(
                "retinal-example.png",
                prediction,
                Image.new("RGB", (64, 64)),
            )

    def test_requires_canonical_order_when_all_grades_are_present(self) -> None:
        prediction = {
            "predicted_grade": 0,
            "stage_name": DR_GRADE_NAMES[0],
            "confidence": 1.0,
            "class_probabilities": [
                {"grade": grade, "stage_name": name, "probability": 0.2}
                for grade, name in enumerate(DR_GRADE_NAMES)
            ],
        }
        prediction["class_probabilities"][0]["grade"] = 4
        with self.assertRaisesRegex(ValueError, "canonical grade order"):
            build_screening_report(
                "retinal-example.png",
                prediction,
                Image.new("RGB", (64, 64)),
            )


if __name__ == "__main__":
    unittest.main()
