from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from dr_app.predict import predict_image, validate_image


class FixedProbabilityModel:
    def predict(self, batch: np.ndarray, verbose: int = 0) -> np.ndarray:
        if batch.shape != (1, 224, 224, 3):
            raise AssertionError(f"Unexpected preprocessed input shape: {batch.shape}")
        return np.asarray([[0.05, 0.10, 0.15, 0.60, 0.10]], dtype=np.float32)


class PredictionTests(unittest.TestCase):
    def test_returns_all_probabilities_in_grade_order(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            image_path = Path(directory) / "fundus.png"
            Image.new("RGB", (32, 24), (60, 70, 80)).save(image_path)

            result = predict_image(image_path, model=FixedProbabilityModel())

        self.assertEqual(result["predicted_grade"], 3)
        self.assertEqual(result["stage_name"], "Severe DR")
        self.assertAlmostEqual(result["confidence"], 0.6)
        self.assertEqual(
            [item["grade"] for item in result["class_probabilities"]],
            [0, 1, 2, 3, 4],
        )
        self.assertAlmostEqual(
            sum(item["probability"] for item in result["class_probabilities"]),
            1.0,
        )

    def test_rejects_non_image_and_unsupported_formats(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            invalid_path = Path(directory) / "invalid.png"
            invalid_path.write_text("not an image", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "readable PNG or JPEG"):
                validate_image(invalid_path)

            bitmap_path = Path(directory) / "fundus.bmp"
            Image.new("RGB", (16, 16)).save(bitmap_path)
            with self.assertRaisesRegex(ValueError, "upload a PNG or JPEG"):
                validate_image(bitmap_path)

    def test_rejects_missing_image_paths(self) -> None:
        with self.assertRaises(FileNotFoundError):
            validate_image(Path("missing-fundus.png"))

    def test_rejects_malformed_probability_output(self) -> None:
        class InvalidModel:
            def predict(self, batch: np.ndarray, verbose: int = 0) -> np.ndarray:
                return np.asarray([[0.1, 0.1, 0.1, 0.1, 0.1]])

        with tempfile.TemporaryDirectory() as directory:
            image_path = Path(directory) / "fundus.jpg"
            Image.new("RGB", (32, 24), (60, 70, 80)).save(image_path)
            with self.assertRaisesRegex(RuntimeError, "valid five-class"):
                predict_image(image_path, model=InvalidModel())


if __name__ == "__main__":
    unittest.main()
