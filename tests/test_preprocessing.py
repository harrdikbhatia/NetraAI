from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from dr_app.preprocessing import preprocess_image


class PreprocessingTests(unittest.TestCase):
    def test_returns_rgb_float_image_with_expected_range_and_shape(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            image_path = Path(directory) / "fundus.png"
            Image.new("RGB", (4, 2), (255, 128, 0)).save(image_path)

            result = preprocess_image(image_path, image_size=(8, 8))

        self.assertEqual(result.shape, (8, 8, 3))
        self.assertEqual(result.dtype, np.float32)
        self.assertTrue(np.all(result >= 0.0))
        self.assertTrue(np.all(result <= 1.0))
        np.testing.assert_allclose(result[4, 4], (1.0, 128 / 255.0, 0.0))
        np.testing.assert_array_equal(result[0, 0], (0.0, 0.0, 0.0))

    def test_rejects_non_positive_image_dimensions(self) -> None:
        with self.assertRaisesRegex(ValueError, "must be positive"):
            preprocess_image("unused.png", image_size=(0, 224))


if __name__ == "__main__":
    unittest.main()
