from __future__ import annotations

import unittest

from dr_app.labels import DR_GRADE_NAMES
from dr_app.train import stratified_split


class TrainingSplitTests(unittest.TestCase):
    def test_grade_indices_keep_the_canonical_order(self) -> None:
        self.assertEqual(
            DR_GRADE_NAMES,
            (
                "No DR",
                "Mild DR",
                "Moderate DR",
                "Severe DR",
                "Proliferative DR",
            ),
        )

    def test_split_is_stratified_and_has_no_image_id_overlap(self) -> None:
        rows = [
            {"id_code": f"grade-{grade}-{index}", "diagnosis": str(grade)}
            for grade in range(5)
            for index in range(5)
        ]

        train_rows, validation_rows = stratified_split(rows, 0.2)

        self.assertEqual(len(train_rows), 20)
        self.assertEqual(len(validation_rows), 5)
        train_ids = {row["id_code"] for row in train_rows}
        validation_ids = {row["id_code"] for row in validation_rows}
        self.assertFalse(train_ids & validation_ids)
        self.assertEqual(
            {row["diagnosis"] for row in validation_rows},
            {str(grade) for grade in range(5)},
        )


if __name__ == "__main__":
    unittest.main()
