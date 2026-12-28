"""Validate a fundus image and produce a five-grade prediction."""

from __future__ import annotations

from pathlib import Path
from typing import Protocol, TypedDict

import numpy as np
from PIL import Image, UnidentifiedImageError

from dr_app.labels import DR_GRADE_NAMES
from dr_app.model_loader import DEFAULT_MODEL_PATH, load_model
from dr_app.preprocessing import DEFAULT_IMAGE_SIZE, preprocess_image


class Predictor(Protocol):
    def predict(self, batch: np.ndarray, verbose: int = 0) -> np.ndarray: ...


class ClassProbability(TypedDict):
    grade: int
    stage_name: str
    probability: float


class PredictionResult(TypedDict):
    predicted_grade: int
    stage_name: str
    confidence: float
    class_probabilities: list[ClassProbability]


def validate_image(image_path: str | Path) -> Path:
    """Accept readable PNG/JPEG files and reject other upload formats."""
    path = Path(image_path)
    if not path.is_file():
        raise FileNotFoundError(f"Image file not found: {path}")

    try:
        with Image.open(path) as image:
            if image.format not in {"PNG", "JPEG"}:
                raise ValueError("Unsupported image format; upload a PNG or JPEG image")
            image.verify()
    except (OSError, UnidentifiedImageError) as error:
        raise ValueError("Uploaded file is not a readable PNG or JPEG image") from error
    return path


def predict_image(
    image_path: str | Path,
    model_path: str | Path = DEFAULT_MODEL_PATH,
    model: Predictor | None = None,
) -> PredictionResult:
    """Predict a DR grade while preserving the canonical grade-index mapping."""
    path = validate_image(image_path)
    image = preprocess_image(path, image_size=DEFAULT_IMAGE_SIZE)
    selected_model = model if model is not None else load_model(model_path)
    output = np.asarray(
        selected_model.predict(np.expand_dims(image, axis=0), verbose=0),
        dtype=np.float64,
    )
    if output.shape != (1, len(DR_GRADE_NAMES)):
        raise RuntimeError(
            "Model output must have shape (1, 5), "
            f"but received {output.shape}"
        )

    probabilities = output[0]
    if (
        not np.isfinite(probabilities).all()
        or np.any(probabilities < 0.0)
        or np.any(probabilities > 1.0)
        or not np.isclose(probabilities.sum(), 1.0, atol=1e-4)
    ):
        raise RuntimeError("Model did not return a valid five-class probability distribution")

    predicted_grade = int(np.argmax(probabilities))
    return {
        "predicted_grade": predicted_grade,
        "stage_name": DR_GRADE_NAMES[predicted_grade],
        "confidence": float(probabilities[predicted_grade]),
        "class_probabilities": [
            {
                "grade": grade,
                "stage_name": stage_name,
                "probability": float(probabilities[grade]),
            }
            for grade, stage_name in enumerate(DR_GRADE_NAMES)
        ],
    }
