"""Load and cache the trained Keras classifier."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import tensorflow as tf

from dr_app.labels import DR_GRADE_NAMES

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MODEL_PATH = PROJECT_ROOT / "models" / "best_model.keras"


@lru_cache(maxsize=1)
def _load_model_cached(model_path: str) -> tf.keras.Model:
    path = Path(model_path)
    if not path.is_file():
        raise FileNotFoundError(f"Trained model not found: {path}")

    model = tf.keras.models.load_model(path, compile=False)
    output_shape = model.output_shape
    if isinstance(output_shape, list) or output_shape[-1] != len(DR_GRADE_NAMES):
        raise ValueError(
            "The loaded model must return one probability for each of the five DR grades"
        )
    return model


def load_model(model_path: str | Path = DEFAULT_MODEL_PATH) -> tf.keras.Model:
    """Load the selected model once and reuse it for subsequent predictions."""
    resolved_path = str(Path(model_path).resolve())
    return _load_model_cached(resolved_path)
