"""Grad-CAM generation for the saved EfficientNetB0 classifier."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import matplotlib
import numpy as np
import tensorflow as tf
from PIL import Image, ImageDraw, ImageOps

from dr_app.model_loader import DEFAULT_MODEL_PATH, load_model
from dr_app.predict import PredictionResult, predict_image, validate_image
from dr_app.preprocessing import DEFAULT_IMAGE_SIZE, preprocess_image

TARGET_CONVOLUTION_LAYER = "top_conv"


@dataclass(frozen=True)
class GradCAMResult:
    prediction: PredictionResult
    explanation_grade: int
    target_layer: str
    original_image: np.ndarray
    heatmap: np.ndarray
    overlay: np.ndarray


def compute_gradcam(
    image_path: str | Path,
    model_path: str | Path = DEFAULT_MODEL_PATH,
    model: tf.keras.Model | None = None,
    class_index: int | None = None,
    alpha: float = 0.4,
) -> GradCAMResult:
    """Create a heatmap and overlay; highlighted areas are not clinical evidence."""
    if not 0.0 <= alpha <= 1.0:
        raise ValueError("alpha must be between 0 and 1")
    path = validate_image(image_path)
    selected_model = model if model is not None else load_model(model_path)
    prediction = predict_image(path, model_path=model_path, model=selected_model)
    explanation_grade = (
        prediction["predicted_grade"] if class_index is None else class_index
    )
    if not 0 <= explanation_grade < len(prediction["class_probabilities"]):
        raise ValueError("class_index must be in the range 0 through 4")

    try:
        backbone = selected_model.get_layer("efficientnetb0")
        convolution_layer = backbone.get_layer(TARGET_CONVOLUTION_LAYER)
        augmentation = selected_model.get_layer("training_augmentation")
        rescaling = selected_model.get_layer("rescaling")
        pooling = selected_model.get_layer("global_average_pooling2d")
        dropout = selected_model.get_layer("dropout")
        classifier = selected_model.get_layer("grade")
    except ValueError as error:
        raise ValueError(
            "The loaded model does not expose the expected EfficientNetB0 Grad-CAM layers"
        ) from error

    feature_model = tf.keras.Model(
        inputs=backbone.input,
        outputs=[convolution_layer.output, backbone.output],
        name="gradcam_feature_extractor",
    )

    image = preprocess_image(path, image_size=DEFAULT_IMAGE_SIZE)
    input_tensor = tf.convert_to_tensor(image[np.newaxis, ...], dtype=tf.float32)
    with tf.GradientTape() as tape:
        tape.watch(input_tensor)
        augmented = augmentation(input_tensor, training=False)
        scaled = rescaling(augmented)
        feature_maps, backbone_output = feature_model(scaled, training=False)
        pooled = pooling(backbone_output)
        features = dropout(pooled, training=False)
        probabilities = classifier(features)
        score = probabilities[:, explanation_grade]

    expected_probabilities = np.asarray(
        [
            item["probability"]
            for item in prediction["class_probabilities"]
        ],
        dtype=np.float32,
    )
    if not np.allclose(
        probabilities.numpy()[0],
        expected_probabilities,
        rtol=1e-5,
        atol=1e-6,
    ):
        raise RuntimeError("Grad-CAM forward pass differs from standard prediction")

    gradients = tape.gradient(score, feature_maps)
    if gradients is None:
        raise RuntimeError(f"No gradients were produced for {TARGET_CONVOLUTION_LAYER}")
    channel_weights = tf.reduce_mean(gradients, axis=(1, 2))
    cam = tf.nn.relu(
        tf.reduce_sum(
            feature_maps * channel_weights[:, tf.newaxis, tf.newaxis, :],
            axis=-1,
        )
    )[0]
    maximum = float(tf.reduce_max(cam).numpy())
    if not np.isfinite(maximum) or maximum <= 0.0:
        raise RuntimeError("Grad-CAM produced no positive activation for the selected grade")

    height, width = DEFAULT_IMAGE_SIZE[1], DEFAULT_IMAGE_SIZE[0]
    resized_cam = tf.image.resize(
        cam[tf.newaxis, ..., tf.newaxis],
        (height, width),
        method="bilinear",
    )[0, ..., 0]
    resized_maximum = float(tf.reduce_max(resized_cam).numpy())
    if not np.isfinite(resized_maximum) or resized_maximum <= 0.0:
        raise RuntimeError("Grad-CAM heatmap could not be normalized")
    heatmap = (resized_cam / resized_maximum).numpy()
    heatmap = np.clip(heatmap, 0.0, 1.0).astype(np.float32)

    with Image.open(path) as source:
        original_image = ImageOps.pad(
            source.convert("RGB"),
            DEFAULT_IMAGE_SIZE,
            method=Image.Resampling.LANCZOS,
            color=(0, 0, 0),
            centering=(0.5, 0.5),
        )
    original_array = np.asarray(original_image, dtype=np.uint8)
    colored_heatmap = (
        matplotlib.colormaps["jet"](heatmap)[..., :3] * 255.0
    ).astype(np.uint8)
    overlay = (
        alpha * colored_heatmap.astype(np.float32)
        + (1.0 - alpha) * original_array.astype(np.float32)
    ).clip(0, 255).astype(np.uint8)

    return GradCAMResult(
        prediction=prediction,
        explanation_grade=explanation_grade,
        target_layer=convolution_layer.name,
        original_image=original_array,
        heatmap=heatmap,
        overlay=overlay,
    )


def render_gradcam_comparison(
    result: GradCAMResult,
    panel_size: int = 512,
) -> Image.Image:
    """Render the preprocessed original and its heatmap overlay side by side."""
    if panel_size < 1:
        raise ValueError("panel_size must be positive")

    original = Image.fromarray(result.original_image).resize(
        (panel_size, panel_size),
        Image.Resampling.LANCZOS,
    )
    overlay = Image.fromarray(result.overlay).resize(
        (panel_size, panel_size),
        Image.Resampling.LANCZOS,
    )
    label_height = 36
    comparison = Image.new(
        "RGB",
        (panel_size * 2, panel_size + label_height),
        color=(255, 255, 255),
    )
    comparison.paste(original, (0, 0))
    comparison.paste(overlay, (panel_size, 0))
    draw = ImageDraw.Draw(comparison)
    draw.text((12, panel_size + 10), "Original fundus image", fill=(0, 0, 0))
    draw.text((panel_size + 12, panel_size + 10), "Grad-CAM overlay", fill=(0, 0, 0))
    return comparison


def save_gradcam_comparison(
    result: GradCAMResult,
    output_path: str | Path,
    panel_size: int = 512,
) -> Path:
    """Save the preprocessed original and its heatmap overlay side by side."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    comparison = render_gradcam_comparison(result, panel_size=panel_size)
    comparison.save(path, format="PNG")
    return path
