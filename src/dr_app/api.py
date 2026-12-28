"""Flask API for retinal image prediction and Grad-CAM comparison."""

from __future__ import annotations

import base64
import io
from pathlib import Path
from tempfile import NamedTemporaryFile

import tensorflow as tf
from flask import Flask, jsonify, request, send_from_directory
from werkzeug.exceptions import RequestEntityTooLarge

from dr_app.gradcam import compute_gradcam, render_gradcam_comparison
from dr_app.model_loader import DEFAULT_MODEL_PATH, load_model
from dr_app.predict import validate_image
from dr_app.screening_report import build_screening_report

MAX_UPLOAD_BYTES = 16 * 1024 * 1024
PROJECT_ROOT = Path(__file__).resolve().parents[2]
FRONTEND_DIR = PROJECT_ROOT / "frontend"
MEDICAL_DISCLAIMER = (
    "This research prototype is not a diagnosis or a substitute for an "
    "ophthalmologist. Grad-CAM highlights model influence and is not definitive "
    "clinical evidence."
)


def create_app(
    model_path: str | Path = DEFAULT_MODEL_PATH,
    model: tf.keras.Model | None = None,
    max_upload_bytes: int = MAX_UPLOAD_BYTES,
) -> Flask:
    if max_upload_bytes < 1:
        raise ValueError("max_upload_bytes must be positive")

    app = Flask(
        __name__,
        static_folder=str(FRONTEND_DIR),
        static_url_path="",
    )
    app.config["MAX_CONTENT_LENGTH"] = max_upload_bytes
    app.config["DR_MODEL"] = model if model is not None else load_model(model_path)

    @app.errorhandler(RequestEntityTooLarge)
    def handle_large_upload(_error: RequestEntityTooLarge):
        return jsonify(error=f"Image upload exceeds the {max_upload_bytes}-byte limit"), 413

    @app.get("/api/health")
    def health():
        return jsonify(status="ok", model_loaded=True)

    @app.get("/")
    def index():
        return send_from_directory(FRONTEND_DIR, "index.html")

    @app.post("/api/predict")
    def predict():
        uploaded_file = request.files.get("image")
        if uploaded_file is None:
            return jsonify(error="Missing multipart file field: image"), 400

        temp_path: Path | None = None
        try:
            with NamedTemporaryFile(prefix="dr-upload-", suffix=".upload", delete=False) as file:
                temp_path = Path(file.name)
            uploaded_file.save(temp_path)
        except OSError as error:
            if temp_path is not None:
                temp_path.unlink(missing_ok=True)
            app.logger.exception("Failed to stage uploaded retinal image")
            return jsonify(error=f"Could not read uploaded image: {error}"), 500

        try:
            validate_image(temp_path)
        except (OSError, ValueError) as error:
            temp_path.unlink(missing_ok=True)
            return jsonify(error=str(error)), 400

        try:
            explanation = compute_gradcam(
                temp_path,
                model=app.config["DR_MODEL"],
            )
            comparison = render_gradcam_comparison(explanation)
            buffer = io.BytesIO()
            comparison.save(buffer, format="PNG")
            comparison_data = base64.b64encode(buffer.getvalue()).decode("ascii")
            response = dict(explanation.prediction)
            response["gradcam"] = {
                "target_layer": explanation.target_layer,
                "explanation_grade": explanation.explanation_grade,
                "comparison_png_base64": comparison_data,
            }
            report_bytes = build_screening_report(
                uploaded_file.filename or "retinal-image.png",
                explanation.prediction,
                comparison,
            )
            response["report_filename"] = "netra-ai-screening-report.pdf"
            response["report_pdf_base64"] = base64.b64encode(report_bytes).decode("ascii")
            response["medical_disclaimer"] = MEDICAL_DISCLAIMER
            return jsonify(response)
        except (OSError, ValueError, RuntimeError, tf.errors.OpError) as error:
            app.logger.exception("Prediction or Grad-CAM generation failed")
            return jsonify(error=f"Prediction failed: {error}"), 500
        finally:
            temp_path.unlink(missing_ok=True)

    return app
