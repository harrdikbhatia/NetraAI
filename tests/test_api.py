from __future__ import annotations

import io
import unittest

from dr_app.api import create_app
from dr_app.model_loader import load_model


class ApiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.app = create_app(model=load_model())
        cls.app.config.update(TESTING=True)
        cls.client = cls.app.test_client()

    def test_health_reports_loaded_model(self) -> None:
        response = self.client.get("/api/health")

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.get_json(), {"status": "ok", "model_loaded": True})

    def test_frontend_and_assets_are_served(self) -> None:
        page = self.client.get("/")
        stylesheet = self.client.get("/style.css")
        script = self.client.get("/script.js")

        try:
            self.assertEqual(page.status_code, 200)
            self.assertIn(b"Netra AI | Retinal screening prototype", page.data)
            self.assertEqual(stylesheet.status_code, 200)
            self.assertIn(b".screening-layout", stylesheet.data)
            self.assertEqual(script.status_code, 200)
            self.assertIn(b"predicted_grade", script.data)
        finally:
            page.close()
            stylesheet.close()
            script.close()

    def test_predict_requires_image_field(self) -> None:
        response = self.client.post("/api/predict")

        self.assertEqual(response.status_code, 400)
        self.assertIn("image", response.get_json()["error"])

    def test_predict_rejects_non_image_upload(self) -> None:
        response = self.client.post(
            "/api/predict",
            data={"image": (io.BytesIO(b"not an image"), "bad.png")},
            content_type="multipart/form-data",
        )

        self.assertEqual(response.status_code, 400)
        self.assertIn("readable PNG or JPEG", response.get_json()["error"])

    def test_predict_rejects_upload_over_configured_limit(self) -> None:
        app = create_app(model=load_model(), max_upload_bytes=64)
        response = app.test_client().post(
            "/api/predict",
            data={"image": (io.BytesIO(b"x" * 100), "too-large.png")},
            content_type="multipart/form-data",
        )

        self.assertEqual(response.status_code, 413)
        self.assertIn("limit", response.get_json()["error"])


if __name__ == "__main__":
    unittest.main()
