"""
API client — all HTTP communication with the FastAPI backend.

Every backend call goes through this module.
The Streamlit app never constructs raw requests itself.
"""

from __future__ import annotations

import logging
from io import BytesIO
from typing import Optional

import requests
from requests import Response

logger = logging.getLogger(__name__)


class APIError(Exception):
    """Raised when the backend returns a non-2xx status."""

    def __init__(self, status_code: int, detail: str) -> None:
        self.status_code = status_code
        self.detail = detail
        super().__init__(f"API error {status_code}: {detail}")


class TeachableAPIClient:
    """
    Typed HTTP client for the TeachableMachine FastAPI backend.

    Parameters
    ----------
    base_url : str
        Root URL of the backend (e.g. "http://backend:8000").
    timeout  : int
        Request timeout in seconds (default 120 — training can be slow).
    """

    def __init__(self, base_url: str, timeout: int = 120) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self._session = requests.Session()

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _get(self, path: str, **kwargs) -> dict:
        url = f"{self.base_url}{path}"
        try:
            resp = self._session.get(url, timeout=self.timeout, **kwargs)
            return self._handle(resp)
        except requests.ConnectionError as exc:
            raise ConnectionError(
                f"Cannot reach backend at {self.base_url}. "
                "Is the server running?"
            ) from exc

    def _post(self, path: str, **kwargs) -> dict:
        url = f"{self.base_url}{path}"
        try:
            resp = self._session.post(url, timeout=self.timeout, **kwargs)
            return self._handle(resp)
        except requests.ConnectionError as exc:
            raise ConnectionError(
                f"Cannot reach backend at {self.base_url}. "
                "Is the server running?"
            ) from exc

    def _delete(self, path: str, **kwargs) -> dict:
        url = f"{self.base_url}{path}"
        try:
            resp = self._session.delete(url, timeout=self.timeout, **kwargs)
            return self._handle(resp)
        except requests.ConnectionError as exc:
            raise ConnectionError(
                f"Cannot reach backend at {self.base_url}. "
                "Is the server running?"
            ) from exc

    @staticmethod
    def _handle(resp: Response) -> dict:
        try:
            data = resp.json()
        except Exception:
            data = {"detail": resp.text or "Empty response from server."}

        if not resp.ok:
            detail = data.get("detail", str(data))
            raise APIError(resp.status_code, detail)

        return data

    # ------------------------------------------------------------------
    # Health
    # ------------------------------------------------------------------

    def health(self) -> dict:
        """GET /health — liveness probe."""
        return self._get("/health")

    # ------------------------------------------------------------------
    # Dataset
    # ------------------------------------------------------------------

    def upload_sample(
        self,
        class_name: str,
        file_objects: list[tuple[str, bytes, str]],
    ) -> dict:
        """
        POST /upload-sample

        Parameters
        ----------
        class_name   : class label
        file_objects : list of (filename, bytes, mime_type)
        """
        files = [
            ("files", (fname, data, mime))
            for fname, data, mime in file_objects
        ]
        data = {"class_name": class_name}
        return self._post("/upload-sample", data=data, files=files)

    def dataset_status(self) -> dict:
        """GET /dataset/status"""
        return self._get("/dataset/status")

    def delete_class(self, class_name: str) -> dict:
        """DELETE /dataset/class/{class_name}"""
        return self._delete(f"/dataset/class/{class_name}")

    # ------------------------------------------------------------------
    # Training
    # ------------------------------------------------------------------

    def train(self) -> dict:
        """POST /train — blocks until training completes."""
        return self._post("/train")

    def model_status(self) -> dict:
        """GET /model/status"""
        return self._get("/model/status")

    # ------------------------------------------------------------------
    # Prediction
    # ------------------------------------------------------------------

    def predict(self, image_bytes: bytes, filename: str = "image.jpg") -> dict:
        """
        POST /predict

        Parameters
        ----------
        image_bytes : raw image bytes
        filename    : used for MIME inference
        """
        # Determine MIME type from extension
        ext = filename.rsplit(".", 1)[-1].lower()
        mime_map = {
            "jpg": "image/jpeg",
            "jpeg": "image/jpeg",
            "png": "image/png",
            "webp": "image/webp",
            "bmp": "image/bmp",
        }
        mime = mime_map.get(ext, "image/jpeg")
        files = {"file": (filename, image_bytes, mime)}
        return self._post("/predict", files=files)
