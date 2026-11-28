"""Lightweight TFLite detection service (for AWS Lambda / any low-memory host).

Drop-in replacement for ``DetectionService`` with the same ``detect()`` API,
but it needs only ``ai-edge-litert`` + numpy + Pillow (no TensorFlow, ~15 MB
instead of ~1 GB). Trade-off: Grad-CAM needs gradients, which a TFLite model
does not expose, so ``gradcam_image_base64`` is always ``None`` here.
"""

from __future__ import annotations

import io
import json
from dataclasses import dataclass

import numpy as np
from PIL import Image

from src.config import CLASS_NAMES, IMG_SIZE, MODEL_CARD_PATH, MODEL_TFLITE_PATH, configure_logging

try:  # preferred: the successor of tflite-runtime
    from ai_edge_litert.interpreter import Interpreter
except ImportError:  # pragma: no cover - fallback for older images
    from tflite_runtime.interpreter import Interpreter

logger = configure_logging(__name__)


class DetectionServiceError(Exception):
    """Raised when detection cannot be performed (bad image, missing model)."""


@dataclass
class ClassPrediction:
    class_name: str
    confidence: float

    def to_dict(self) -> dict:
        return {"class_name": self.class_name, "confidence": self.confidence}


@dataclass
class DetectionResult:
    predicted_class: str
    confidence: float
    top_3: list[ClassPrediction]
    gradcam_image_base64: str | None = None


class LiteDetectionService:
    """Loads the ``.tflite`` model once and serves predictions."""

    def __init__(self, model_path=MODEL_TFLITE_PATH, class_names: list[str] | None = None) -> None:
        if not model_path.exists():
            raise DetectionServiceError(f"TFLite model not found at '{model_path}'.")
        try:
            self._interpreter = Interpreter(model_path=str(model_path))
            self._interpreter.allocate_tensors()
            self._input = self._interpreter.get_input_details()[0]
            self._output = self._interpreter.get_output_details()[0]
        except Exception as exc:  # noqa: BLE001
            raise DetectionServiceError(f"Failed to load TFLite model: {exc}") from exc

        self.class_names = class_names or self._load_class_names()
        logger.info("Loaded TFLite model with %d classes.", len(self.class_names))

    @staticmethod
    def _load_class_names() -> list[str]:
        if MODEL_CARD_PATH.exists():
            try:
                names = json.loads(MODEL_CARD_PATH.read_text(encoding="utf-8"))["class_names"]
                if names:
                    return names
            except (json.JSONDecodeError, KeyError):
                pass
        return CLASS_NAMES

    def _decode_image(self, image_bytes: bytes) -> np.ndarray:
        try:
            img = Image.open(io.BytesIO(image_bytes)).convert("RGB").resize(IMG_SIZE)
        except Exception as exc:  # noqa: BLE001
            raise DetectionServiceError(f"Could not decode image: {exc}") from exc
        # Same preprocessing as the Keras path: float32 in [0, 255] (EfficientNet
        # normalises inside the model).
        return np.expand_dims(np.asarray(img, dtype=np.float32), axis=0)

    def detect(self, image_bytes: bytes, include_gradcam: bool = True) -> DetectionResult:
        batch = self._decode_image(image_bytes)
        self._interpreter.set_tensor(self._input["index"], batch)
        self._interpreter.invoke()
        probs = self._interpreter.get_tensor(self._output["index"])[0]

        top = np.argsort(probs)[::-1][:3]
        top_3 = [ClassPrediction(self.class_names[i], float(probs[i])) for i in top]
        logger.info("Detected '%s' (%.4f).", top_3[0].class_name, top_3[0].confidence)
        return DetectionResult(
            predicted_class=top_3[0].class_name,
            confidence=top_3[0].confidence,
            top_3=top_3,
            gradcam_image_base64=None,
        )
