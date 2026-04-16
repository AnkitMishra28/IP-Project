from __future__ import annotations

import io
from pathlib import Path

import cv2
import numpy as np
import torch

from model_def import SITModel, apply_sit


class SITInference:
    def __init__(self, weights_path: str | Path, device: str | None = None):
        self.weights_path = Path(weights_path)
        if not self.weights_path.exists():
            raise FileNotFoundError(f"Model weights not found: {self.weights_path}")

        if device is None:
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = device

        self.model = SITModel().to(self.device)
        state = torch.load(self.weights_path, map_location=self.device)
        self.model.load_state_dict(state)
        self.model.eval()

    def preprocess(self, image_bytes: bytes) -> torch.Tensor:
        array = np.frombuffer(image_bytes, np.uint8)
        img = cv2.imdecode(array, cv2.IMREAD_GRAYSCALE)
        if img is None:
            raise ValueError("Could not decode image. Send a valid JPG/PNG file.")

        img = cv2.resize(img, (128, 128)).astype(np.float32) / 255.0
        tensor = torch.from_numpy(img).unsqueeze(0).unsqueeze(0).to(self.device)
        return tensor

    def predict_tensor(self, x: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            v, delta = self.model(x)
            v = torch.tanh(v) * 0.06
            delta = torch.tanh(delta) * 0.04
            output = apply_sit(x, v, delta)
            output = torch.clamp(output, 0.0, 1.0)
        return output

    def predict_image(self, image_bytes: bytes) -> bytes:
        x = self.preprocess(image_bytes)
        y = self.predict_tensor(x)

        out_np = (y.squeeze().cpu().numpy() * 255.0).astype(np.uint8)
        ok, encoded = cv2.imencode(".png", out_np)
        if not ok:
            raise RuntimeError("Failed to encode output image.")
        return encoded.tobytes()
