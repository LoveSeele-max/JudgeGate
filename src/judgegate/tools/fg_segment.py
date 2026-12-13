"""Run the RMBG-1.4 ONNX model and map its foreground back to the original image."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image


class EvidenceError(ValueError):
    """The tool could not produce usable evidence for the image."""


@dataclass(frozen=True)
class Foreground:
    mask: Image.Image
    bbox: tuple[int, int, int, int]
    area_fraction: float


def require_single_foreground(subject: Foreground) -> None:
    """Treat two large, disconnected regions as an ambiguous crop."""
    from scipy.ndimage import label

    regions, count = label(np.asarray(subject.mask) != 0, np.ones((3, 3), dtype=bool))
    if count == 0:
        raise EvidenceError("empty foreground mask")
    if count == 1:
        return
    counts = np.sort(np.bincount(regions.ravel())[1:])
    if counts[-2] >= max(0.01 * regions.size, 0.25 * counts[-1]):
        raise EvidenceError("multiple large disconnected foreground regions")


def foreground(scores: np.ndarray, size: tuple[int, int], threshold: float) -> Foreground:
    if scores.ndim != 2 or not scores.size or not np.isfinite(scores).all():
        raise EvidenceError("invalid foreground scores")
    resized = np.asarray(Image.fromarray(scores.astype(np.float32)).resize(size, Image.Resampling.BILINEAR))
    low, high = float(resized.min()), float(resized.max())
    if high - low < 1e-6:
        raise EvidenceError("empty or uniform foreground")
    pixels = (resized - low) / (high - low) >= threshold
    mask = Image.fromarray(pixels.astype(np.uint8) * 255)
    bbox = mask.getbbox()
    if bbox is None:
        raise EvidenceError("empty foreground mask")
    return Foreground(mask, bbox, float(pixels.mean()))


class Rmbg:
    def __init__(self, weights: Path):
        import onnxruntime as ort

        settings = ort.SessionOptions()
        settings.intra_op_num_threads = 4
        settings.inter_op_num_threads = 1
        self.session = ort.InferenceSession(str(weights), sess_options=settings, providers=["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name

    def segment(self, image: Image.Image, threshold: float = 0.5) -> Foreground:
        if not 0 < threshold < 1:
            raise ValueError("foreground threshold must be between 0 and 1")
        resized = image.convert("RGB").resize((1024, 1024), Image.Resampling.BILINEAR)
        batch = (np.asarray(resized, dtype=np.float32) / 255.0 - 0.5).transpose(2, 0, 1)[None, ...]
        try:
            scores, = self.session.run(None, {self.input_name: batch})
        except Exception as error:
            raise EvidenceError(f"RMBG inference failed: {error}") from error
        return foreground(scores[0, 0], image.size, threshold)
