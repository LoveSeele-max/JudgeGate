"""DINOv2 CLS embeddings and cosine evidence for an image pair."""

from math import isfinite

import numpy as np
from PIL import Image, ImageOps

from judgegate.tools.fg_segment import EvidenceError


def dino_input(image: Image.Image) -> np.ndarray:
    image = image.convert("RGB")
    ratio = 256 / min(image.size)
    image = image.resize(tuple(int(length * ratio) for length in image.size), Image.Resampling.BICUBIC)
    left, top = (image.width - 224) // 2, (image.height - 224) // 2
    pixels = np.asarray(image.crop((left, top, left + 224, top + 224)), dtype=np.float32) / 255
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    return ((pixels - mean) / std).transpose(2, 0, 1)


def gray_foreground(image: Image.Image, mask: Image.Image, box, gray: int) -> Image.Image:
    subject = image.crop(box)
    canvas = Image.composite(subject, Image.new("RGB", subject.size, (gray,) * 3), mask.crop(box))
    # Square padding keeps a long subject from being clipped by the model's center crop.
    size = max(canvas.size)
    return ImageOps.pad(canvas, (size, size), color=(gray,) * 3)


def cosine(left: np.ndarray, right: np.ndarray) -> float:
    denominator = float(np.linalg.norm(left) * np.linalg.norm(right))
    if not isfinite(denominator) or denominator <= 1e-12:
        raise EvidenceError("invalid embedding norm")
    similarity = float(np.dot(left, right) / denominator)
    if not isfinite(similarity):
        raise EvidenceError("invalid cosine similarity")
    return min(1.0, max(-1.0, similarity))


class DinoMetric:
    def __init__(self, weights):
        import torch
        from transformers import Dinov2Model

        self.torch = torch
        torch.set_num_threads(4)
        self.model = Dinov2Model.from_pretrained(weights, local_files_only=True, use_safetensors=True).eval()

    def embeddings(self, images):
        batch = self.torch.from_numpy(np.stack([dino_input(image) for image in images]))
        with self.torch.inference_mode():
            return self.model(pixel_values=batch).last_hidden_state[:, 0].cpu().numpy()

    def compare(self, images, subjects, boxes, gray):
        raw, edited, first, second = self.embeddings([
            *images,
            *(gray_foreground(image, subject.mask, box, gray) for image, subject, box in zip(images, subjects, boxes)),
        ])
        cosine_raw, cosine_masked = cosine(raw, edited), cosine(first, second)
        return {
            "cosine_raw": cosine_raw,
            "cosine_masked": cosine_masked,
            "cosine_delta": cosine_masked - cosine_raw,
        }
