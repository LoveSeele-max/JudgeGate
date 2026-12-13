"""Check the source digest and encode a normalized PNG for transport."""

import hashlib
from io import BytesIO
from pathlib import Path

from PIL import Image, ImageOps

from judgegate.schemas import ImageRef


def load_image(root: Path, source: ImageRef) -> Image.Image:
    path = (root / source.path).resolve()
    if not path.is_relative_to(root.resolve()):
        raise ValueError("image path lies outside the dataset")
    original = path.read_bytes()
    if hashlib.sha256(original).hexdigest() != source.sha256:
        raise ValueError(f"image digest mismatch: {path.name}")

    with Image.open(BytesIO(original)) as image:
        return ImageOps.exif_transpose(image).convert("RGB")


def prepare_image(root: Path, source: ImageRef, max_edge: int) -> bytes:
    result = BytesIO()
    prepared = load_image(root, source)
    prepared.thumbnail((max_edge, max_edge), Image.Resampling.LANCZOS)
    prepared.save(result, format="PNG")
    return result.getvalue()
