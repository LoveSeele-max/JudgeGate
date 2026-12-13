"""Draw an inspectable mask overlay and foreground bounding box."""

from PIL import Image, ImageDraw

from judgegate.tools.fg_segment import Foreground


def foreground_overlay(image: Image.Image, foreground: Foreground) -> Image.Image:
    image = image.convert("RGB")
    overlay = Image.blend(image, Image.new("RGB", image.size, "#39b681"), 0.35)
    result = Image.composite(overlay, image, foreground.mask)
    left, top, right, bottom = foreground.bbox
    ImageDraw.Draw(result).rectangle((left, top, right - 1, bottom - 1), outline="#ffdb58", width=3)
    return result
