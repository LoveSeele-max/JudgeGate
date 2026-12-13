"""Crop the original color image with context around the foreground box."""

from math import ceil

from PIL import Image, ImageDraw, ImageOps


def padded_box(bbox, size, padding):
    left, top, right, bottom = bbox
    width, height = size
    pad_x = ceil((right - left) * padding)
    pad_y = ceil((bottom - top) * padding)
    return max(0, left - pad_x), max(0, top - pad_y), min(width, right + pad_x), min(height, bottom + pad_y)


def crop_pair(reference, test):
    side = 320
    header = 24
    panel = Image.new("RGB", (side * 2, side + header), "#f5f5f5")
    draw = ImageDraw.Draw(panel)
    for index, (role, crop) in enumerate((("Reference", reference), ("Test", test))):
        scaled = ImageOps.contain(crop, (side, side), Image.Resampling.LANCZOS)
        offset = index * side
        panel.paste(scaled, (offset + (side - scaled.width) // 2, header + (side - scaled.height) // 2))
        draw.text((offset + 8, 6), role, fill="black")
    return panel
