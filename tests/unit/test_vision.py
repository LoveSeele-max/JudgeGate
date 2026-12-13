import unittest

import numpy as np
from PIL import Image

from judgegate.tools.dino_metric import cosine, gray_foreground
from judgegate.tools.fg_segment import EvidenceError, foreground, require_single_foreground
from judgegate.tools.subject_crop import crop_pair, padded_box


class VisionTests(unittest.TestCase):
    def test_foreground_polarity_and_box_use_original_coordinates(self):
        scores = np.zeros((10, 10), dtype=np.float32)
        scores[3:7, :5] = 1
        mask = foreground(scores, (100, 50), 0.5)
        self.assertEqual(mask.bbox, (0, 15, 50, 35))
        self.assertEqual(mask.mask.getpixel((0, 16)), 255)
        self.assertEqual(mask.mask.getpixel((99, 49)), 0)
        self.assertEqual(padded_box(mask.bbox, mask.mask.size, 0.1), (0, 13, 55, 37))

    def test_empty_mask_and_multiple_large_regions_are_rejected(self):
        with self.assertRaisesRegex(EvidenceError, "uniform"):
            foreground(np.zeros((20, 20)), (20, 20), 0.5)
        scores = np.zeros((30, 30))
        scores[1:8, 1:8] = 1
        scores[20:27, 20:27] = 1
        with self.assertRaisesRegex(EvidenceError, "disconnected"):
            require_single_foreground(foreground(scores, (30, 30), 0.5))

    def test_crop_sheet_has_two_panels_and_masked_image_keeps_rgb_foreground(self):
        image = Image.new("RGB", (40, 20), "red")
        mask = Image.new("L", image.size)
        mask.paste(255, (10, 2, 20, 18))
        prepared = gray_foreground(image, mask, (0, 0, 40, 20), 127)
        self.assertEqual(prepared.size, (40, 40))
        self.assertEqual(prepared.getpixel((15, 20)), (255, 0, 0))
        self.assertEqual(prepared.getpixel((0, 0)), (127, 127, 127))
        sheet = crop_pair(image, Image.new("RGB", (20, 40), "blue"))
        self.assertEqual(sheet.getpixel((160, 184)), (255, 0, 0))
        self.assertEqual(sheet.getpixel((480, 184)), (0, 0, 255))

    def test_same_embedding_and_zero_norm(self):
        vector = np.array([1.0, 2.0, 3.0])
        self.assertAlmostEqual(cosine(vector, vector), 1)
        with self.assertRaisesRegex(EvidenceError, "embedding norm"):
            cosine(vector, np.zeros_like(vector))
