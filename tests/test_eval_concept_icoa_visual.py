import unittest

import numpy as np
import torch
from PIL import Image

from scripts.eval.eval_concept_icoa_visual import (
    compute_strip_width,
    image_to_chw,
    parse_dataset_indices,
    render_input_conditioned_strip,
)


class ConceptICOAVisualTests(unittest.TestCase):
    def test_parse_dataset_indices_preserves_order(self):
        self.assertEqual(parse_dataset_indices("10, 3,7"), [10, 3, 7])

    def test_parse_dataset_indices_returns_none_for_empty_value(self):
        self.assertIsNone(parse_dataset_indices(None))
        self.assertIsNone(parse_dataset_indices(" "))

    def test_compute_strip_width_counts_only_generated_separators(self):
        self.assertEqual(
            compute_strip_width(tile_px=64, num_generated=8, input_gap_px=24, sep_width=1),
            607,
        )

    def test_render_input_conditioned_strip_uses_expected_geometry(self):
        real = Image.new("RGB", (4, 4), (255, 0, 0))
        generated = [
            Image.new("RGB", (4, 4), (0, 255, 0)),
            Image.new("RGB", (4, 4), (0, 0, 255)),
            Image.new("RGB", (4, 4), (255, 255, 0)),
        ]

        strip = render_input_conditioned_strip(
            real,
            generated,
            input_gap_px=2,
            sep_width=1,
            sep_color=(9, 9, 9),
        )

        self.assertEqual(strip.size, (20, 4))
        self.assertEqual(strip.getpixel((0, 0)), (255, 0, 0))
        self.assertEqual(strip.getpixel((5, 0)), (255, 255, 255))
        self.assertEqual(strip.getpixel((6, 0)), (0, 255, 0))
        self.assertEqual(strip.getpixel((10, 0)), (9, 9, 9))
        self.assertEqual(strip.getpixel((11, 0)), (0, 0, 255))
        self.assertEqual(strip.getpixel((15, 0)), (9, 9, 9))
        self.assertEqual(strip.getpixel((16, 0)), (255, 255, 0))

    def test_image_to_chw_converts_pil_rgb_to_training_range(self):
        image = Image.new("RGB", (2, 3), (255, 0, 0))

        tensor = image_to_chw(image)

        self.assertEqual(tuple(tensor.shape), (3, 3, 2))
        self.assertTrue(torch.allclose(tensor[0], torch.ones(3, 2)))
        self.assertTrue(torch.allclose(tensor[1], -torch.ones(3, 2)))
        self.assertTrue(torch.allclose(tensor[2], -torch.ones(3, 2)))

    def test_image_to_chw_converts_uint8_numpy_hwc_to_training_range(self):
        image = np.zeros((3, 2, 3), dtype=np.uint8)
        image[..., 1] = 255

        tensor = image_to_chw(image)

        self.assertEqual(tuple(tensor.shape), (3, 3, 2))
        self.assertTrue(torch.allclose(tensor[0], -torch.ones(3, 2)))
        self.assertTrue(torch.allclose(tensor[1], torch.ones(3, 2)))
        self.assertTrue(torch.allclose(tensor[2], -torch.ones(3, 2)))

    def test_image_to_chw_preserves_float_numpy_training_range(self):
        image = np.zeros((3, 2, 3), dtype=np.float32)
        image[..., 0] = -1.0
        image[..., 1] = 0.0
        image[..., 2] = 1.0

        tensor = image_to_chw(image)

        self.assertEqual(tuple(tensor.shape), (3, 3, 2))
        self.assertTrue(torch.allclose(tensor[0], -torch.ones(3, 2)))
        self.assertTrue(torch.allclose(tensor[1], torch.zeros(3, 2)))
        self.assertTrue(torch.allclose(tensor[2], torch.ones(3, 2)))


if __name__ == "__main__":
    unittest.main()
