import math
import unittest

from PIL import Image

from preprocessing import prepare_screenshot


class PreprocessingTests(unittest.TestCase):
    def test_direct_uses_rgb_and_preserves_continuous_coordinates(self):
        screenshot = Image.new("RGBA", (11, 9), (23, 45, 67, 89))
        prepared = prepare_screenshot(screenshot, "direct", scale_factor=1.5)

        self.assertEqual(prepared.scaled_size, (16, 14))
        self.assertEqual(prepared.tiles[0].bounds, (0, 0, 16, 14))
        self.assertEqual(prepared.tiles[0].image.getpixel((0, 0)), (23, 45, 67))
        self.assertEqual(prepared.map_point(1, 0.5, 1), (5.5, 9.0))

    def test_quadrant_order_and_odd_dimensions(self):
        screenshot = Image.new("RGB", (5, 3))
        colors = ((10, 0, 0), (20, 0, 0), (30, 0, 0), (40, 0, 0))
        bounds = ((0, 0, 3, 2), (3, 0, 5, 2), (0, 2, 3, 3), (3, 2, 5, 3))
        for color, box in zip(colors, bounds):
            screenshot.paste(color, box)

        prepared = prepare_screenshot(screenshot, "four_grid")

        self.assertEqual(tuple(tile.bounds for tile in prepared.tiles), bounds)
        self.assertEqual(tuple(tile.image.getpixel((0, 0)) for tile in prepared.tiles), colors)
        self.assertEqual(prepared.map_point(4, 0.5, 1), (4.0, 2.0))

    def test_sixteen_grid_prioritizes_remainder_pixels_at_top_and_left(self):
        prepared = prepare_screenshot(Image.new("RGB", (11, 9)), "sixteen_grid")
        self.assertEqual(len(prepared.tiles), 16)
        self.assertEqual([tile.image.width for tile in prepared.tiles[:4]], [3, 3, 3, 2])
        self.assertEqual([tile.image.height for tile in prepared.tiles[::4]], [3, 2, 2, 2])
        self.assertEqual(prepared.tiles[-1].bounds, (9, 7, 11, 9))
        self.assertEqual(prepared.map_point(16, 0.5, 0.5), (10.0, 8.0))

    def test_scaled_tile_points_use_the_actual_resized_dimensions(self):
        prepared = prepare_screenshot(Image.new("RGB", (11, 9)), "sixteen_grid", scale_factor=1.5)

        self.assertEqual(prepared.tiles[-1].bounds, (12, 11, 16, 14))
        self.assertEqual(prepared.map_point(16, 1, 1), (15 / 16 * 11, 13 / 14 * 9))

    def test_rejects_invalid_methods_scales_and_tile_numbers(self):
        screenshot = Image.new("RGB", (3, 3))
        for method, scale in (("split", 1), ("direct", 0.9), ("direct", math.inf), ("sixteen_grid", 1)):
            with self.subTest(method=method, scale=scale), self.assertRaises(ValueError):
                prepare_screenshot(screenshot, method, scale_factor=scale)
        prepared = prepare_screenshot(screenshot, "direct")
        for tile, x, y in ((0, 0, 0), (2, 0, 0), (1, -1, 0), (1, 0, math.nan)):
            with self.subTest(tile=tile, x=x, y=y), self.assertRaises(ValueError):
                prepared.map_point(tile, x, y)
