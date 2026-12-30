"""Screenshot scaling, fixed-grid tiling, and click-coordinate mapping."""

from dataclasses import dataclass
from itertools import accumulate
from math import floor, isfinite

from PIL import Image


GRID_SIDES = {"direct": 1, "four_grid": 2, "sixteen_grid": 4}


@dataclass(frozen=True)
class Tile:
    image: Image.Image
    bounds: tuple[int, int, int, int]


@dataclass(frozen=True)
class PreparedScreenshot:
    original_size: tuple[int, int]
    scaled_size: tuple[int, int]
    method: str
    tiles: tuple[Tile, ...]

    def map_point(self, tile_number: int, x: float, y: float) -> tuple[float, float]:
        """Map a tile-relative [0, 1] point to pixels in the original screenshot."""
        if type(tile_number) is not int or not 1 <= tile_number <= len(self.tiles):
            raise ValueError("Tile number must be a valid one-based index.")
        if not (0 <= x <= 1 and 0 <= y <= 1):
            raise ValueError("Tile-relative coordinates must be between 0 and 1.")
        if self.method != "direct":
            left, top, right, bottom = self.tiles[tile_number - 1].bounds
            x = (left + floor(x * (right - left - 1) + 0.5)) / self.scaled_size[0]
            y = (top + floor(y * (bottom - top - 1) + 0.5)) / self.scaled_size[1]
        return x * self.original_size[0], y * self.original_size[1]


def _intervals(length: int, count: int) -> list[tuple[int, int]]:
    base, remainder = divmod(length, count)
    edges = list(accumulate([base + (index < remainder) for index in range(count)], initial=0))
    return list(zip(edges, edges[1:]))


def prepare_screenshot(
    screenshot: Image.Image, method: str = "direct", *, scale_factor: float = 1.0,
) -> PreparedScreenshot:
    """Convert to RGB, resize, and return tiles in row-major order."""
    if method not in GRID_SIDES:
        raise ValueError(f"Unknown screenshot method: {method!r}.")
    if not isfinite(scale_factor) or scale_factor < 1:
        raise ValueError("Scale factor must be finite and at least 1.")

    original_size = screenshot.size
    scaled_size = tuple(round(length * scale_factor) for length in original_size)
    side = GRID_SIDES[method]
    if min(scaled_size) < side:
        raise ValueError(f"The resized screenshot needs at least {side} pixels on each side.")

    scaled = screenshot.convert("RGB")
    if scaled.size != scaled_size:
        scaled = scaled.resize(scaled_size, Image.Resampling.LANCZOS)
    width, height = scaled_size
    if method == "direct":
        tiles = (Tile(scaled, (0, 0, width, height)),)
    else:
        columns = _intervals(width, side)
        rows = _intervals(height, side)
        boxes = [
            (left, top, right, bottom)
            for top, bottom in rows
            for left, right in columns
        ]
        tiles = tuple(Tile(scaled.crop(box), box) for box in boxes)
    return PreparedScreenshot(original_size, scaled_size, method, tiles)
