# Screenshot preprocessing

A standalone Python implementation of the image preprocessing used in the GUI
grounding experiments. It requires Python 3.10 or newer and Pillow.

```sh
python -m pip install Pillow==11.1.0
```

```python
from PIL import Image
from preprocessing import prepare_screenshot

with Image.open("screenshot.png") as screenshot:
    prepared = prepare_screenshot(screenshot, "sixteen_grid", scale_factor=1.5)

first_tile = prepared.tiles[0]
print(first_tile.bounds)  # left, top, right, bottom in the resized screenshot
print(prepared.map_point(1, 0.5, 0.5))  # x, y in original screenshot pixels
```

The methods are `direct` (whole screenshot), `four_grid` (2×2), and
`sixteen_grid` (4×4). Images are converted to RGB and scaled with Pillow's
Lanczos resampling before tiling. The scale defaults to 1. Tiles are numbered
from 1, left to right and then top to bottom. Bounds use exclusive right and
bottom edges, and any extra pixels are assigned to the first columns and rows.

`map_point` accepts coordinates in [0, 1]. For tiled methods, 1 maps to the last
pixel of the selected tile on that axis. For `direct`, coordinates remain
continuous across the full image extent.

```sh
python -m unittest -q
```
