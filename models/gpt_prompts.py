"""Prompts shared by the OpenAI-compatible GUI grounding adapters."""

import json

from models.api_profiles import QWEN_VL_MODELS

SYSTEM_PROMPT = "You are an expert in using electronic devices and interacting with graphic interfaces. You should not call any external tools."
COORDINATE_RANGES = {"0-1": 1, "0-10": 10, "0-1000": 1000}
OUTPUT_FORMATS = ("object", "point-array")


def positive_prompt(
    instruction, layout_description=None, image_count=None, image_number_format="number",
    coordinate_max=1, *, model=None, output_format="object",
):
    if coordinate_max not in COORDINATE_RANGES.values():
        raise ValueError("Coordinate maximum must be 1, 10, or 1000.")
    tile_location = ""
    if image_count is None:
        response_format = 'Return a click point as {"x": number, "y": number}.\n'
        coordinate_scope = "the full screenshot"
    else:
        response_format = (
            f'Return {{"image": {image_number_format}, "x": number, "y": number}}, '
            f"using an image number from 1 to {image_count}.\n"
        )
        coordinate_scope = "the selected image tile"
    output_type = "JSON object"
    extra_keys = "extra keys, "
    if output_format == "point-array":
        output_type = "parenthesized coordinate sequence"
        extra_keys = "extra elements, "
        example = [375, 620] if coordinate_max == 1000 else [0.375 * coordinate_max, 0.62 * coordinate_max]
        response_format = "Return the click point as (x,y).\n"
        if image_count is not None and image_count > 1:
            example.insert(0, 1)
            response_format = (
                "Return the click point as (image,x,y). "
                f"The first value is the integer image number from 1 to {image_count}.\n"
            )
        response_format += f"Format example: ({','.join(map(str, example))})\n"
    elif model in QWEN_VL_MODELS:
        example = {}
        if image_count is not None:
            example["image"] = 1
            tile_location = f"Use an image number from 1 to {image_count}.\n{tile_location}"
        x, y = 375, 620
        if coordinate_max != 1000:
            x, y = x * coordinate_max / 1000, y * coordinate_max / 1000
        example.update(x=x, y=y)
        response_format = (
            "Keep x and y as separate numeric JSON properties. Do not put x and y in an array, "
            "and do not omit either property. Do not quote the coordinate values.\n"
            f"Format example: {json.dumps(example)}\n"
        )
    layout = f"{layout_description}\n" if layout_description else ""
    return (
        "You are a GUI grounding model.\n"
        f"{layout}\n"
        "Locate the UI element that best matches the instruction.\n\n"
        f"Return exactly one {output_type} and nothing else.\n"
        f"Do not use Markdown fences or include explanations, {extra_keys}or text outside the {output_type}.\n\n"
        f"{response_format}\n"
        f"{tile_location}"
        f"Use normalized coordinates from 0 to {coordinate_max} within {coordinate_scope}.\n"
        "x increases from left to right and y increases from top to bottom.\n"
        f"The top-left is (0, 0) and the bottom-right is ({coordinate_max}, {coordinate_max}).\n"
        "Choose a point inside the target UI element, preferably near its center.\n"
        f"Use decimal numbers between 0 and {coordinate_max}.\n\n"
        f"Instruction:\n{instruction}"
    )


def negative_prompt(instruction, *, coordinate_max=1):
    coordinate_scope = "normalized to the full screenshot"
    if coordinate_max != 1:
        coordinate_scope += f" on a scale from 0 to {coordinate_max} on each axis"
    return (
        "You are a GUI grounding model. Determine whether the UI element described by the instruction exists in the screenshot.\n\n"
        "Return exactly one JSON object and nothing else.\n"
        "Do not use Markdown fences.\n"
        "Do not include explanations, extra keys, a bounding box, or any text outside the JSON object.\n\n"
        'If the element exists, return {"x": number, "y": number} with a click point '
        f"{coordinate_scope}.\n"
        'If the element does not exist, return {"result": "negative"}.\n\n'
        "Instruction:\n"
        f"{instruction}"
    )


def four_grid_prompt(
    instruction, coordinate_max=1, *, model=None, output_format="object",
):
    layout = (
        "The original screenshot was split by a vertical and a horizontal line through its center into four images. "
        "Image 1 is top-left, image 2 is top-right, image 3 is bottom-left, and image 4 is bottom-right."
    )
    return positive_prompt(
        instruction, layout, image_count=4, image_number_format="1",
        coordinate_max=coordinate_max,
        model=model, output_format=output_format,
    )


def grid_prompt(
    instruction, columns, rows=2, *, coordinate_max=1,
    model=None, output_format="object",
):
    count = rows * columns
    if rows == 1 and columns == 1:
        layout = "The original screenshot is provided as one full-image tile.\n"
    elif rows == 1:
        layout = (
            f"The original screenshot is split into one horizontal row of {columns} vertical strips. "
            "Each strip spans the full screenshot height.\n"
        )
    elif columns == 1:
        layout = (
            f"The original screenshot is split into one vertical column of {rows} horizontal strips. "
            "Each strip spans the full screenshot width.\n"
        )
    else:
        layout = (
            f"The original screenshot is split into a regular grid with {rows} rows and {columns} columns. "
            "Each image is one grid cell.\n"
        )
    row_ranges = []
    for row in range(rows):
        first_image = row * columns + 1
        last_image = first_image + columns - 1
        if row == 0:
            label = " (top)"
        elif row == rows - 1:
            label = " (bottom)"
        else:
            label = ""
        row_ranges.append(f"Row {row + 1}{label}: images {first_image} to {last_image}.")
    layout_description = (
        "All numbered image tiles are crops from the same original screenshot.\n"
        f"{layout}"
        f"There are {count} image tiles. They are numbered from left to right, then top to bottom.\n"
        f"{'\n'.join(row_ranges)}"
    )
    return positive_prompt(
        instruction, layout_description, image_count=count, image_number_format="1",
        coordinate_max=coordinate_max,
        model=model, output_format=output_format,
    )


def append_cell_aspect_ratio(prompt, ratio):
    return (
        f"{prompt}\nAll image tiles have an approximate width-to-height ratio of "
        f"{ratio:.3f}:1."
    )
