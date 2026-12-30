"""Response parsing for OpenAI-compatible GUI grounding models."""

import json
import math
import numbers


TOKEN_USAGE_FIELDS = ("prompt_tokens", "completion_tokens", "total_tokens")


class EmptyResponseError(ValueError):
    def __init__(self, message, usage):
        super().__init__(message)
        self.usage = usage


def require_response_content(response_text):
    if not isinstance(response_text, str) or not response_text.strip():
        raise ValueError("Model API returned an empty response.")
    return response_text


def read_completion(response):
    api_usage = getattr(response, "usage", None)
    usage = {field: getattr(api_usage, field, None) for field in TOKEN_USAGE_FIELDS}
    if not all(isinstance(value, int) for value in usage.values()):
        usage = None

    content = response.choices[0].message.content if response.choices else None
    try:
        return require_response_content(content), usage
    except ValueError as error:
        raise EmptyResponseError(str(error), usage) from error


def _parse_coordinate(value, coordinate_max):
    if isinstance(value, str):
        try:
            value = float(value)
        except ValueError:
            return None
    if isinstance(value, numbers.Real) and not isinstance(value, bool) and 0 <= value <= coordinate_max:
        return float(value)
    return None


def _parse_tile_number(value):
    if isinstance(value, str):
        try:
            value = int(value)
        except ValueError:
            return None
    return value if type(value) is int else None


def _read_payload(response_text, output_format, tile_count=None):
    if not isinstance(response_text, str) or not response_text.strip():
        return None
    if output_format == "point-array":
        response_text = response_text.strip()
        if response_text.startswith("(") and response_text.endswith(")"):
            response_text = f"[{response_text[1:-1]}]"
        elif not response_text.startswith("["):
            response_text = f"[{response_text}]"
    try:
        payload = json.loads(response_text)
    except json.JSONDecodeError:
        return None

    if output_format == "point-array":
        fields = ("image", "x", "y") if tile_count and tile_count > 1 else ("x", "y")
        if not isinstance(payload, list) or len(payload) != len(fields):
            return None
        point = dict(zip(fields, payload))
        if tile_count == 1:
            point["image"] = 1
        return point
    return payload if isinstance(payload, dict) else None


def parse_grounding_response(response_text, *, coordinate_max=1, output_format="object"):
    payload = _read_payload(response_text, output_format)
    if payload is None:
        return {"result": "wrong_format", "bbox": None, "point": None}
    if payload.get("result") == "target_not_found":
        return {"result": "target_not_found", "bbox": None, "point": None}
    if payload.get("result") == "negative":
        return {"result": "negative", "bbox": None, "point": None}

    x = _parse_coordinate(payload.get("x"), coordinate_max)
    y = _parse_coordinate(payload.get("y"), coordinate_max)
    if x is not None and y is not None:
        return {
            "result": "positive", "bbox": None,
            "point": [x / coordinate_max, y / coordinate_max],
        }
    return {"result": "wrong_format", "bbox": None, "point": None}


def parse_four_grid_response(response_text, quadrant_sizes, *, coordinate_max=1, output_format="object"):
    width, height, left, top = quadrant_sizes
    bounds = ((0, 0, left, top), (left, 0, width, top), (0, top, left, height), (left, top, width, height))
    return parse_grid_response(
        response_text, (width, height, bounds), coordinate_max=coordinate_max, output_format=output_format,
    )


def parse_grid_response(
    response_text, grid_sizes, *, coordinate_max=1, output_format="object",
):
    tile_count = len(grid_sizes[2]) if output_format == "point-array" else None
    payload = _read_payload(response_text, output_format, tile_count=tile_count)
    if payload is None:
        return {"result": "wrong_format", "bbox": None, "point": None}
    if payload.get("result") == "target_not_found":
        return {"result": "target_not_found", "bbox": None, "point": None}
    image_number = _parse_tile_number(payload.get("image"))
    x = _parse_coordinate(payload.get("x"), coordinate_max)
    y = _parse_coordinate(payload.get("y"), coordinate_max)
    full_width, full_height, bounds = grid_sizes[:3]
    if (
        image_number is not None
        and 1 <= image_number <= len(bounds)
        and x is not None
        and y is not None
    ):
        left, top, right, bottom = bounds[image_number - 1]
        pixel_x = left + math.floor(x / coordinate_max * (right - left - 1) + 0.5)
        pixel_y = top + math.floor(y / coordinate_max * (bottom - top - 1) + 0.5)
        return {
            "result": "positive",
            "bbox": None,
            "point": [pixel_x / full_width, pixel_y / full_height],
        }
    return {"result": "wrong_format", "bbox": None, "point": None}
