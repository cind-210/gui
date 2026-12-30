import json
import unittest
from PIL import Image

from models.gpt_prompts import four_grid_prompt, grid_prompt, negative_prompt, positive_prompt
from models.gpt5 import positive_grounding_request
from models.gpt_response import (
    parse_four_grid_response,
    parse_grounding_response,
    parse_grid_response,
    require_response_content,
)


class GptResponseTests(unittest.TestCase):
    def test_point_sequence_accepts_three_delimiter_styles(self):
        for template in ("({})", "[{}]", "{}"):
            with self.subTest(template=template):
                point = parse_grounding_response(
                    template.format(" 3, 7 "), coordinate_max=10, output_format="point-array",
                )
                self.assertEqual(point["point"], [0.3, 0.7])
                tiled = parse_four_grid_response(
                    template.format("2, 0, 10"), (100, 80, 50, 40),
                    coordinate_max=10, output_format="point-array",
                )
                self.assertEqual(tiled["point"], [0.5, 39 / 80])

    def test_point_sequence_rejects_wrong_shape_values_and_image_number(self):
        invalid = ('{"x": 1, "y": 1}', '[1]', '(1, 2, 3)', '[true, 1]', '1, 11', '(1, 2]', 'point (1, 2)')
        for response in invalid:
            with self.subTest(response=response):
                point = parse_grounding_response(response, coordinate_max=10, output_format="point-array")
                self.assertEqual(point["result"], "wrong_format")
        for response in ('[1, 1]', '(0, 1, 1)', '5, 1, 1', '(1.5, 1, 1)'):
            with self.subTest(response=response):
                point = parse_four_grid_response(response, (100, 80, 50, 40), output_format="point-array")
                self.assertEqual(point["result"], "wrong_format")
        self.assertEqual(parse_grounding_response('[1, 1]')["result"], "wrong_format")

    def test_qwen_json_example_matches_coordinate_range_and_output_fields(self):
        model = "Qwen/Qwen3-VL-8B-Instruct"
        cases = (
            (1, {}, {"x": 0.375, "y": 0.62}),
            (10, {"image_count": 2}, {"image": 1, "x": 3.75, "y": 6.2}),
            (1000, {"image_count": 4}, {"image": 1, "x": 375, "y": 620}),
        )
        for coordinate_max, layout, expected in cases:
            with self.subTest(coordinate_max=coordinate_max):
                prompt = positive_prompt("click Save", coordinate_max=coordinate_max, model=model, **layout)
                example = prompt.split("Format example: ", 1)[1].splitlines()[0]
                self.assertEqual(example, json.dumps(expected))
                self.assertIn("Do not quote the coordinate values", prompt)
                self.assertNotIn('"x": number', prompt)

    def test_qwen_request_uses_json_mode_and_qwen_specific_format_prompt(self):
        request = positive_grounding_request(
            "Qwen/Qwen3-VL-32B-Instruct", "click Save", Image.new("RGB", (10, 10)),
        )

        self.assertEqual(request["response_format"], {"type": "json_object"})
        self.assertNotIn("reasoning_effort", request)
        prompt = request["messages"][-1]["content"][-1]["text"]
        self.assertIn("Do not put x and y in an array", prompt)

    def test_qwen_38_27b_uses_json_mode_and_reasoning_effort(self):
        request = positive_grounding_request(
            "Qwen/Qwen3.8-27B", "click Save", Image.new("RGB", (10, 10)),
        )

        self.assertEqual(request["response_format"], {"type": "json_object"})
        self.assertEqual(request["reasoning_effort"], "high")
        self.assertNotIn("thinking_budget", request)
        prompt = request["messages"][-1]["content"][-1]["text"]
        self.assertIn("Do not put x and y in an array", prompt)

    def test_deepseek_request_keeps_its_request_style_without_json_mode(self):
        request = positive_grounding_request(
            "deepseek-ai/DeepSeek-V4.1-Flash", "click Save", Image.new("RGB", (10, 10)),
        )

        self.assertEqual(request["reasoning_effort"], "high")
        self.assertNotIn("response_format", request)
        prompt = request["messages"][-1]["content"][-1]["text"]
        self.assertNotIn("Do not put x and y in an array", prompt)

    def test_parses_normalized_json_click_point(self):
        response = parse_grounding_response('{"x": 0.25, "y": 0.75}')

        self.assertEqual(response, {"result": "positive", "bbox": None, "point": [0.25, 0.75]})

    def test_parses_zero_to_ten_click_point(self):
        response = parse_grounding_response('{"x": 2.5, "y": 7.5}', coordinate_max=10)

        self.assertEqual(response, {"result": "positive", "bbox": None, "point": [0.25, 0.75]})

    def test_parses_string_coordinates_for_direct_and_tiles(self):
        click = parse_grounding_response('{"x": "747", "y": "547"}', coordinate_max=1000)
        self.assertEqual(click["point"], [0.747, 0.547])


        grid = parse_four_grid_response(
            '{"image": 4, "x": "1000", "y": "0"}', (100, 50, 50, 25), coordinate_max=1000,
        )
        self.assertEqual(grid["point"], [0.99, 0.5])

    def test_rejects_invalid_string_coordinates(self):
        for value in ("", " ", "left", "NaN", "Infinity", "-0.1", "1001", True):
            with self.subTest(value=value):
                payload = json.dumps({"x": value, "y": "547"})
                self.assertEqual(parse_grounding_response(payload, coordinate_max=1000)["result"], "wrong_format")

    def test_zero_to_thousand_coordinates_map_into_selected_tile(self):
        response = parse_four_grid_response(
            '{"image": 4, "x": 1000, "y": 0}', (100, 50, 50, 25), coordinate_max=1000,
        )
        self.assertEqual(response["point"], [0.99, 0.5])
        response = parse_grounding_response('{"x": 1001, "y": 750}', coordinate_max=1000)
        self.assertEqual(response["result"], "wrong_format")

    def test_parses_json_negative_result(self):
        response = parse_grounding_response('{"result": "negative"}')

        self.assertEqual(response, {"result": "negative", "bbox": None, "point": None})

    def test_parses_target_not_found_as_its_own_result(self):
        response = parse_grounding_response('{"result": "target_not_found"}')

        self.assertEqual(response, {"result": "target_not_found", "bbox": None, "point": None})

    def test_grid_response_maps_zero_to_ten_coordinates(self):
        response = parse_grid_response(
            '{"image": 2, "x": 0, "y": 5}', (101, 51, ((0, 0, 51, 26), (51, 0, 101, 26))),
            coordinate_max=10,
        )

        self.assertEqual(response["point"], [51 / 101, 13 / 51])

    def test_grid_response_accepts_string_image_number(self):
        response = parse_four_grid_response(
            '{"image": "4", "x": "1000", "y": "0"}', (100, 50, 50, 25), coordinate_max=1000,
        )

        self.assertEqual(response["point"], [0.99, 0.5])

    def test_grid_response_rejects_non_integer_string_image_number(self):
        for image_number in ("2.0", "last", "5"):
            with self.subTest(image_number=image_number):
                response = parse_four_grid_response(
                    json.dumps({"image": image_number, "x": 0.5, "y": 0.5}), (100, 50, 50, 25),
                )
                self.assertEqual(response["result"], "wrong_format")

    def test_rejects_explanations_and_out_of_range_coordinates(self):
        for value in (
            'Here is the answer: {"x": 0.25, "y": 0.75}',
            '{"x": 2, "y": 0.75}',
            '',
        ):
            with self.subTest(value=value):
                self.assertEqual(parse_grounding_response(value)["result"], "wrong_format")

    def test_empty_api_content_raises_an_error_for_retry(self):
        for value in (None, "", "   "):
            with self.subTest(value=value):
                with self.assertRaisesRegex(ValueError, "empty response"):
                    require_response_content(value)

    def test_prompts_require_only_json_click_points(self):
        positive = positive_prompt("click Save")
        four_grid = four_grid_prompt("click Save")
        negative = negative_prompt("click Save")

        self.assertIn('exactly one JSON object and nothing else', positive)
        self.assertIn('{"x": number, "y": number}', positive)
        for prompt in (positive, four_grid):
            self.assertNotIn("target_not_found", prompt)
        self.assertIn('{"result": "negative"}', negative)
        self.assertIn("top-left", four_grid)
        self.assertIn("top-right", four_grid)
        self.assertIn("bottom-left", four_grid)
        self.assertIn("bottom-right", four_grid)
        self.assertIn('(1, 1)', four_grid)

    def test_positive_prompt_is_shared_by_all_split_layouts(self):
        prompts = (
            positive_prompt("click Save"),
            four_grid_prompt("click Save"),
            grid_prompt("click Save", rows=4, columns=4),
        )
        for prompt in prompts:
            self.assertIn("Choose a point inside the target UI element, preferably near its center.", prompt)
            self.assertIn("x increases from left to right", prompt)
            self.assertIn("y increases from top to bottom", prompt)
            self.assertIn("Return exactly one JSON object and nothing else.", prompt)
        self.assertIn("using an image number from 1 to 4", prompts[1])
        self.assertIn('Return {"image": 1, "x": number, "y": number}', prompts[2])

    def test_positive_prompt_can_request_zero_to_ten_coordinates(self):
        prompt = positive_prompt("click Save", coordinate_max=10)

        self.assertIn("normalized coordinates from 0 to 10", prompt)
        self.assertIn("decimal numbers between 0 and 10", prompt)

    def test_four_grid_response_maps_all_four_quadrants(self):
        sizes = (101, 51, 51, 26)
        responses = [
            '{"image": 1, "x": 1, "y": 1}',
            '{"image": 2, "x": 0, "y": 1}',
            '{"image": 3, "x": 1, "y": 0}',
            '{"image": 4, "x": 0, "y": 0}',
        ]

        points = [parse_four_grid_response(value, sizes)["point"] for value in responses]

        self.assertEqual(points, [[50 / 101, 25 / 51], [51 / 101, 25 / 51], [50 / 101, 26 / 51], [51 / 101, 26 / 51]])

    def test_four_grid_response_rejects_invalid_quadrant(self):
        response = parse_four_grid_response('{"image": 5, "x": 0.5, "y": 0.5}', (100, 50, 50, 25))

        self.assertEqual(response["result"], "wrong_format")
