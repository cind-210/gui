import os
import re
import math

import base64
from io import BytesIO
from PIL import Image

import openai
from openai import BadRequestError
from api_config import get_openai_config
from models.api_profiles import model_request_options
from models.gpt_prompts import SYSTEM_PROMPT, negative_prompt, positive_prompt
from models.gpt_response import parse_grounding_response, require_response_content

DEFAULT_MODEL_NAME = "gpt-5-2025-08-07"


def convert_pil_image_to_base64(image):
    buffered = BytesIO()
    image.save(buffered, format="PNG")
    return base64.b64encode(buffered.getvalue()).decode()


def positive_grounding_request(
    model, instruction, image, temperature=0.0, content_order="image-first",
    include_system=True, reasoning_effort="high", coordinate_max=1,
):
    prompt = positive_prompt(instruction, coordinate_max=coordinate_max, model=model)
    return grounding_request(
        model, prompt, [image], temperature=temperature, content_order=content_order,
        include_system=include_system, reasoning_effort=reasoning_effort,
    )


def grounding_request(
    model, prompt, images, temperature=0.0, content_order="image-first",
    include_system=True, reasoning_effort="high", *, add_vision_id=False, images_per_row=None,
    output_format="object",
):
    if add_vision_id and images_per_row is not None:
        raise ValueError("Row labels and per-image labels are mutually exclusive.")
    image_parts = [
        {"type": "image_url", "image_url": {
            "url": "data:image/png;base64," + (
                base64.b64encode(image).decode("ascii")
                if isinstance(image, bytes) else convert_pil_image_to_base64(image)
            )
        }}
        for image in images
    ]
    if add_vision_id or images_per_row is not None:
        labeled_parts = []
        for index, image_part in enumerate(image_parts):
            if add_vision_id:
                labeled_parts.append({"type": "text", "text": f"Picture {index + 1}:"})
            elif index % images_per_row == 0:
                labeled_parts.append({"type": "text", "text": str(index // images_per_row + 1)})
            labeled_parts.append(image_part)
        image_parts = labeled_parts
    prompt_part = {"type": "text", "text": prompt}
    user_content = [prompt_part, *image_parts] if content_order == "prompt-first" else [*image_parts, prompt_part]
    messages = []
    if include_system:
        messages.append({"role": "system", "content": [{"type": "text", "text": SYSTEM_PROMPT}]})
    messages.append({"role": "user", "content": user_content})
    request = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": 16384,
    }
    request.update(model_request_options(model, reasoning_effort))
    if output_format == "point-array":
        request.pop("response_format", None)
    return request


class GPT5Model:
    def __init__(self, model_name=None, scale_factor=1.0, coordinate_max=1):
        if not math.isfinite(scale_factor) or scale_factor < 1:
            raise ValueError("Scale factor must be finite and at least 1.")
        config = get_openai_config(DEFAULT_MODEL_NAME, explicit_model=model_name)
        self.client = openai.OpenAI(
            api_key=config.api_key,
            **({"base_url": config.base_url} if config.base_url else {}),
        )
        self.model_name = config.model
        self.scale_factor = scale_factor
        self.coordinate_max = coordinate_max
        self.override_generation_config = {"temperature": 0.0}

    def load_model(self):
        pass

    def set_generation_config(self, **kwargs):
        self.override_generation_config.update(kwargs)

    def ground_only_positive(self, instruction, image):
        if isinstance(image, str):
            image_path = image
            assert os.path.exists(image_path) and os.path.isfile(image_path), "Invalid input image path."
            image = Image.open(image_path).convert("RGB")
        assert isinstance(image, Image.Image), "Invalid input image."
        scale_factor = getattr(self, "scale_factor", 1.0)
        if scale_factor != 1:
            size = (
                round(image.width * scale_factor),
                round(image.height * scale_factor),
            )
            image = image.resize(size, Image.Resampling.LANCZOS)

        coordinate_max = getattr(self, "coordinate_max", 1)
        request = positive_grounding_request(
            self.model_name, instruction, image, self.override_generation_config["temperature"],
            coordinate_max=coordinate_max,
        )
        try:
            response = self.client.chat.completions.create(**request)
            response_text = require_response_content(response.choices[0].message.content)
        except BadRequestError as e:
            print("OpenAI BadRequestError:", e)
            return None

        # Extract bounding box
        # print("------")
        # print(grounding_prompt)
        print("------")
        print(response_text)
        # print("------")
        # Try getting groundings
        result_dict = parse_grounding_response(response_text, coordinate_max=coordinate_max)
        result_dict["raw_response"] = response_text
        return result_dict

    def ground_allow_negative(self, instruction, image=None):
        coordinate_max = getattr(self, "coordinate_max", 1)
        if isinstance(image, str):
            image_path = image
            assert os.path.exists(image_path) and os.path.isfile(image_path), "Invalid input image path."
            image = Image.open(image_path).convert("RGB")
        assert isinstance(image, Image.Image), "Invalid input image."

        base64_image = convert_pil_image_to_base64(image)

        try:
            response = self.client.chat.completions.create(
                model=self.model_name,
                messages=[
                    {
                        "role": "system",
                        "content": [{"type": "text", "text": SYSTEM_PROMPT}],
                    },
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "image_url",
                                "image_url": {
                                    "url": f"data:image/png;base64,{base64_image}",
                                },
                            },
                            {
                                "type": "text",
                                "text": negative_prompt(instruction, coordinate_max=coordinate_max),
                            },
                        ],
                    },
                ],
                temperature=self.override_generation_config["temperature"],
                max_tokens=2048,
            )
            response_text = require_response_content(response.choices[0].message.content)
        except BadRequestError as e:
            print("OpenAI BadRequestError:", e)
            return {"result": "failed"}

        # Extract bounding box
        # print("------")
        # print(grounding_prompt)
        print("------")
        print(response_text)
        # print("------")

        result_dict = parse_grounding_response(response_text, coordinate_max=coordinate_max)
        result_dict["raw_response"] = response_text
        return result_dict

    def ground_with_uncertainty(self, instruction, image=None):
        if isinstance(image, str):
            image_path = image
            assert os.path.exists(image_path) and os.path.isfile(image_path), "Invalid input image path."
            image = Image.open(image_path).convert("RGB")
        assert isinstance(image, Image.Image), "Invalid input image."

        base64_image = convert_pil_image_to_base64(image)

        try:
            response = self.client.chat.completions.create(
                model=self.model_name,
                messages=[
                    {
                        "role": "system",
                        "content": [{"type": "text", "text": "You are an expert in using electronic devices and interacting with graphic interfaces. You should not call any external tools."}],
                    },
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "image_url",
                                "image_url": {
                                    "url": f"data:image/png;base64,{base64_image}",
                                },
                            },
                            {
                                "type": "text",
                                "text": "You are asked to find the bounding box of an UI element in the given screenshot corresponding to a given instruction.\n"
                                "- If such element does not exist in the screenshot, output only the text 'Target not existent'."
                                "- If you are sure such element exists and you are confident in finding it, output your result in the format of [[x0,y0,x1,y1]], with x and y ranging from 0 to 1. \n"
                                "Please find out the bounding box of the UI element corresponding to the following instruction: \n"
                                "The instruction is:\n"
                                f"{instruction}\n",
                            },
                        ],
                    },
                ],
                temperature=self.override_generation_config["temperature"],
                max_tokens=2048,
            )
            response_text = response.choices[0].message.content
        except BadRequestError as e:
            print("OpenAI BadRequestError:", e)
            return {"result": "failed"}

        # Extract bounding box
        # print("------")
        # print(grounding_prompt)
        print("------")
        print(response_text)
        # print("------")

        if "not found" in response_text.lower():
            return {"result": "negative", "bbox": None, "point": None, "raw_response": response_text}

        # Try getting groundings
        bbox = extract_first_bounding_box(response_text)
        click_point = extract_first_point(response_text)

        if not click_point and bbox:
            click_point = [(bbox[0] + bbox[2]) / 2, (bbox[1] + bbox[3]) / 2]

        result_dict = {"result": "positive", "bbox": bbox, "point": click_point, "raw_response": response_text}

        return result_dict


def extract_first_bounding_box(text):
    # Regular expression pattern to match the first bounding box in the format [[x0,y0,x1,y1]]
    # This captures the entire float value using \d for digits and optional decimal points
    pattern = r"\[\[(\d+\.\d+|\d+),(\d+\.\d+|\d+),(\d+\.\d+|\d+),(\d+\.\d+|\d+)\]\]"

    # Search for the first match in the text
    match = re.search(pattern, text, re.DOTALL)

    if match:
        # Capture the bounding box coordinates as floats
        bbox = [float(match.group(1)), float(match.group(2)), float(match.group(3)), float(match.group(4))]
        return bbox
    return None


def extract_first_point(text):
    # Regular expression pattern to match the first point in the format [[x0,y0]]
    # This captures the entire float value using \d for digits and optional decimal points
    pattern = r"\[\[(\d+\.\d+|\d+),(\d+\.\d+|\d+)\]\]"

    # Search for the first match in the text
    match = re.search(pattern, text, re.DOTALL)

    if match:
        point = [float(match.group(1)), float(match.group(2))]
        return point

    return None
