import json
import os
import sys
import tempfile
import types
import unittest
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import run_and_score


class TokenLimitTests(unittest.TestCase):
    def test_image_label_options_are_mutually_exclusive(self):
        from argparse import ArgumentError, ArgumentParser
        from grounding_experiment import add_experiment_arguments

        parser = ArgumentParser(exit_on_error=False)
        add_experiment_arguments(parser, default_method="direct")
        self.assertFalse(parser.parse_args([]).add_row_id)
        with self.assertRaisesRegex(ArgumentError, r"--add-row-id.*--add-vision-id"):
            parser.parse_args(["--add-vision-id", "--add-row-id"])

    def test_online_and_batch_requests_match_for_all_strategies_with_scale_and_prompt_options(self):
        import base64
        import io
        from PIL import Image
        from grounding_experiment import GRID_SHAPES, METHODS, experiment_tile_options
        from siliconflow_batch import prepare_direct, prepare_tiles, request_row, parse_row, tile_cache_dir

        model = "deepseek-ai/DeepSeek-V4.1-Flash"
        with tempfile.TemporaryDirectory() as temporary_directory:
            dataset = Path(temporary_directory)
            image_path = dataset / "images" / "screen.png"
            image_path.parent.mkdir()
            Image.new("RGB", (101, 81), (20, 30, 40)).save(image_path)
            sample = {
                "img_filename": image_path.name, "image_path": str(image_path), "task_key": "screen",
                "gt_type": "positive", "prompt_to_evaluate": "click target",
            }
            for method in ("direct", *METHODS):
                with self.subTest(method=method):
                    argv = [
                        "run_and_score.py", "--model_type", "gpt5", "--model", model,
                        "--method", method, "--scale-factor", "2", "--content-order", "prompt-first",
                        "--request-style", "c525130", "--coordinate-range", "0-1000",
                        "--include-cell-aspect-ratio", "--add-vision-id",
                    ]
                    with patch.object(sys, "argv", [*argv, "--output-format", "object"]):
                        args = run_and_score.parse_args()
                    options = experiment_tile_options(args)
                    payload = {"x": "500", "y": "500"}
                    if method != "direct":
                        payload["image"] = "1"
                    text = json.dumps(payload)
                    with patch("models.gpt5.openai.OpenAI") as client, \
                         patch.object(run_and_score, "configure_model_timeout"):
                        create = client.return_value.chat.completions.create
                        create.return_value.choices = [SimpleNamespace(message=SimpleNamespace(content=text))]
                        online = run_and_score.BuiltinMethodAdapter(args, 300).predict(sample, 300)
                    if method == "direct":
                        manifest = prepare_direct(dataset, [sample], scale_factor=2)
                    else:
                        manifest = prepare_tiles(dataset, [sample], method, **options)
                    entry = manifest[image_path.name]
                    row = request_row(
                        sample, entry, dataset, method, model, args.content_order, args.request_style,
                        coordinate_max=1000, include_cell_aspect_ratio=True, add_vision_id=True, **options,
                    )
                    body = row["body"]
                    online_body = create.call_args.kwargs.copy()
                    online_body.update(online_body.pop("extra_body"))
                    self.assertEqual(body["thinking_budget"], 16384)
                    self.assertEqual(online_body, body)
                    self.assertEqual([message["role"] for message in body["messages"]], ["user"])
                    content = body["messages"][0]["content"]
                    self.assertIn("width-to-height ratio", content[0]["text"])
                    self.assertIn("from 0 to 1000", content[0]["text"])
                    default_row = request_row(
                        sample, entry, dataset, method, model, "image-first", args.request_style,
                        coordinate_max=1000, include_cell_aspect_ratio=True, **options,
                    )
                    default_content = default_row["body"]["messages"][0]["content"]
                    images, prompt = default_content[:-1], default_content[-1]
                    self.assertEqual(len(images), len(entry[method]))
                    self.assertTrue(all(part["type"] == "image_url" for part in images))
                    labeled_images = []
                    for index, image in enumerate(images, 1):
                        labeled_images.extend(({"type": "text", "text": f"Picture {index}:"}, image))
                    self.assertEqual(content, [prompt, *labeled_images])
                    image_first_row = request_row(
                        sample, entry, dataset, method, model, "image-first", args.request_style,
                        coordinate_max=1000, include_cell_aspect_ratio=True, add_vision_id=True, **options,
                    )
                    self.assertEqual(
                        image_first_row["body"]["messages"][0]["content"], [*labeled_images, prompt]
                    )
                    reply = {"response": {"body": {"choices": [{"message": {"content": text}}]}}}
                    self.assertEqual(parse_row(reply, entry, method, coordinate_max=1000), online)
                    self.assertEqual(online["result"], "positive")

                    with patch.object(sys, "argv", [*argv, "--thinking-budget", "1024"]):
                        array_args = run_and_score.parse_args()
                    values = ["500", "500"] if len(images) == 1 else ["1", "500", "500"]
                    array_text = f"({','.join(values)})"
                    with patch("models.gpt5.openai.OpenAI") as client, \
                         patch.object(run_and_score, "configure_model_timeout"):
                        create = client.return_value.chat.completions.create
                        create.return_value.choices = [SimpleNamespace(message=SimpleNamespace(content=array_text))]
                        array_online = run_and_score.BuiltinMethodAdapter(array_args, 300).predict(sample, 300)
                    array_body = request_row(
                        sample, entry, dataset, method, model, args.content_order, args.request_style,
                        coordinate_max=1000, include_cell_aspect_ratio=True, add_vision_id=True,
                        output_format="point-array", thinking_budget=1024, **options,
                    )["body"]
                    online_body = create.call_args.kwargs.copy()
                    online_body.update(online_body.pop("extra_body"))
                    self.assertEqual(array_body["thinking_budget"], 1024)
                    self.assertEqual(online_body, array_body)
                    array_content = array_body["messages"][0]["content"]
                    self.assertEqual(array_content[1:], labeled_images)
                    example = "(375,620)" if len(images) == 1 else "(1,375,620)"
                    self.assertIn(f"Format example: {example}", array_content[0]["text"])
                    reply["response"]["body"]["choices"][0]["message"]["content"] = array_text
                    self.assertEqual(
                        parse_row(reply, entry, method, coordinate_max=1000, output_format="point-array"),
                        array_online,
                    )
                    self.assertEqual(array_online, {**online, "raw_response": array_text})

                    row_argv = ["--add-row-id" if arg == "--add-vision-id" else arg for arg in argv]
                    with patch.object(sys, "argv", row_argv):
                        row_args = run_and_score.parse_args()
                    with patch("models.gpt5.openai.OpenAI") as client, \
                         patch.object(run_and_score, "configure_model_timeout"):
                        create = client.return_value.chat.completions.create
                        create.return_value.choices = [SimpleNamespace(message=SimpleNamespace(content=array_text))]
                        row_online = run_and_score.BuiltinMethodAdapter(row_args, 300).predict(sample, 300)
                    row_request_options = {
                        "coordinate_max": 1000, "include_cell_aspect_ratio": True,
                        "add_row_id": True, "output_format": "point-array", **options,
                    }
                    row_body = request_row(
                        sample, entry, dataset, method, model, "prompt-first", args.request_style,
                        **row_request_options,
                    )["body"]
                    online_body = create.call_args.kwargs.copy()
                    online_body.update(online_body.pop("extra_body"))
                    self.assertEqual(online_body, row_body)
                    self.assertEqual(row_online, array_online)
                    columns = GRID_SHAPES.get(method, (1, 1))[1]
                    row_labeled_images = []
                    for start in range(0, len(images), columns):
                        row_labeled_images.append({"type": "text", "text": str(start // columns + 1)})
                        row_labeled_images.extend(images[start:start + columns])
                    row_prompt, *row_parts = row_body["messages"][-1]["content"]
                    self.assertEqual(row_parts, row_labeled_images)
                    self.assertTrue(row_prompt["text"].startswith(array_content[0]["text"]))
                    self.assertIn("row number", row_prompt["text"])
                    self.assertNotIn("row number", array_content[0]["text"])
                    image_first_body = request_row(
                        sample, entry, dataset, method, model, "image-first", args.request_style,
                        **row_request_options,
                    )["body"]
                    self.assertEqual(image_first_body["messages"][-1]["content"], [*row_labeled_images, row_prompt])

                    if method in ("direct", "four_grid"):
                        encoded = images[0]["image_url"]["url"].split(",", 1)[1]
                        with Image.open(io.BytesIO(base64.b64decode(encoded))) as tile:
                            self.assertEqual(tile.size, (202, 162) if method == "direct" else (101, 81))
                        self.assertNotEqual(
                            tile_cache_dir(method, scale_factor=1), tile_cache_dir(method, scale_factor=2)
                        )
                    if method == "four_grid":
                        self.assertEqual(online["point"], [50 / 202, 40 / 162])

    def test_only_release_methods_are_available(self):
        model_args = ["run_and_score.py", "--model_type", "gpt5", "--model", "Qwen/Qwen3-VL-8B-Instruct"]
        for method in ("direct", "four_grid", "sixteen_grid"):
            with self.subTest(method=method), patch.object(sys, "argv", [*model_args, "--method", method]):
                self.assertEqual(run_and_score.parse_args().method, method)
        with patch.object(sys, "argv", [*model_args, "--method", "adaptive_grid"]), \
             patch("sys.stderr"), self.assertRaises(SystemExit):
            run_and_score.parse_args()

    def test_qwen_8b_online_coordinate_range_updates_request_and_parsing(self):
        from PIL import Image
        from models.gpt5 import GPT5Model

        argv = ["run_and_score.py", "--model_type", "gpt5", "--model",
                "Qwen/Qwen3-VL-8B-Instruct", "--coordinate-range", "0-1000"]
        with patch.object(sys, "argv", argv), patch("models.gpt5.openai.OpenAI") as client:
            args = run_and_score.parse_args()
            model = GPT5Model(args.model_name_or_path, coordinate_max=1000)
            create = client.return_value.chat.completions.create
            create.return_value.choices = [SimpleNamespace(
                message=SimpleNamespace(content='{"x": 250, "y": 750}'),
            )]
            result = model.ground_only_positive("click Save", Image.new("RGB", (20, 10)))

        request = create.call_args.kwargs
        self.assertEqual(request["model"], "Qwen/Qwen3-VL-8B-Instruct")
        self.assertEqual(request["response_format"], {"type": "json_object"})
        self.assertNotIn("reasoning_effort", request)
        self.assertIn("normalized coordinates from 0 to 1000", request["messages"][-1]["content"][-1]["text"])
        self.assertEqual(result["point"], [0.25, 0.75])

    def test_gpt5_scale_factor_resizes_direct_request_image(self):
        import base64
        import io
        from PIL import Image
        from models.gpt5 import GPT5Model

        with tempfile.TemporaryDirectory() as temp_dir:
            image_path = Path(temp_dir) / "screen.png"
            Image.new("RGB", (1001, 841), (20, 30, 40)).save(image_path)
            args = SimpleNamespace(
                model_type="gpt5", model_name_or_path="Qwen/Qwen3-VL-32B-Instruct",
                scale_factor=1.5,
            )
            with patch("models.gpt5.openai.OpenAI") as client_factory:
                model = GPT5Model(args.model_name_or_path, scale_factor=args.scale_factor)
                create = client_factory.return_value.chat.completions.create
                create.return_value.usage = SimpleNamespace(
                    prompt_tokens=12, completion_tokens=5, total_tokens=17,
                )
                create.return_value.choices = [SimpleNamespace(
                    message=SimpleNamespace(content='{"x": 0.25, "y": 0.75}')
                )]
                result = model.ground_only_positive("click target", str(image_path))

            content = create.call_args.kwargs["messages"][-1]["content"]
            image_url = next(part["image_url"]["url"] for part in content if part["type"] == "image_url")
            encoded = image_url.split(",", 1)[1]
            with Image.open(io.BytesIO(base64.b64decode(encoded))) as scaled:
                self.assertEqual(scaled.size, (1502, 1262))
            self.assertEqual(result["point"], [0.25, 0.75])

    def test_scale_factor_cli_requires_an_online_api_adapter(self):
        with patch.object(sys, "argv", [
            "run_and_score.py", "--model_type", "gpt5", "--model", "Qwen/Qwen3-VL-32B-Instruct",
            "--scale-factor", "1.5",
        ]):
            args = run_and_score.parse_args()
        self.assertEqual(args.scale_factor, 1.5)

        with patch.object(sys, "argv", ["run_and_score.py", "--model_type", "gpt5"]), \
             self.assertRaises(SystemExit):
            run_and_score.parse_args()

        with patch.object(sys, "argv", [
            "run_and_score.py", "--model_type", "gpt4o", "--scale-factor", "1.5",
        ]), self.assertRaises(SystemExit):
            run_and_score.parse_args()

    def test_qwen_thinking_uses_budget_in_sdk_extra_body(self):
        from PIL import Image

        argv = ["run_and_score.py", "--model_type", "gpt5", "--model", "Qwen/Qwen3-VL-8B-Thinking"]
        with tempfile.TemporaryDirectory() as temp_dir:
            image_path = Path(temp_dir) / "screen.png"
            Image.new("RGB", (20, 10)).save(image_path)
            sample = {"image_path": str(image_path), "prompt_to_evaluate": "click Save", "gt_type": "positive"}
            with patch.object(sys, "argv", argv), patch("models.gpt5.openai.OpenAI") as client, \
                 patch.object(run_and_score, "configure_model_timeout"):
                create = client.return_value.chat.completions.create
                create.return_value.choices = [SimpleNamespace(message=SimpleNamespace(content="(0.2,0.3)"))]
                args = run_and_score.parse_args()
                run_and_score.BuiltinMethodAdapter(args, 600).predict(sample, 600)
            request = create.call_args.kwargs
            self.assertEqual(request["extra_body"], {"thinking_budget": 16384})
            self.assertEqual(request["max_tokens"], 16384)
            self.assertNotIn("thinking_budget", request)

        for invalid in ("127", "32769", "2.5"):
            with self.subTest(invalid=invalid), patch.object(sys, "argv", [*argv, "--thinking-budget", invalid]), \
                 patch("sys.stderr"), self.assertRaises(SystemExit):
                run_and_score.parse_args()


class RetryTests(unittest.TestCase):
    def test_retries_failures_and_records_each_attempt(self):
        calls = []

        def predict(sample, timeout_seconds):
            calls.append(timeout_seconds)
            if len(calls) < 3:
                raise TimeoutError("request timed out")
            return {"point": [0.5, 0.5], "result": "positive"}

        result = run_and_score.run_with_retries(
            predict,
            {"id": "sample"},
            max_retries=3,
        )

        self.assertEqual(calls, [300, 300, 300])
        self.assertEqual(result["status"], "success")
        self.assertEqual(len(result["attempts"]), 3)
        self.assertEqual([item["status"] for item in result["attempts"]], ["timeout", "timeout", "success"])

    def test_stops_after_three_retries_and_returns_failure(self):
        result = run_and_score.run_with_retries(
            lambda sample, timeout_seconds: (_ for _ in ()).throw(RuntimeError("unavailable")),
            {"id": "sample"},
            timeout_seconds=120,
            max_retries=3,
        )

        self.assertEqual(result["status"], "failed")
        self.assertEqual(len(result["attempts"]), 4)
        self.assertEqual(result["attempts"][-1]["error"], "RuntimeError: unavailable")

    def test_openai_timeout_errors_are_recorded_as_timeouts(self):
        class APITimeoutError(Exception):
            pass

        result = run_and_score.run_with_retries(
            lambda sample, timeout_seconds: (_ for _ in ()).throw(APITimeoutError("slow API")),
            {"id": "sample"},
            max_retries=0,
        )

        self.assertEqual(result["attempts"][0]["status"], "timeout")


class OutputTests(unittest.TestCase):
    def test_relative_image_directory_supports_visualizing_from_another_directory(self):
        from eval_screenspot_pro import INSTRUCTION_STYLES
        from PIL import Image
        from visualize_errors import OUTPUT_DIRECTORY_NAME

        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            launch_dir = root / "project"
            run_dir = launch_dir / "results"
            run_dir.mkdir(parents=True)
            image = root / "images" / "editor" / "screen.png"
            image.parent.mkdir(parents=True)
            Image.new("RGB", (40, 40)).save(image)
            annotations = root / "annotations"
            annotations.mkdir()
            (annotations / "editor.json").write_text(json.dumps([{
                "id": 1, "img_filename": "editor/screen.png", "img_size": [40, 40],
                "instruction": "click save", "instruction_cn": "Save", "bbox": [10, 10, 20, 20],
                "application": "editor", "platform": "desktop", "ui_type": "icon", "group": "test",
            }]), encoding="utf-8")
            args = SimpleNamespace(
                screenspot_imgs="../images", screenspot_test="../annotations", task="all",
                inst_style=INSTRUCTION_STYLES[0], language="en", gt_type="positive",
            )

            original_directory = Path.cwd()
            try:
                os.chdir(launch_dir)
                sample, = run_and_score.build_tasks(args)
                self.assertEqual(Path(sample["image_path"]), image.resolve())
                report = run_and_score.score_records([{
                    "sample": sample, "status": "success",
                    "response": {"result": "positive", "point": [0.75, 0.75]},
                    "attempt_count": 1, "usage": None,
                }])
                os.chdir(run_dir)
                run_and_score.save_scores_and_visualize(run_dir, report)
                self.assertTrue((run_dir / OUTPUT_DIRECTORY_NAME / "screen_1.png").is_file())
            finally:
                os.chdir(original_directory)

    def test_score_save_always_creates_default_error_visualizations(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            run_dir = Path(temp_dir)
            report = {"details": []}
            with patch("visualize_errors.create_error_visualizations") as visualize:
                run_and_score.save_scores_and_visualize(run_dir, report)

            self.assertEqual(json.loads((run_dir / "scores.json").read_text(encoding="utf-8")), report)
            visualize.assert_called_once_with(run_dir, sample_count=10)

    def test_score_only_path_uses_automatic_error_visualizations(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            predictions = Path(temp_dir) / "predictions.jsonl"
            predictions.write_text("{}\n", encoding="utf-8")
            report = {"details": []}
            args = SimpleNamespace(score_only=str(predictions))
            with patch.object(run_and_score, "score_records", return_value=report), \
                 patch("visualize_errors.create_error_visualizations") as visualize:
                run_and_score.main(args)

            visualize.assert_called_once_with(predictions.parent, sample_count=10)

    def test_result_directory_uses_command_line_model_name(self):
        args = SimpleNamespace(
            model_type="gpt5", model_name_or_path="Qwen/Qwen3-VL-32B-Instruct",
        )
        with patch.dict(
            os.environ,
            {"DEEPSEEK_MODEL": "deepseek-flash", "DEEPSEEK_API_KEY": "key", "DEEPSEEK_API_URL": "https://api.deepseek.com/chat/completions"},
            clear=True,
        ):
            self.assertEqual(run_and_score.resolve_model_name(args), "Qwen/Qwen3-VL-32B-Instruct")

    def test_default_worker_count_is_5_and_can_be_overridden(self):
        with patch.object(sys, "argv", ["run_and_score.py"]):
            args = run_and_score.parse_args()
        self.assertEqual(args.workers, 5)
        with patch.object(sys, "argv", ["run_and_score.py", "--workers", "12"]):
            self.assertEqual(run_and_score.parse_args().workers, 12)

    def test_cli_timeout_defaults_to_300_seconds_and_can_be_overridden(self):
        with patch.object(sys, "argv", ["run_and_score.py"]):
            self.assertEqual(run_and_score.parse_args().timeout_seconds, 300)
        with patch.object(sys, "argv", ["run_and_score.py", "--timeout_seconds", "120"]):
            self.assertEqual(run_and_score.parse_args().timeout_seconds, 120)

    def test_run_directory_uses_date_dataset_method_and_minute_timestamp(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            timestamp = datetime(2026, 12, 22, 14, 37, 59)
            path = run_and_score.create_run_directory(
                temp_dir, "deepseek-flash", "split", "10", timestamp
            )

        self.assertEqual(path.name, "deepseek-flash_split_20261222_1437")
        self.assertEqual(path.parent.name, "10")
        self.assertEqual(path.parent.parent.name, "261222")

    def test_dataset_bucket_resolves_pro_sized_dataset_names(self):
        self.assertEqual(run_and_score.dataset_bucket("C:/data/ScreenSpot-Pro-10/annotations"), "10")
        self.assertEqual(run_and_score.dataset_bucket("C:/data/ScreenSpot-Pro-100"), "100")
        self.assertEqual(run_and_score.dataset_bucket("C:/data/ScreenSpot-Pro"), "all")
        self.assertEqual(run_and_score.dataset_bucket("C:/data/ScreenSpot-Pro-10-1641-errors"), "e10")
        self.assertEqual(run_and_score.dataset_bucket("C:/data/My-GUI-Benchmark"), "My-GUI-Benchmark")
        self.assertEqual(run_and_score.dataset_bucket("C:/data/My-GUI-Benchmark/annotations"), "My-GUI-Benchmark")

    def test_jsonl_writer_keeps_concurrent_records_intact(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "attempts.jsonl"
            writer = run_and_score.ConcurrentJsonlWriter(path)
            with ThreadPoolExecutor(max_workers=8) as executor:
                list(executor.map(lambda index: writer.write({"index": index}), range(100)))

            records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]

        self.assertEqual(len(records), 100)
        self.assertEqual({record["index"] for record in records}, set(range(100)))

    def test_model_timeout_is_configured_on_nested_api_clients(self):
        class Client:
            def __init__(self, timeout=None, max_retries=None):
                self.options = {"timeout": timeout, "max_retries": max_retries}

            def with_options(self, **options):
                return Client(**options)

        class Grounder:
            def __init__(self):
                self.client = Client()

        class Method:
            def __init__(self):
                self.grounder = Grounder()

        Grounder.__module__ = "models.fake"
        Method.__module__ = "models.fake"
        method = Method()
        run_and_score.configure_model_timeout(method, 120)

        self.assertEqual(method.grounder.client.options, {"timeout": 120, "max_retries": 0})


class ScoringTests(unittest.TestCase):
    def test_usage_averages_exclude_missing_elapsed_time_and_tokens(self):
        records = [
            {
                "elapsed_seconds": 4,
                "attempt_count": 1,
                "attempts_with_usage": 1,
                "usage": {"prompt_tokens": 10, "completion_tokens": 2, "total_tokens": 12},
            },
            {
                "elapsed_seconds": 8,
                "attempt_count": 2,
                "attempts_with_usage": 1,
                "usage": {"prompt_tokens": 12, "completion_tokens": 4, "total_tokens": 16},
            },
            {"elapsed_seconds": None, "attempt_count": 2, "attempts_with_usage": 0, "usage": None},
        ]

        self.assertEqual(run_and_score.summarize_usage(records), {
            "mean_elapsed_seconds": 6,
            "mean_prompt_tokens": 11,
            "mean_completion_tokens": 3,
            "mean_total_tokens": 14,
            "samples_with_usage": 2,
            "samples_with_complete_usage": 1,
            "attempts_with_usage": 2,
            "total_attempts": 5,
        })

    def test_scores_successes_and_reports_terminal_failures(self):
        sample = {
            "id": "sample",
            "image_path": "window.png",
            "img_size": [100, 100],
            "bbox": [10, 10, 20, 20],
            "platform": "desktop",
            "application": "editor",
            "ui_type": "icon",
            "language": "en",
            "instruction_style": "instruction",
            "prompt_to_evaluate": "click save",
            "gt_type": "positive",
            "task_filename": "desktop",
        }
        records = [
            {
                "task_key": "sample|en|positive|instruction",
                "sample": sample,
                "status": "success",
                "response": {
                    "point": [0.15, 0.15], "result": "positive", "raw_response": "ok",
                },
                "attempt_count": 1,
            },
            {
                "task_key": "other|en|positive|instruction",
                "sample": {**sample, "id": "other"},
                "status": "failed",
                "response": None,
                "attempt_count": 4,
            },
        ]

        evaluator = types.SimpleNamespace(
            eval_sample_positive_gt=lambda sample, response: True,
            eval_sample_negative_gt=lambda sample, response: True,
            evaluate=lambda scored: {
                "details": scored,
                "metrics": {"overall": {"num_correct_action": 1}},
            },
        )
        with patch.dict(sys.modules, {"eval_screenspot_pro": evaluator}):
            report = run_and_score.score_records(records)

        self.assertEqual(
            report["run_summary"],
            {
                "total_samples": 2,
                "scored_samples": 1,
                "failed_samples": 1,
            },
        )
        self.assertEqual(report["metrics"]["overall"]["num_correct_action"], 1)
        self.assertEqual(report["failures"][0]["attempt_count"], 4)
        self.assertNotIn("pred_quadrilateral", report["details"][0])

    def test_target_not_found_remains_a_miss_without_a_summary_counter(self):
        sample = {
            "id": "sample",
            "image_path": "window.png",
            "img_size": [100, 100],
            "bbox": [10, 10, 20, 20],
            "platform": "desktop",
            "application": "editor",
            "ui_type": "icon",
            "language": "en",
            "instruction_style": "instruction",
            "prompt_to_evaluate": "click save",
            "gt_type": "positive",
            "task_filename": "desktop",
        }
        records = [{
            "task_key": "sample|en|positive|instruction",
            "sample": sample,
            "status": "success",
            "response": {"point": None, "result": "target_not_found", "raw_response": '{"result":"target_not_found"}'},
            "attempt_count": 1,
        }]

        evaluator = types.SimpleNamespace(
            eval_sample_positive_gt=lambda sample, response: True,
            eval_sample_negative_gt=lambda sample, response: True,
            evaluate=lambda scored: {
                "details": scored,
                "metrics": {"overall": {"num_total": len(scored), "num_correct_action": 0}},
            },
        )
        with patch.dict(sys.modules, {"eval_screenspot_pro": evaluator}):
            report = run_and_score.score_records(records)

        self.assertNotIn("target_not_found_samples", report["run_summary"])
        self.assertEqual(report["details"][0]["correctness"], "target_not_found")
        self.assertEqual(report["metrics"]["overall"]["num_total"], 1)
        self.assertEqual(report["metrics"]["overall"]["num_correct_action"], 0)

    def test_parallel_run_persists_predictions_attempts_and_scores(self):
        from models.gpt_response import read_completion

        sample = {
            "id": "sample",
            "img_filename": "window.png",
            "img_size": [100, 100],
            "bbox": [10, 10, 20, 20],
            "instruction": "click save",
            "application": "editor",
            "platform": "desktop",
            "ui_type": "icon",
            "group": "test",
        }
        module = types.ModuleType("test_adapter_module")

        class Adapter:
            def __init__(self, args, timeout_seconds):
                self.timeout_seconds = timeout_seconds
                self.attempt = 0

            def predict(self, task, timeout_seconds):
                if timeout_seconds != 120:
                    raise AssertionError("Unexpected request timeout.")
                self.attempt += 1
                if self.attempt == 1:
                    raise TimeoutError("request timed out")
                completion_tokens = 20 if self.attempt == 2 else 5
                content = " " if self.attempt == 2 else '{"x": 0.15, "y": 0.15}'
                text, usage = read_completion(SimpleNamespace(
                    usage=SimpleNamespace(
                        prompt_tokens=12,
                        completion_tokens=completion_tokens,
                        total_tokens=12 + completion_tokens,
                    ),
                    choices=[SimpleNamespace(message=SimpleNamespace(content=content))],
                ))
                return {
                    "point": [0.15, 0.15], "result": "positive", "raw_response": text, "usage": usage,
                }

        module.create_adapter = Adapter
        args = SimpleNamespace(
            model_type="test-method",
            model_name_or_path=None,
            screenspot_imgs="images",
            screenspot_test=None,
            task="all",
            inst_style="instruction",
            language="en",
            gt_type="positive",
            output_root=None,
            workers=2,
            timeout_seconds=120,
            max_retries=3,
            adapter="test_adapter_module:create_adapter",
        )
        with tempfile.TemporaryDirectory() as temp_dir:
            annotation_dir = Path(temp_dir) / "annotations"
            annotation_dir.mkdir()
            (annotation_dir / "desktop.json").write_text(json.dumps([sample]), encoding="utf-8")
            args.screenspot_test = str(annotation_dir)
            args.output_root = str(Path(temp_dir) / "results")
            clock = SimpleNamespace(monotonic=iter([0, 120, 120, 125, 125, 145]).__next__)
            with patch.dict(sys.modules, {module.__name__: module}), \
                 patch.object(run_and_score, "time", clock), \
                 patch("visualize_errors.create_error_visualizations") as visualize:
                output_dir = run_and_score.execute_run(args)
            visualize.assert_called_once_with(output_dir, sample_count=10)

            predictions = run_and_score.read_jsonl(output_dir / "predictions.jsonl")
            attempts = run_and_score.read_jsonl(output_dir / "attempts.jsonl")
            scores = json.loads((output_dir / "scores.json").read_text(encoding="utf-8"))

        self.assertEqual(len(predictions), 1)
        self.assertEqual([attempt["status"] for attempt in attempts], ["timeout", "failed", "success"])
        self.assertEqual([attempt["usage"] for attempt in attempts], [
            None,
            {"prompt_tokens": 12, "completion_tokens": 20, "total_tokens": 32},
            {"prompt_tokens": 12, "completion_tokens": 5, "total_tokens": 17},
        ])
        self.assertEqual(predictions[0]["usage"], {
            "prompt_tokens": 24, "completion_tokens": 25, "total_tokens": 49,
        })
        self.assertEqual(predictions[0]["attempts_with_usage"], 2)
        self.assertEqual([attempt["elapsed_seconds"] for attempt in attempts], [120, 5, 20])
        self.assertEqual(predictions[0]["elapsed_seconds"], 20)
        self.assertEqual(scores["usage_summary"], {
            "mean_elapsed_seconds": 20,
            "mean_prompt_tokens": 24,
            "mean_completion_tokens": 25,
            "mean_total_tokens": 49,
            "samples_with_usage": 1,
            "samples_with_complete_usage": 0,
            "attempts_with_usage": 2,
            "total_attempts": 3,
        })
        self.assertEqual(scores["metrics"]["overall"]["num_correct_action"], 1)
