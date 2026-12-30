import base64
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from threading import Event
from unittest.mock import MagicMock, Mock, patch

import httpx
from PIL import Image

import grounding_experiment as experiment
import siliconflow_batch as batch
from models.gpt5 import GPT5Model
from visualize_errors import read_split_layout




class SiliconFlowBatchTests(unittest.TestCase):
    def test_batch_cli_rejects_qwen_before_building_tasks(self):
        argv = ["siliconflow_batch.py", "dataset", "--method", "direct",
                "--model", "Qwen/Qwen3-VL-8B-Instruct", "--coordinate-range", "0-1000"]
        with patch.object(sys, "argv", argv), patch.object(batch, "build_tasks") as build_tasks, \
             patch("sys.stderr", new_callable=io.StringIO) as stderr, self.assertRaises(SystemExit):
            batch.main()
        self.assertIn("requires online inference", stderr.getvalue())
        build_tasks.assert_not_called()

    def test_model_profiles_apply_to_direct_and_split_batch_requests(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            dataset = Path(temp_dir)
            image_path = dataset / "images" / "screen.png"
            image_path.parent.mkdir()
            Image.new("RGB", (20, 10), (20, 30, 40)).save(image_path)
            sample = {"img_filename": image_path.name, "image_path": str(image_path),
                      "task_key": "profiles", "prompt_to_evaluate": "click target"}
            direct_entry = batch.prepare_direct(dataset, [sample])[image_path.name]
            qwen = batch.request_row(
                sample, direct_entry, dataset, "direct", "Qwen/Qwen3-VL-32B-Instruct",
            )["body"]
            qwen_reasoning = batch.request_row(
                sample, direct_entry, dataset, "direct", "Qwen/Qwen3.8-27B",
            )["body"]
            deepseek = batch.request_row(
                sample, direct_entry, dataset, "direct", "deepseek-ai/DeepSeek-V4.1-Flash",
            )["body"]

            self.assertEqual(qwen["response_format"], {"type": "json_object"})
            self.assertNotIn("reasoning_effort", qwen)
            self.assertNotIn("thinking_budget", qwen)
            self.assertEqual(qwen_reasoning["response_format"], {"type": "json_object"})
            self.assertEqual(qwen_reasoning["reasoning_effort"], "high")
            self.assertEqual(qwen_reasoning["thinking_budget"], 16384)
            self.assertEqual(deepseek["reasoning_effort"], "high")
            self.assertEqual(deepseek["thinking_budget"], 16384)
            self.assertNotIn("response_format", deepseek)
            self.assertIn("Do not put x and y in an array", qwen["messages"][-1]["content"][-1]["text"])
            self.assertNotIn("Do not put x and y in an array", deepseek["messages"][-1]["content"][-1]["text"])

            split_entry = batch.prepare_tiles(dataset, [sample], "four_grid")[image_path.name]
            tiled_qwen = batch.request_row(
                sample, split_entry, dataset, "four_grid", "Qwen/Qwen3-VL-32B-Instruct",
            )["body"]
            self.assertEqual(tiled_qwen["response_format"], {"type": "json_object"})
            self.assertIn("Do not put x and y in an array", tiled_qwen["messages"][-1]["content"][-1]["text"])
            self.assertIn('Format example: {"image": 1, "x": 0.375, "y": 0.62}',
                          tiled_qwen["messages"][-1]["content"][-1]["text"])

    def test_qwen_thinking_model_uses_qwen_request_profile(self):
        from models.api_profiles import SUPPORTED_API_MODELS, THINKING_BUDGET_MODELS, model_request_options

        for model in ("Qwen/Qwen3-VL-8B-Thinking", "Qwen/Qwen3-VL-32B-Thinking"):
            with self.subTest(model=model):
                self.assertIn(model, SUPPORTED_API_MODELS)
                self.assertIn(model, THINKING_BUDGET_MODELS)
                self.assertEqual(model_request_options(model), {"response_format": {"type": "json_object"}})

    def test_coordinate_range_option_applies_to_direct_and_split_requests(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            dataset = Path(temp_dir)
            image_path = dataset / "images" / "screen.png"
            image_path.parent.mkdir()
            Image.new("RGB", (20, 10), "white").save(image_path)
            sample = {"img_filename": image_path.name, "image_path": str(image_path),
                      "task_key": "coordinate-range", "prompt_to_evaluate": "click target"}
            direct_entry = batch.prepare_direct(dataset, [sample])[image_path.name]
            direct = batch.request_row(
                sample, direct_entry, dataset, "direct", "model", coordinate_max=10,
            )
            self.assertIn("coordinates from 0 to 10", direct["body"]["messages"][-1]["content"][-1]["text"])

            split_entry = batch.prepare_tiles(dataset, [sample], "four_grid")[image_path.name]
            split = batch.request_row(
                sample, split_entry, dataset, "four_grid", "model", coordinate_max=10,
            )
            prompt_text = split["body"]["messages"][-1]["content"][-1]["text"]
            self.assertIn("coordinates from 0 to 10", prompt_text)
            reply = {"response": {"body": {"choices": [{"message": {
                "content": '{"image": 2, "x": 0, "y": 5}',
            }}]}}}
            self.assertEqual(
                batch.parse_row(reply, split_entry, "four_grid", coordinate_max=10)["point"],
                [10 / 20, 2 / 10],
            )

    def test_batch_main_generates_default_error_visualizations_after_scoring(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            dataset = root / "ScreenSpot-Pro-10-1641-errors"
            source = dataset / "images" / "screen.png"
            source.parent.mkdir(parents=True)
            Image.new("RGB", (12, 8)).save(source)
            sample = {"img_filename": source.name, "image_path": str(source),
                      "task_key": "screen|en", "id": 1, "prompt_to_evaluate": "click target"}
            output_root = root / "results"
            args = [
                "siliconflow_batch.py", str(dataset), "--method", "direct",
                "--model", "deepseek-ai/DeepSeek-V4.1-Flash",
                "--output_root", str(output_root), "--add-row-id", "--thinking-budget", "2048",
            ]

            config = Mock(
                base_url="https://api.siliconflow.cn/v1",
                api_key="test-key",
                model="deepseek-ai/DeepSeek-V4.1-Flash",
            )
            client = MagicMock()
            requests = []

            def collect_requests(client, rows, run_dir, attempt):
                requests.extend(rows)
                return [{"custom_id": sample["task_key"], "response": {"body": {
                    "choices": [{"message": {"content": "0.5, 0.25"}}],
                }}}]

            with patch.object(sys, "argv", args), \
                 patch.object(batch, "build_tasks", return_value=[sample]), \
                 patch.object(batch, "get_openai_config", return_value=config) as get_config, \
                 patch.object(batch, "submit_batches", side_effect=collect_requests), \
                 patch.object(batch, "score_records", return_value={"details": []}), \
                 patch.object(batch.httpx, "Client", return_value=client) as create_client, \
                 patch("visualize_errors.create_error_visualizations") as visualize:
                batch.main()

            get_config.assert_called_once_with(
                "deepseek-ai/DeepSeek-V4.1-Flash",
                explicit_model="deepseek-ai/DeepSeek-V4.1-Flash",
            )
            self.assertEqual(create_client.call_args.kwargs["timeout"], 1800)
            scores_path = next(output_root.rglob("scores.json"))
            visualize.assert_called_once_with(scores_path.parent, sample_count=10)
            settings = json.loads((scores_path.parent / "batch_run.json").read_text(encoding="utf-8"))
            self.assertIs(settings["add_row_id"], True)
            self.assertEqual(settings["output_format"], "point-array")
            self.assertEqual(settings["thinking_budget"], 2048)
            record = json.loads((scores_path.parent / "predictions.jsonl").read_text(encoding="utf-8"))
            self.assertEqual(record["response"]["point"], [0.5, 0.25])
            self.assertEqual(len(requests), 1)
            self.assertEqual(requests[0]["body"]["thinking_budget"], 2048)
            label, image, prompt = requests[0]["body"]["messages"][-1]["content"]
            self.assertEqual(label, {"type": "text", "text": "1"})
            self.assertEqual(image["type"], "image_url")
            self.assertIn("click target", prompt["text"])
            self.assertIn("row number", prompt["text"])
            self.assertIn("Format example: (0.375,0.62)", prompt["text"])

    def test_cell_aspect_ratio_prompt_is_optional_for_every_method(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            dataset = Path(temp_dir)
            source = dataset / "images" / "screen.png"
            source.parent.mkdir()
            Image.new("RGB", (840, 420), (21, 22, 23)).save(source)
            sample = {"img_filename": "screen.png", "image_path": str(source),
                      "task_key": "aspect", "prompt_to_evaluate": "click target"}
            direct_entry = batch.prepare_direct(dataset, [sample])[source.name]
            methods = ("direct", *experiment.METHODS)
            for method in methods:
                with self.subTest(method=method):
                    if method == "direct":
                        entry = direct_entry
                    else:
                        entry = batch.prepare_tiles(dataset, [sample], method)[source.name]
                    default_row = batch.request_row(sample, entry, dataset, method, "model")
                    default_prompt = next(
                        part["text"] for message in default_row["body"]["messages"]
                        if message["role"] == "user" for part in message["content"]
                        if part["type"] == "text"
                    )
                    scaled_row = batch.request_row(
                        sample, entry, dataset, method, "model", coordinate_max=10,
                    )
                    scaled_prompt = next(
                        part["text"] for message in scaled_row["body"]["messages"]
                        if message["role"] == "user" for part in message["content"]
                        if part["type"] == "text"
                    )
                    self.assertIn("coordinates from 0 to 10", scaled_prompt)
                    self.assertNotIn("width-to-height ratio", default_prompt)
                    enabled_row = batch.request_row(
                        sample, entry, dataset, method, "model", include_cell_aspect_ratio=True,
                    )
                    enabled_prompt = next(
                        part["text"] for message in enabled_row["body"]["messages"]
                        if message["role"] == "user" for part in message["content"]
                        if part["type"] == "text"
                    )
                    self.assertIn("width-to-height ratio", enabled_prompt)
                    self.assertIn("2.000:1", enabled_prompt)

    def test_direct_manifest_and_request_match_online_gpt5(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            dataset = Path(temp_dir)
            source = dataset / "images" / "screen.png"
            source.parent.mkdir()
            Image.new("RGBA", (5, 3), (12, 34, 56, 255)).save(source)
            sample = {"img_filename": "screen.png", "image_path": str(source),
                      "task_key": "direct", "prompt_to_evaluate": "click target"}
            manifest = batch.prepare_direct(dataset, [sample])
            output = dataset / "grounding_direct"
            self.assertEqual(list(output.iterdir()), [output / "manifest.json"])
            self.assertEqual(json.loads((output / "manifest.json").read_text(encoding="utf-8")),
                             {"screen.png": {"direct": ["images/screen.png"]}})
            self.assertEqual(batch.prepare_direct(dataset, [sample]), manifest)
            entry = manifest["screen.png"]
            row = batch.request_row(sample, entry, dataset, "direct", "model",
                                    content_order="image-first")
            default_row = batch.request_row(sample, entry, dataset, "direct", "model")
            self.assertEqual(default_row["body"]["messages"][1]["content"],
                             row["body"]["messages"][1]["content"])
            legacy_row = batch.request_row(
                sample, entry, dataset, "direct", "model",
                content_order="prompt-first", request_style="c525130",
            )
            self.assertEqual([message["role"] for message in legacy_row["body"]["messages"]], ["user"])
            self.assertEqual([part["type"] for part in legacy_row["body"]["messages"][0]["content"]],
                             ["text", "image_url"])
            self.assertNotIn("reasoning_effort", legacy_row["body"])

            model = GPT5Model.__new__(GPT5Model)
            model.model_name = "model"
            model.override_generation_config = {"temperature": 0.0}
            model.client = Mock()
            create = model.client.chat.completions.create
            text = '{"x": 0.4, "y": 0.5}'
            create.return_value.choices = [Mock(message=Mock(content=text))]
            expected = model.ground_only_positive("click target", str(source))
            self.assertEqual(row["body"], create.call_args.kwargs)
            content = row["body"]["messages"][1]["content"]
            self.assertEqual([part["type"] for part in content], ["image_url", "text"])
            encoded = content[0]["image_url"]["url"].split(",", 1)[1]
            with Image.open(io.BytesIO(base64.b64decode(encoded))) as image:
                self.assertEqual(image.size, (5, 3))
                self.assertEqual(image.getpixel((4, 2)), (12, 34, 56))
            reply = {"response": {"body": {"choices": [{"message": {"content": text}}]}}}
            outcome = batch.parse_row(reply, manifest["screen.png"], "direct")
            self.assertEqual({key: outcome[key] for key in expected}, expected)

            sample.update(id="direct", img_size=[5, 3], bbox=[1, 1, 3, 2],
                          platform="test", application="test", language="en", ui_type="icon",
                          instruction_style="instruction", gt_type="positive", task_filename="test")
            attempt_writer, prediction_writer = Mock(), Mock()
            records = batch.infer_batches(
                [sample], manifest, "direct", Mock(return_value=[{**reply, "custom_id": "direct"}]),
                attempt_writer, prediction_writer,
            )
            self.assertEqual(batch.score_records(records)["details"][0]["correctness"], "correct")


    def test_grid_prompt_lists_valid_image_ranges_for_every_row(self):
        cases = (
            (1, 2, "one horizontal row of 2 vertical strips", ["Row 1 (top): images 1 to 2."]),
            (1, 3, "one horizontal row of 3 vertical strips", ["Row 1 (top): images 1 to 3."]),
            (1, 5, "one horizontal row of 5 vertical strips", ["Row 1 (top): images 1 to 5."]),
            (3, 3, "regular grid with 3 rows and 3 columns", [
                "Row 1 (top): images 1 to 3.",
                "Row 2: images 4 to 6.",
                "Row 3 (bottom): images 7 to 9.",
            ]),
        )
        for rows, columns, layout, expected_lines in cases:
            prompt = experiment.grid_prompt("click target", columns=columns, rows=rows)
            self.assertIn(layout, prompt)
            for line in expected_lines:
                self.assertIn(line, prompt)
            self.assertNotIn("remaining rows", prompt)
            self.assertNotIn(f"images {columns + 1} to {columns}.", prompt)

    def test_sixteen_grid_scales_before_cutting_and_maps_each_tile(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            dataset = Path(temp_dir)
            source = dataset / "screen.png"
            image = Image.new("RGB", (13, 7))
            for y in range(image.height):
                for x in range(image.width):
                    image.putpixel((x, y), (x * 18, y * 35, 0))
            image.save(source)
            sample = {"img_filename": source.name, "image_path": str(source),
                      "task_key": "one", "prompt_to_evaluate": "click target"}
            method = "sixteen_grid"
            entry = batch.prepare_tiles(dataset, [sample], method, scale_factor=2)[source.name]
            request = batch.request_row(
                sample, entry, dataset, method, "model", scale_factor=2, output_format="point-array",
            )
            content = request["body"]["messages"][-1]["content"]
            self.assertEqual(len(content), 17)
            self.assertIn("4 rows and 4 columns", content[-1]["text"])
            self.assertIn("Row 4 (bottom): images 13 to 16.", content[-1]["text"])
            self.assertIn("integer image number from 1 to 16", content[-1]["text"])
            scaled = image.resize((26, 14), Image.Resampling.LANCZOS)
            x_edges = [0, 7, 14, 20, 26]
            y_edges = [0, 4, 8, 11, 14]
            for index, part in enumerate(content[:-1]):
                row, column = divmod(index, 4)
                left, right = x_edges[column:column + 2]
                top, bottom = y_edges[row:row + 2]
                encoded = part["image_url"]["url"].split(",", 1)[1]
                with Image.open(io.BytesIO(base64.b64decode(encoded))) as tile:
                    self.assertEqual(tile.tobytes(), scaled.crop((left, top, right, bottom)).tobytes())
                reply = {"response": {"body": {"choices": [
                    {"message": {"content": f"({index + 1},0,0)"}},
                ]}}}
                result = batch.parse_row(reply, entry, method, output_format="point-array")
                self.assertEqual(result["point"], [left / 26, top / 14])
            cached = batch.prepare_tiles(dataset, [sample], method, scale_factor=2)[source.name]
            self.assertEqual(cached, json.loads(json.dumps(entry)))

    def test_prepared_tiles_are_ordered_and_reused_without_the_source(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            dataset = Path(temp_dir)
            (dataset / "images").mkdir()
            source = dataset / "images" / "screen.png"
            image = Image.new("RGB", (5, 3))
            image.putpixel((3, 2), (12, 34, 56))
            image.save(source)
            sample = {"img_filename": "screen.png", "image_path": str(source),
                      "task_key": "sample|en", "prompt_to_evaluate": "click target"}
            cache = batch.prepare_tiles(dataset, [sample], "four_grid")
            source.unlink()
            self.assertEqual(batch.prepare_tiles(dataset, [sample], "four_grid"), cache)

            for method, count in (("four_grid", 4),):
                row = batch.request_row(sample, cache["screen.png"], dataset, method, "model",
                                        content_order="prompt-first")
                self.assertEqual(row["custom_id"], sample["task_key"])
                prompt, *images = row["body"]["messages"][1]["content"]
                self.assertEqual(prompt["type"], "text")
                self.assertEqual(len(images), count)
                data_url = images[-1]["image_url"]["url"]
                with Image.open(io.BytesIO(base64.b64decode(data_url.split(",", 1)[1]))) as tile:
                    self.assertEqual(tile.size, (2, 1))
                    self.assertEqual(tile.getpixel((0, 0)), (12, 34, 56))

    def test_batch_results_match_by_id_and_retry_only_empty_result(self):
        usage = {"prompt_tokens": 10, "completion_tokens": 3, "total_tokens": 13}

        def row(key, content):
            return {"custom_id": key, "response": {"body": {
                "usage": usage, "choices": [{"message": {"content": content}}],
            }}}

        good = '{"image":4,"x":0,"y":0}'
        submit = Mock(side_effect=[
            [row("second", good), row("first", " "), {
                "custom_id": "invalid", "response": {"status_code": 400, "body": {"error": "bad input"}},
            }],
            [row("first", good)],
        ])
        samples = [
            {"task_key": key, "id": key, "img_filename": "screen.png"}
            for key in ("first", "second", "invalid")
        ]
        attempts = Mock()
        predictions = Mock()
        records = batch.infer_batches(
            samples, {"screen.png": {"four_grid_sizes": [5, 3, 3, 2]}},
            "four_grid", submit, attempts, predictions,
        )
        self.assertEqual([[s["task_key"] for s in call.args[0]] for call in submit.call_args_list],
                         [["first", "second", "invalid"], ["first"]])
        by_id = {record["task_key"]: record for record in records}
        self.assertEqual(by_id["first"]["response"]["point"], [3 / 5, 2 / 3])
        self.assertEqual(by_id["first"]["usage"]["total_tokens"], 26)
        self.assertEqual(by_id["second"]["usage"]["total_tokens"], 13)
        self.assertIsNone(by_id["first"]["elapsed_seconds"])
        self.assertEqual(by_id["invalid"]["status"], "failed")
        self.assertEqual(by_id["invalid"]["attempt_count"], 1)
        self.assertEqual(predictions.write.call_count, 3)

    def test_batch_content_order_preserves_system_message_and_image_order(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            dataset = Path(temp_dir)
            source = dataset / "screen.png"
            image = Image.new("RGB", (8, 4))
            for index, (x, y) in enumerate(((0, 0), (4, 0), (0, 2), (4, 2)), start=1):
                image.putpixel((x, y), (index, 0, 0))
            image.save(source)
            sample = {"img_filename": "screen.png", "image_path": str(source),
                      "task_key": "ordered", "prompt_to_evaluate": "click target"}
            entry = batch.prepare_tiles(dataset, [sample], "four_grid")["screen.png"]
            row = batch.request_row(sample, entry, dataset, "four_grid", "model")
            messages = row["body"]["messages"]
            self.assertEqual([message["role"] for message in messages], ["system", "user"])
            self.assertEqual(
                [part["type"] for part in messages[1]["content"]],
                ["image_url", "image_url", "image_url", "image_url", "text"],
            )
            *images, prompt = messages[1]["content"]
            for index, part in enumerate(images, start=1):
                encoded = part["image_url"]["url"].split(",", 1)[1]
                with Image.open(io.BytesIO(base64.b64decode(encoded))) as tile:
                    self.assertEqual(tile.getpixel((0, 0)), (index, 0, 0))
            image_first = batch.request_row(sample, entry, dataset, "four_grid", "model",
                                            content_order="image-first")["body"]["messages"]
            self.assertEqual(image_first[0], messages[0])
            prompt_first = batch.request_row(sample, entry, dataset, "four_grid", "model",
                                             content_order="prompt-first")["body"]["messages"]
            self.assertEqual(prompt_first[1]["content"], [prompt, *images])
            legacy = batch.request_row(
                sample, entry, dataset, "four_grid", "model",
                content_order="prompt-first", request_style="c525130",
            )["body"]
            self.assertEqual([message["role"] for message in legacy["messages"]], ["user"])
            self.assertEqual(legacy["messages"][0]["content"], [prompt, *images])
            self.assertEqual(set(legacy), {"model", "messages", "temperature", "max_tokens"})
            self.assertEqual(legacy["temperature"], 0)
            self.assertEqual(legacy["max_tokens"], 16384)

            legacy_image_first = batch.request_row(
                sample, entry, dataset, "four_grid", "model",
                content_order="image-first", request_style="c525130",
            )["body"]
            self.assertEqual(legacy_image_first["messages"][0]["content"], [*images, prompt])

    def test_input_file_contains_one_jsonl_row_per_sample(self):
        requests = [{"custom_id": "one"}, {"custom_id": "two"}]
        self.assertEqual([json.loads(line) for line in batch.encode_rows(requests)], requests)

    def test_expired_sample_stops_after_three_retries(self):
        sample = {"task_key": "expired", "id": "expired", "img_filename": "screen.png"}
        submit = Mock(return_value=[{"custom_id": "expired", "error": {"code": "batch_expired"}}])
        attempts = Mock()
        records = batch.infer_batches(
            [sample], {"screen.png": {}}, "four_grid", submit, attempts, Mock(),
        )
        self.assertEqual([call.args[1] for call in submit.call_args_list], [1, 2, 3, 4])
        self.assertEqual(attempts.write.call_count, 4)
        self.assertEqual(records[0]["status"], "failed")
        self.assertEqual(records[0]["attempt_count"], 4)
        self.assertIsNone(records[0]["elapsed_seconds"])

    def test_shards_respect_serialized_byte_and_row_limits(self):
        requests = [{"custom_id": key} for key in ("一", "二", "三", "四", "五")]
        size = len(next(batch.encode_rows(requests)))
        for max_bytes, max_rows in ((2 * size + 1, 5), (5 * size, 2), (3 * size, 5)):
            shards = []
            for source, _, _ in batch.request_shards(requests, max_bytes, max_rows):
                with source:
                    shards.append(source.read())
            self.assertEqual([len(part.splitlines()) for part in shards], [2, 2, 1])
            self.assertEqual([json.loads(line) for part in shards for line in part.splitlines()], requests)
        with self.assertRaisesRegex(ValueError, "一"):
            list(batch.request_shards(requests, size, 5))
        self.assertEqual(batch.MAX_BATCH_BYTES, 900_000_000)

    def test_pipelined_batches_upload_during_preparation_and_resume_without_encoding(self):
        samples = [{"task_key": key, "img_filename": key} for key in ("a", "b", "c")]
        first_upload = Event()
        second_preparation = Event()
        submitted = []
        manifest = {}

        def make_request(sample):
            key = sample["task_key"]
            if key == "b":
                self.assertTrue(first_upload.wait(5))
                second_preparation.set()
            manifest[key] = {"four_grid_sizes": [4, 4, 2, 2]}
            return {"custom_id": key}

        def start(client, source, path, state):
            if "batch_id" in state:
                self.assertIsNone(source)
                return
            keys = state["task_keys"]
            self.assertEqual([json.loads(line)["custom_id"] for line in source], keys)
            if keys == ["a"]:
                first_upload.set()
                self.assertTrue(second_preparation.wait(5))
            submitted.extend(keys)
            state.update(batch_id=path.stem, input_file_id=path.stem)
            batch.checkpoint(path, state)

        def collect(client, path, state):
            self.assertEqual(submitted, ["a", "b", "c"])
            return {"status": "completed"}, [{"custom_id": key} for key in state["task_keys"]]

        with tempfile.TemporaryDirectory() as tmp, \
             patch.object(batch, "start_or_resume_batch", side_effect=start), \
             patch.object(batch, "collect_batch", side_effect=collect) as collect_batch:
            run_dir = Path(tmp)
            args = (None, samples)
            first = list(batch.submit_pipelined_batches(*args, make_request, manifest, run_dir, 1, 1))
            restored = {}
            resumed_request = Mock(side_effect=AssertionError("Uploaded inputs must not be re-encoded"))
            resumed = list(batch.submit_pipelined_batches(*args, resumed_request, restored, run_dir, 1, 1))
            self.assertEqual(first, resumed)
            self.assertEqual(restored, manifest)
            self.assertEqual(collect_batch.call_count, 3)
            resumed_request.assert_not_called()

    def test_two_failed_uploads_keep_metadata_and_rebuild_only_failed_batch_on_resume(self):
        samples = [{"task_key": key, "img_filename": key} for key in ("a", "b")]
        manifest = {}
        uploads = []
        failures = iter((400, 503))

        def make_request(sample):
            key = sample["task_key"]
            manifest[key] = {"four_grid_sizes": [4, 4, 2, 2]}
            return {"custom_id": key}

        def post(path, **kwargs):
            request = httpx.Request("POST", f"https://example.test{path}")
            if path == "/files":
                payload = kwargs["files"]["file"][1].read()
                uploads.append(payload)
                if status := next(failures, None):
                    return httpx.Response(status, request=request)
                return httpx.Response(200, request=request, json={"data": {"id": f"file-{len(uploads)}"}})
            self.assertEqual(path, "/batches")
            return httpx.Response(200, request=request, json={"id": f"batch-{len(uploads)}"})

        def collect(client, path, state):
            return {"status": "completed"}, [{"custom_id": key} for key in state["task_keys"]]

        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp)
            directory = run_dir / "batches"
            client = Mock()
            client.post.side_effect = post
            with patch.object(batch.time, "sleep"), self.assertRaises(httpx.HTTPStatusError):
                list(batch.submit_pipelined_batches(client, samples, make_request, manifest, run_dir, 1, 1))
            a, b = batch.encode_rows([{"custom_id": "a"}, {"custom_id": "b"}])
            self.assertEqual(uploads, [a, a])
            self.assertEqual(sorted(p.name for p in directory.glob("*.jsonl")), ["1-2.jsonl"])
            failed_state = batch.read_checkpoint(directory / "1-1.json")
            self.assertEqual(failed_state["task_keys"], ["a"])
            self.assertEqual(failed_state["tile_layout"], {"a": manifest["a"]})
            self.assertEqual([error["status_code"] for error in failed_state["upload_errors"]], [400, 503])
            self.assertNotIn("input_file_id", failed_state)
            restored = {}
            resumed_request = Mock(side_effect=make_request)
            with patch.object(batch, "collect_batch", side_effect=collect):
                rows = list(batch.submit_pipelined_batches(client, samples, resumed_request, restored, run_dir, 1, 1))
            self.assertEqual([row["custom_id"] for row in rows], ["a", "b"])
            self.assertEqual(uploads, [a, a, a, b])
            self.assertEqual(restored, manifest)
            self.assertEqual(list(directory.glob("*.jsonl")), [])
            self.assertEqual(list(directory.glob("*.tmp")), [])
            resumed_request.assert_called_once_with(samples[0])

    def test_batch_max_samples_cli_uses_in_memory_png_and_result_layout(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "dataset" / "images" / "screen.png"
            source.parent.mkdir(parents=True)
            Image.new("RGB", (12, 8)).save(source)
            sample = {"img_filename": source.name, "image_path": str(source),
                      "task_key": "screen", "id": 1, "prompt_to_evaluate": "click target"}
            output_root = root / "results"
            argv = ["siliconflow_batch.py", str(source.parent.parent), "--output_root", str(output_root),
                    "--method", "sixteen_grid", "--scale-factor", "2", "--batch-max-samples", "100",
                    "--model", "deepseek-ai/DeepSeek-V4.1-Flash"]
            config = Mock(base_url="https://api.siliconflow.cn/v1", api_key="test-key")

            def submit(client, pending, make_request, manifest, run_dir, attempt, max_samples):
                self.assertEqual(max_samples, 100)
                request = make_request(pending[0])
                images = request["body"]["messages"][-1]["content"][:-1]
                self.assertEqual(len(images), 16)
                for part in images:
                    url = part["image_url"]["url"]
                    self.assertTrue(url.startswith("data:image/png;base64,"))
                    with Image.open(io.BytesIO(base64.b64decode(url.split(",", 1)[1]))) as tile:
                        self.assertEqual(tile.size, (6, 4))
                yield {"custom_id": "screen", "response": {"body": {
                    "choices": [{"message": {"content": "(1, 0.5, 0.5)"}}],
                }}}

            with patch.object(sys, "argv", argv), patch.object(batch, "build_tasks", return_value=[sample]), \
                 patch.object(batch, "get_openai_config", return_value=config), \
                 patch.object(batch.httpx, "Client", return_value=MagicMock()), \
                 patch.object(batch, "submit_pipelined_batches", side_effect=submit), \
                 patch.object(batch, "score_records", return_value={"details": []}), \
                 patch("visualize_errors.create_error_visualizations") as visualize:
                batch.main()

            run_dir = next(output_root.rglob("scores.json")).parent
            self.assertEqual(list(source.parent.parent.iterdir()), [source.parent])
            self.assertEqual(batch.read_checkpoint(run_dir / "batch_run.json")["batch_max_samples"], 100)
            method, image_root, layout = read_split_layout(run_dir)
            self.assertEqual((method, image_root), ("sixteen_grid", source.parent))
            self.assertEqual(layout["screen.png"]["sixteen_grid_sizes"][:2], [24, 16])
            result = batch.read_checkpoint(run_dir / "predictions.jsonl")
            self.assertEqual(result["response"]["point"], [0.125, 0.125])
            visualize.assert_called_once_with(run_dir, sample_count=10)

    def test_batch_file_upload_retries_transient_transport_error_with_rewound_stream(self):
        uploads = []

        def handle(request):
            if request.url.path == "/v1/files":
                uploads.append(request.read())
                if len(uploads) == 1:
                    raise httpx.ConnectError("temporary TLS failure", request=request)
                return httpx.Response(200, json={"data": {"id": "file-input"}})
            self.assertEqual(request.url.path, "/v1/batches")
            return httpx.Response(200, json={"id": "batch-one"})

        with tempfile.TemporaryDirectory() as temp_dir, httpx.Client(
            base_url="https://api.siliconflow.cn/v1", transport=httpx.MockTransport(handle),
        ) as client, patch.object(batch.time, "sleep") as sleep:
            state = {"digest": "digest", "marker": "marker"}
            batch_path = Path(temp_dir) / "batches" / "1-1.json"
            batch_path.parent.mkdir()
            batch.start_or_resume_batch(client, io.BytesIO(b'{"custom_id": "one"}\n'),
                                        batch_path, state)

        self.assertEqual(len(uploads), 2)
        for uploaded_body in uploads:
            self.assertIn(b'{"custom_id": "one"}\n', uploaded_body)
        self.assertEqual(state["batch_id"], "batch-one")
        sleep.assert_called_once_with(1)

    def test_batch_file_upload_does_not_retry_permanent_http_error(self):
        uploads = []

        def handle(request):
            uploads.append(request.url.path)
            return httpx.Response(400, json={"error": "invalid upload"})

        with tempfile.TemporaryDirectory() as temp_dir, httpx.Client(
            base_url="https://api.siliconflow.cn/v1", transport=httpx.MockTransport(handle),
        ) as client, patch.object(batch.time, "sleep") as sleep:
            state = {"digest": "digest", "marker": "marker"}
            with self.assertRaises(httpx.HTTPStatusError):
                batch_path = Path(temp_dir) / "batches" / "1-1.json"
                batch_path.parent.mkdir()
                batch.start_or_resume_batch(client, io.BytesIO(b'{"custom_id": "one"}\n'),
                                            batch_path, state)

        self.assertEqual(uploads, ["/v1/files"])
        sleep.assert_not_called()

    def test_interrupted_batch_resumes_poll_and_downloads_expired_results(self):
        output_url = "https://files.example/result.jsonl"
        error_url = "https://files.example/errors.jsonl"
        posted = []
        output = {"custom_id": "one", "response": {"body": {}}}
        expired = {"custom_id": "two", "error": {"code": "batch_expired"}}

        def handle(request):
            if request.method == "POST":
                posted.append(request.url.path)
            if request.url.path == "/v1/files":
                self.assertEqual(request.method, "POST")
                self.assertIn(b'{"custom_id": "one"}', request.read())
                return httpx.Response(200, json={"data": {"id": "file-input"}})
            if request.url.path == "/v1/batches":
                payload = json.loads(request.content)
                self.assertEqual(payload["input_file_id"], "file-input")
                self.assertEqual(payload["endpoint"], "/v1/chat/completions")
                self.assertEqual(payload["completion_window"], "24h")
                self.assertTrue(payload["metadata"]["grounding_shard"])
                return httpx.Response(200, json={"id": "batch-one", "status": "in_queue"})
            self.assertEqual(request.url.path, "/v1/batches/batch-one")
            return httpx.Response(200, json={
                "status": "expired", "output_file_id": output_url, "error_file_id": error_url,
            })

        requests = [{"custom_id": key} for key in ("one", "two")]
        with tempfile.TemporaryDirectory() as temp_dir, httpx.Client(
            base_url="https://api.siliconflow.cn/v1", transport=httpx.MockTransport(handle),
        ) as client:
            run_dir = Path(temp_dir)
            with patch.object(batch.time, "sleep", side_effect=KeyboardInterrupt):
                with self.assertRaises(KeyboardInterrupt):
                    list(batch.submit_batches(client, requests, run_dir, 1))
            with patch.object(batch, "download_rows", side_effect=[[output], RuntimeError("offline")]):
                with self.assertRaisesRegex(RuntimeError, "offline"):
                    list(batch.submit_batches(client, requests, run_dir, 1))
            with patch.object(batch, "download_rows", return_value=[expired]) as download:
                self.assertEqual(list(batch.submit_batches(client, requests, run_dir, 1)), [output, expired])
                download.assert_called_once_with(error_url)
            with patch.object(batch, "download_rows") as download:
                self.assertEqual(list(batch.submit_batches(client, requests, run_dir, 1)), [output, expired])
                download.assert_not_called()
        self.assertEqual(posted, ["/v1/files", "/v1/batches"])

    def test_lost_create_response_recovers_only_unique_match(self):
        for match_count in (0, 1, 2):
            with self.subTest(match_count=match_count), tempfile.TemporaryDirectory() as temp_dir:
                metadata = {}
                posts = []

                def handle(request):
                    if request.method == "POST":
                        posts.append(request.url.path)
                        if request.url.path.endswith("/files"):
                            return httpx.Response(200, json={"data": {"id": "file-input"}})
                        metadata.update(json.loads(request.content)["metadata"])
                        raise httpx.ReadTimeout("lost response", request=request)
                    if request.url.path.endswith("/batches"):
                        if not request.url.params.get("after"):
                            return httpx.Response(200, json={
                                "data": [{"id": "unrelated", "input_file_id": "file-input", "metadata": {}}],
                                "has_more": True, "last_id": "unrelated",
                            })
                        matches = [{"id": f"batch-{i}", "input_file_id": "file-input", "metadata": metadata}
                                   for i in range(match_count)]
                        return httpx.Response(200, json={"data": matches, "has_more": False})
                    return httpx.Response(200, json={
                        "status": "completed", "output_file_id": "https://files.example/result.jsonl",
                    })

                row = {"custom_id": "one"}
                with httpx.Client(base_url="https://api.siliconflow.cn/v1",
                                  transport=httpx.MockTransport(handle)) as client:
                    with patch.object(batch, "download_rows", return_value=[row]):
                        args = (client, [row], Path(temp_dir), 1)
                        if match_count == 1:
                            self.assertEqual(list(batch.submit_batches(*args)), [row])
                        else:
                            for _ in range(2):
                                with self.assertRaisesRegex(RuntimeError, "uniquely"):
                                    list(batch.submit_batches(*args))
                self.assertEqual(posts, ["/v1/files", "/v1/batches"])
