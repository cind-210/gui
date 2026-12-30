import json
import tempfile
import unittest
from pathlib import Path

from PIL import Image

from visualize_errors import (
    create_error_visualizations, draw_cross, draw_split_guides, find_instruction_cn,
)


class ErrorVisualizationTests(unittest.TestCase):
    def test_prediction_cross_is_longer_with_existing_thickness(self):
        image = Image.new("RGB", (101, 101), "white")
        draw_cross(image, (50, 50))
        self.assertEqual(image.getpixel((20, 50)), (255, 0, 0))
        self.assertEqual(image.getpixel((50, 20)), (255, 0, 0))
        self.assertEqual(image.getpixel((50, 50)), (255, 0, 0))
        self.assertEqual(image.getpixel((20, 49)), (255, 0, 0))
        self.assertEqual(image.getpixel((20, 48)), (255, 255, 255))
        self.assertEqual(image.getpixel((19, 50)), (255, 255, 255))

    def test_samples_ten_errors_by_default_and_accepts_a_sample_count(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            source_path = root / "sample.png"
            Image.new("RGB", (100, 100), "white").save(source_path)
            records = [
                {
                    "id": f"error_{index}",
                    "img_path": str(source_path),
                    "pred": [index + 10, 20],
                    "correctness": "wrong",
                }
                for index in range(12)
            ]

            default_run = root / "default"
            default_run.mkdir()
            (default_run / "scores.json").write_text(
                json.dumps({"details": records}), encoding="utf-8"
            )
            first_summary = create_error_visualizations(default_run)
            first_names = sorted(
                path.name for path in (default_run / "错误可视化").iterdir()
            )
            self.assertEqual(first_summary["created"], 10)

            repeat_summary = create_error_visualizations(default_run)
            repeat_names = sorted(
                path.name for path in (default_run / "错误可视化").iterdir()
            )
            self.assertEqual(repeat_summary["created"], 10)
            self.assertEqual(first_names, repeat_names)

            limited_run = root / "limited"
            limited_run.mkdir()
            (limited_run / "scores.json").write_text(
                json.dumps({"details": records}), encoding="utf-8"
            )
            limited_summary = create_error_visualizations(
                limited_run, sample_count=3
            )
            self.assertEqual(limited_summary["created"], 3)

    def test_marks_wrong_predictions_and_reports_errors_without_points(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            result_directory = Path(temporary_directory) / "arbitrary run"
            result_directory.mkdir()
            dataset_directory = Path(temporary_directory) / "dataset"
            image_directory = dataset_directory / "images" / "application"
            annotation_directory = dataset_directory / "annotations"
            image_directory.mkdir(parents=True)
            annotation_directory.mkdir()
            source_path = image_directory / "source image.png"
            Image.new("RGB", (1200, 600), "white").save(source_path)
            (annotation_directory / "sample.json").write_text(
                json.dumps(
                    [
                        {"id": "wrong_sample", "instruction_cn": "点击螺塞工具"},
                        {"id": "format_sample", "instruction_cn": "打开目标菜单"},
                    ],
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )
            scores = {
                "details": [
                    {
                        "id": "wrong_sample",
                        "img_path": str(source_path),
                        "pred": [600, 300],
                        "bbox": [480, 240, 720, 360],
                        "correctness": "wrong",
                        "task_filename": "sample",
                    },
                    {
                        "id": "format_sample",
                        "img_path": str(source_path),
                        "pred": None,
                        "bbox": [120, 60, 240, 180],
                        "correctness": "wrong_format",
                        "task_filename": "sample",
                    },
                    {
                        "id": "correct_sample",
                        "img_path": str(source_path),
                        "pred": [20, 20],
                        "correctness": "correct",
                    },
                ]
            }
            (result_directory / "scores.json").write_text(
                json.dumps(scores), encoding="utf-8"
            )

            self.assertEqual(
                find_instruction_cn(scores["details"][0], source_path), "点击螺塞工具"
            )
            summary = create_error_visualizations(result_directory)

            output_path = result_directory / "错误可视化" / "source image_wrong_sample.png"
            self.assertEqual(
                summary,
                {"created": 2, "marked_predictions": 1, "missing_prediction_points": 1},
            )
            self.assertTrue(output_path.is_file())
            with Image.open(output_path) as annotated:
                self.assertEqual(annotated.size, (1200, 600))
                self.assertEqual(annotated.getpixel((600, 300)), (255, 0, 0))
                self.assertEqual(annotated.getpixel((630, 300)), (255, 0, 0))
                self.assertEqual(annotated.getpixel((480, 240)), (255, 0, 0))
                self.assertEqual(annotated.getpixel((480, 229)), (255, 0, 0))
            format_error_path = (
                result_directory / "错误可视化" / "source image_format_sample.png"
            )
            with Image.open(format_error_path) as annotated:
                self.assertEqual(annotated.size, (1200, 600))
                self.assertEqual(annotated.getpixel((120, 60)), (255, 0, 0))
                self.assertEqual(annotated.getpixel((600, 300)), (255, 255, 255))
                self.assertFalse(
                    (result_directory / "错误可视化" / "source image_correct_sample.png").exists()
                )

    def test_draws_actual_batch_boundaries_for_split_methods(self):
        cases = {
            "four_grid": ([120, 60, 41, 23], [(41, 10), (70, 23)], [(70, 30)]),
            "sixteen_grid": (
                [120, 60, [(left, top, left + 30, top + 15)
                           for top in range(0, 60, 15) for left in range(0, 120, 30)]],
                [(30, 10), (10, 15)], [(40, 10), (10, 20)],
            ),
        }
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            source = root / "images" / "application" / "sample.png"
            source.parent.mkdir(parents=True)
            Image.new("RGB", (120, 60), "white").save(source)
            record = {"id": "error", "img_path": str(source), "correctness": "wrong",
                      "pred": [100, 50], "bbox": [4, 4, 8, 8]}
            for method, (sizes, blue, other) in cases.items():
                with self.subTest(method=method):
                    run = root / method
                    run.mkdir()
                cache = root / f"grounding_tiles_{method}"
                cache.mkdir(exist_ok=True)
                (cache / "manifest.json").write_text(json.dumps({
                    "application/sample.png": {f"{method}_sizes": sizes},
                }), encoding="utf-8")
                settings = {"method": method, "dataset": str(root)}
                (run / "batch_run.json").write_text(json.dumps(settings), encoding="utf-8")
                (run / "scores.json").write_text(json.dumps({"details": [record]}), encoding="utf-8")
                create_error_visualizations(run)
                with Image.open(run / "错误可视化" / "sample_error.png") as image:
                    self.assertEqual(image.size, (120, 60))
                    for point in blue:
                        self.assertEqual(image.getpixel(point), (0, 0, 255))
                    for point in other:
                        self.assertEqual(image.getpixel(point), (255, 255, 255))
                    self.assertEqual(image.getpixel((100, 50)), (255, 0, 0))
                    self.assertEqual(image.getpixel((4, 4)), (255, 0, 0))

    def test_draws_guides_for_fractionally_scaled_grid(self):
        image = Image.new("RGB", (101, 100), "white")
        draw_split_guides(image, "sixteen_grid",
                          [152, 150, [(0, 0, 76, 150), (76, 0, 152, 150)], 1, 2])
        self.assertEqual(image.getpixel((50, 10)), (0, 0, 255))
        self.assertEqual(image.getpixel((76, 10)), (255, 255, 255))

    def test_draws_online_split_from_run_name(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            run = root / "model_four_grid_20261224_1033"
            run.mkdir()
            source = root / "sample.png"
            Image.new("RGB", (101, 60), "white").save(source)
            (run / "scores.json").write_text(json.dumps({"details": [{
                "id": "error", "img_path": str(source), "correctness": "wrong",
                "pred": [20, 20],
            }]}), encoding="utf-8")
            create_error_visualizations(run)
            with Image.open(run / "错误可视化" / "sample_error.png") as image:
                self.assertEqual(image.getpixel((51, 10)), (0, 0, 255))
                self.assertEqual(image.getpixel((49, 10)), (255, 255, 255))

    def test_rejects_missing_scores_details(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            result_directory = Path(temporary_directory)
            (result_directory / "scores.json").write_text("{}", encoding="utf-8")

            with self.assertRaisesRegex(ValueError, "details"):
                create_error_visualizations(result_directory)


if __name__ == "__main__":
    unittest.main()
