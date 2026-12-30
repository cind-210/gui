import tempfile
import unittest
from pathlib import Path

from clean_grounding_caches import clean_caches


class CleanGroundingCachesTests(unittest.TestCase):
    def test_removes_only_grounding_caches_from_screenspot_datasets(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            dataset = root / "ScreenSpot-Pro-10"
            other_dataset = root / "Other-Dataset"
            cache_directories = (
                dataset / "grounding_direct",
                dataset / "grounding_tiles",
                dataset / "grounding_tiles_custom_scale",
            )
            for index, cache in enumerate(cache_directories, start=1):
                cache.mkdir(parents=True)
                (cache / "tile.png").write_bytes(b"x" * index)
            keep = dataset / "annotations" / "tasks.json"
            keep.parent.mkdir()
            keep.write_text("[]", encoding="utf-8")
            unrelated_cache = dataset / "grounding_tile_notes"
            unrelated_cache.mkdir()
            (unrelated_cache / "keep.txt").write_text("keep", encoding="utf-8")
            outside_cache = other_dataset / "grounding_tiles_other"
            outside_cache.mkdir(parents=True)
            (outside_cache / "keep.txt").write_text("keep", encoding="utf-8")
            results = root / "ScreenSpot-Pro-GUI-Grounding" / "results" / "run"
            results.mkdir(parents=True)
            (results / "scores.json").write_text("{}", encoding="utf-8")

            removed_count, removed_bytes = clean_caches(root)

            self.assertEqual(removed_count, 3)
            self.assertEqual(removed_bytes, 6)
            self.assertTrue(all(not cache.exists() for cache in cache_directories))
            self.assertTrue(keep.is_file())
            self.assertTrue((unrelated_cache / "keep.txt").is_file())
            self.assertTrue((outside_cache / "keep.txt").is_file())
            self.assertTrue((results / "scores.json").is_file())


if __name__ == "__main__":
    unittest.main()
