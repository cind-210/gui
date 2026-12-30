import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import api_config


class ApiConfigTests(unittest.TestCase):
    def test_model_name_comes_from_argument_or_default_not_env(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            env_path = Path(temp_dir) / ".env"
            env_path.write_text(
                "DEEPSEEK_API_KEY=test-key\n"
                "DEEPSEEK_MODEL=deepseek-flash\n"
                "DEEPSEEK_API_URL=https://api.deepseek.com/chat/completions\n",
                encoding="utf-8",
            )
            with patch.dict(os.environ, {}, clear=True):
                api_config.load_dotenv(env_path)
                config = api_config.get_openai_config("gpt-default")

        self.assertEqual(config.api_key, "test-key")
        self.assertEqual(config.model, "gpt-default")
        self.assertEqual(config.base_url, "https://api.deepseek.com")

    def test_existing_environment_variables_override_dotenv(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            env_path = Path(temp_dir) / ".env"
            env_path.write_text(
                "DEEPSEEK_API_KEY=file-key\nDEEPSEEK_MODEL=file-model\n"
                "DEEPSEEK_API_URL=https://file.example/chat/completions\n",
                encoding="utf-8",
            )
            with patch.dict(
                os.environ,
                {
                    "OPENAI_API_KEY": "environment-key",
                    "OPENAI_API_BASE": "https://environment.example/v1",
                    "OPENAI_MODEL": "environment-model",
                },
                clear=True,
            ):
                api_config.load_dotenv(env_path)
                config = api_config.get_openai_config("gpt-default")

        self.assertEqual(config.api_key, "environment-key")
        self.assertEqual(config.base_url, "https://environment.example/v1")
        self.assertEqual(config.model, "gpt-default")

    def test_explicit_model_name_has_highest_priority(self):
        with patch.dict(os.environ, {"DEEPSEEK_MODEL": "dotenv-model"}, clear=True):
            config = api_config.get_openai_config("gpt-default", explicit_model="cli-model")

        self.assertEqual(config.model, "cli-model")

