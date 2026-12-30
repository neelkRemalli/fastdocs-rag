"""Tests for the application's import-time configuration."""

import importlib.util
import os
import sys
import types
import unittest
from pathlib import Path
from unittest.mock import patch


CONFIG_PATH = Path(__file__).resolve().parents[1] / "rag" / "config.py"


class FakeClient:
    def __init__(self, **kwargs):
        self.kwargs = kwargs


def load_config(*, voyage_key=None, nvidia_key=None):
    """Load config with local stand-ins so tests never create real clients."""
    dotenv = types.ModuleType("dotenv")
    dotenv.load_dotenv = lambda: None

    nvidia = types.ModuleType("langchain_nvidia_ai_endpoints")
    nvidia.ChatNVIDIA = FakeClient

    voyage = types.ModuleType("langchain_voyageai")
    voyage.VoyageAIEmbeddings = FakeClient

    name = "_test_rag_config"
    fake_modules = {
        "dotenv": dotenv,
        "langchain_nvidia_ai_endpoints": nvidia,
        "langchain_voyageai": voyage,
    }
    with patch.dict(os.environ, {}, clear=False):
        os.environ.pop("VOYAGE_API_KEY", None)
        os.environ.pop("NVIDIA_API_KEY", None)
        if voyage_key is not None:
            os.environ["VOYAGE_API_KEY"] = voyage_key
        if nvidia_key is not None:
            os.environ["NVIDIA_API_KEY"] = nvidia_key
        with patch.dict(sys.modules, fake_modules):
            spec = importlib.util.spec_from_file_location(name, CONFIG_PATH)
            module = importlib.util.module_from_spec(spec)
            sys.modules[name] = module
            try:
                spec.loader.exec_module(module)
            finally:
                sys.modules.pop(name, None)
    return module


class ConfigTests(unittest.TestCase):
    def test_missing_either_api_key_raises_clear_error(self):
        for voyage_key, nvidia_key in ((None, "nvidia"), ("voyage", None), (None, None)):
            with self.subTest(voyage_key=voyage_key, nvidia_key=nvidia_key):
                with self.assertRaisesRegex(ValueError, "Missing API keys"):
                    load_config(voyage_key=voyage_key, nvidia_key=nvidia_key)

    def test_api_keys_and_client_models_are_configured(self):
        config = load_config(voyage_key="voyage-test", nvidia_key="nvidia-test")

        self.assertEqual(config.VOYAGE_API_KEY, "voyage-test")
        self.assertEqual(config.NVIDIA_API_KEY, "nvidia-test")
        self.assertEqual(config.embeddings.kwargs, {"model": "voyage-4-lite"})
        self.assertEqual(
            config.llm.kwargs,
            {"model": "nvidia/nemotron-3.5-lightning-30b-a3b"},
        )

    def test_paths_threshold_and_prompt(self):
        config = load_config(voyage_key="voyage-test", nvidia_key="nvidia-test")
        base_dir = CONFIG_PATH.parents[1]

        self.assertEqual(config.BASE_DIR, base_dir)
        self.assertEqual(config.PDF_PATH, base_dir / "docs" / "production_api_engineering.pdf")
        self.assertEqual(config.PERSIST_DIR, base_dir / "chroma_db")
        self.assertEqual(config.RELEVANCE_THRESHOLD, 0.3)
        self.assertIn("ONLY the provided context", config.SYSTEM_PROMPT)
        self.assertIn("[page 3]", config.SYSTEM_PROMPT)
        self.assertIn("don't know", config.SYSTEM_PROMPT)


if __name__ == "__main__":
    unittest.main()
