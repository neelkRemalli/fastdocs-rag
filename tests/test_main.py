"""Tests for the interactive application loop."""

import importlib
import io
import sys
import types
import unittest
from contextlib import redirect_stdout
from unittest.mock import Mock, call, patch


class FakeDocument:
    def __init__(self, metadata):
        self.metadata = metadata


class MainTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        fake_config = types.ModuleType("rag.config")
        fake_config.PDF_PATH = "docs/sample.pdf"

        fake_ingestion = types.ModuleType("rag.ingestion")
        fake_ingestion.ingest = Mock()
        fake_retrieval = types.ModuleType("rag.retrieval")
        fake_retrieval.retrieve = Mock()
        fake_generation = types.ModuleType("rag.generation")
        fake_generation.generate = Mock()

        module_names = (
            "rag.config",
            "rag.ingestion",
            "rag.retrieval",
            "rag.generation",
            "rag.main",
        )
        cls._missing = object()
        cls._previous_modules = {
            name: sys.modules.get(name, cls._missing) for name in module_names
        }
        rag_package = sys.modules.get("rag")
        cls._previous_main_attr = (
            getattr(rag_package, "main", cls._missing)
            if rag_package is not None
            else cls._missing
        )

        try:
            for name in module_names:
                sys.modules.pop(name, None)
            with patch.dict(
                sys.modules,
                {
                    "rag.config": fake_config,
                    "rag.ingestion": fake_ingestion,
                    "rag.retrieval": fake_retrieval,
                    "rag.generation": fake_generation,
                },
            ):
                module = importlib.import_module("rag.main")
                cls.main = staticmethod(module.main)
                cls.pdf_path = fake_config.PDF_PATH
                cls.ingest = fake_ingestion.ingest
                cls.retrieve = fake_retrieval.retrieve
                cls.generate = fake_generation.generate
        finally:
            for name in module_names:
                sys.modules.pop(name, None)
                previous = cls._previous_modules[name]
                if previous is not cls._missing:
                    sys.modules[name] = previous
            if rag_package is not None:
                if cls._previous_main_attr is cls._missing:
                    vars(rag_package).pop("main", None)
                else:
                    setattr(rag_package, "main", cls._previous_main_attr)

    def setUp(self):
        self.ingest.reset_mock()
        self.retrieve.reset_mock()
        self.generate.reset_mock()
        self.ingest.return_value = "store"
        self.retrieve.return_value = []
        self.generate.return_value = "Answer text."

    def run_main_with_input(self, inputs):
        output = io.StringIO()
        with (
            patch("builtins.input", side_effect=inputs),
            redirect_stdout(output),
        ):
            self.main()
        return output.getvalue()

    def test_ingest_called_with_pdf_path(self):
        self.run_main_with_input(["q"])

        self.ingest.assert_called_once_with(self.pdf_path)

    def test_question_passed_to_retrieve_and_documents_to_generate(self):
        document = FakeDocument({"page": 3})
        scored_docs = [(document, 0.87)]
        self.retrieve.return_value = scored_docs

        self.run_main_with_input(["What changed?", "q"])

        self.retrieve.assert_called_once_with("store", "What changed?", self.pdf_path)
        self.generate.assert_called_once_with("What changed?", scored_docs)

    def test_displays_page_numbers_and_relevance_scores(self):
        documents = [
            (FakeDocument({"page": 4}), 0.876),
            (FakeDocument({"page": 2}), 0.543),
        ]
        self.retrieve.return_value = documents

        output = self.run_main_with_input(["Question", "q"])

        self.assertIn("Pages used: [2, 4] | Relevance scores: [0.88, 0.54]", output)

    def test_empty_input_is_ignored(self):
        self.run_main_with_input(["   ", "q"])

        self.retrieve.assert_not_called()
        self.generate.assert_not_called()

    def test_q_exits_application(self):
        output = self.run_main_with_input(["q"])

        self.assertIn("Ready! Ask questions", output)
        self.retrieve.assert_not_called()
        self.generate.assert_not_called()

    def test_runtime_error_is_caught_and_loop_continues(self):
        self.retrieve.side_effect = [RuntimeError("temporary issue"), []]

        with self.assertLogs("rag.main", level="ERROR") as logs:
            output = self.run_main_with_input(
                ["First question", "Second question", "q"]
            )

        self.assertIn("Error: Unable to process that question. Please try again.", output)
        self.assertNotIn("temporary issue", output)
        self.assertIn("RuntimeError: temporary issue", logs.output[0])
        self.assertEqual(
            self.retrieve.call_args_list,
            [
                call("store", "First question", self.pdf_path),
                call("store", "Second question", self.pdf_path),
            ],
        )
        self.generate.assert_called_once_with("Second question", [])
        self.assertIn("Answer text.", output)


if __name__ == "__main__":
    unittest.main()
