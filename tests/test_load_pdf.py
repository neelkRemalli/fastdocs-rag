"""Tests for PDF loading and page conversion."""

import importlib
import tempfile
import sys
import types
import unittest
from pathlib import Path
from unittest.mock import patch


class FakeDocument:
    def __init__(self, *, page_content, metadata):
        self.page_content = page_content
        self.metadata = metadata


class FakePage:
    def __init__(self, text):
        self.text = text

    def get_text(self):
        return self.text


class FakePdf:
    def __init__(self, pages, *, is_pdf=True):
        self.pages = pages
        self.is_pdf = is_pdf

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        return False

    def __iter__(self):
        return iter(self.pages)


class LoadPdfTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        fake_pymupdf = types.ModuleType("pymupdf")
        fake_pymupdf.open = None
        fake_pymupdf.FileDataError = type("FileDataError", (Exception,), {})
        fake_langchain_core = types.ModuleType("langchain_core")
        fake_langchain_core.__path__ = []
        fake_documents = types.ModuleType("langchain_core.documents")
        fake_documents.Document = FakeDocument

        module_names = (
            "pymupdf",
            "langchain_core",
            "langchain_core.documents",
            "rag.load_pdf",
        )
        cls._missing = object()
        cls._previous_modules = {
            name: sys.modules.get(name, cls._missing) for name in module_names
        }

        try:
            for name in module_names:
                sys.modules.pop(name, None)
            with patch.dict(
                sys.modules,
                {
                    "pymupdf": fake_pymupdf,
                    "langchain_core": fake_langchain_core,
                    "langchain_core.documents": fake_documents,
                },
            ):
                module = importlib.import_module("rag.load_pdf")
                cls.load_pdf = staticmethod(module.load_pdf)
                cls.pymupdf = module.pymupdf
        finally:
            for name in module_names:
                sys.modules.pop(name, None)
                previous = cls._previous_modules[name]
                if previous is not cls._missing:
                    sys.modules[name] = previous

    @classmethod
    def tearDownClass(cls):
        # Guard against any loader import left behind by a test.
        sys.modules.pop("rag.load_pdf", None)
        previous = cls._previous_modules["rag.load_pdf"]
        if previous is not cls._missing:
            sys.modules["rag.load_pdf"] = previous

    def test_missing_pdf_raises_file_not_found(self):
        with tempfile.TemporaryDirectory() as directory:
            missing_path = Path(directory) / "missing.pdf"

            with self.assertRaisesRegex(
                FileNotFoundError, f"PDF not found: {missing_path}"
            ):
                self.load_pdf(missing_path)

    def test_existing_non_pdf_file_raises_clear_error(self):
        with tempfile.TemporaryDirectory() as directory:
            non_pdf_path = Path(directory) / "sample.txt"
            non_pdf_path.touch()

            with patch.object(
                self.pymupdf,
                "open",
                return_value=FakePdf([], is_pdf=False),
            ):
                with self.assertRaisesRegex(ValueError, "Invalid PDF file"):
                    self.load_pdf(non_pdf_path)

    def test_malformed_pdf_raises_clear_error(self):
        with tempfile.TemporaryDirectory() as directory:
            pdf_path = Path(directory) / "malformed.pdf"
            pdf_path.touch()

            with patch.object(
                self.pymupdf,
                "open",
                side_effect=self.pymupdf.FileDataError("cannot open broken document"),
            ):
                with self.assertRaisesRegex(ValueError, "Invalid PDF file"):
                    self.load_pdf(pdf_path)

    def test_loads_pages_with_text_and_metadata(self):
        with tempfile.TemporaryDirectory() as directory:
            pdf_path = Path(directory) / "sample.pdf"
            pdf_path.touch()
            pages = [FakePage("  First page {#page-1}  "), FakePage("Second page")]

            with patch.object(self.pymupdf, "open", return_value=FakePdf(pages)):
                docs = self.load_pdf(pdf_path)

        self.assertEqual([doc.page_content for doc in docs], ["First page", "Second page"])
        self.assertEqual(
            [doc.metadata for doc in docs],
            [
                {"source": str(pdf_path), "page": 1},
                {"source": str(pdf_path), "page": 2},
            ],
        )

    def test_skips_empty_pages_and_logs_warning(self):
        with tempfile.TemporaryDirectory() as directory:
            pdf_path = Path(directory) / "sample.pdf"
            pdf_path.touch()
            pages = [FakePage(" "), FakePage("Has content"), FakePage("")]

            with (
                patch.object(self.pymupdf, "open", return_value=FakePdf(pages)),
                self.assertLogs("rag.load_pdf", level="WARNING") as logs,
            ):
                docs = self.load_pdf(pdf_path)

        self.assertEqual(len(docs), 1)
        self.assertEqual(docs[0].page_content, "Has content")
        self.assertEqual(docs[0].metadata["page"], 2)
        self.assertEqual(
            logs.output,
            [
                "WARNING:rag.load_pdf:Page 1 is empty",
                "WARNING:rag.load_pdf:Page 3 is empty",
            ],
        )

    def test_accepts_string_path(self):
        with tempfile.TemporaryDirectory() as directory:
            pdf_path = Path(directory) / "sample.pdf"
            pdf_path.touch()
            pages = [FakePage("String path works")]

            with patch.object(self.pymupdf, "open", return_value=FakePdf(pages)) as open_mock:
                docs = self.load_pdf(str(pdf_path))

        open_mock.assert_called_once_with(Path(str(pdf_path)))
        self.assertEqual([doc.page_content for doc in docs], ["String path works"])
        self.assertEqual(docs[0].metadata, {"source": str(pdf_path), "page": 1})

    def test_returns_empty_list_when_every_page_is_empty(self):
        with tempfile.TemporaryDirectory() as directory:
            pdf_path = Path(directory) / "sample.pdf"
            pdf_path.touch()
            pages = [FakePage(" "), FakePage("\n\t")]

            with (
                patch.object(self.pymupdf, "open", return_value=FakePdf(pages)),
                self.assertLogs("rag.load_pdf", level="WARNING") as logs,
            ):
                docs = self.load_pdf(pdf_path)

        self.assertEqual(docs, [])
        self.assertEqual(len(logs.output), 2)


if __name__ == "__main__":
    unittest.main()
