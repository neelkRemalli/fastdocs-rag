"""Tests for ingestion text cleanup."""

import sys
import types
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from rag.ingestion import clean_text, ingest


class FakeDocument:
    def __init__(self, page_content, metadata):
        self.page_content = page_content
        self.metadata = metadata


class CleanTextTests(unittest.TestCase):
    def test_removes_markdown_metadata_tags(self):
        self.assertEqual(
            clean_text("Before {#page-1} middle { #section_2 } after"),
            "Before  middle  after",
        )

    def test_strips_whitespace_around_text(self):
        self.assertEqual(clean_text(" \n  useful text \t "), "useful text")

    def test_preserves_text_without_metadata_tags(self):
        text = "A normal paragraph with {braces} and #hashtags."
        self.assertEqual(clean_text(text), text)

    def test_empty_input_returns_empty_string(self):
        self.assertEqual(clean_text(" \n\t "), "")


class IngestTests(unittest.TestCase):
    def run_ingest(self, *, existing_ids=None, raw_docs=None, force_reindex=False):
        pdf_path = Path("docs/sample.pdf")
        persist_dir = Path("cache/chroma")
        metadata = {"source": str(pdf_path), "page": 2}
        raw_docs = (
            [FakeDocument("A full page of text", metadata)]
            if raw_docs is None
            else raw_docs
        )
        chunks = [
            FakeDocument("First chunk", dict(metadata)),
            FakeDocument("Second chunk", dict(metadata)),
        ]

        store = Mock()
        store.get.return_value = {"ids": existing_ids or []}

        chroma_module = types.ModuleType("langchain_chroma")
        chroma_module.Chroma = Mock(return_value=store)

        splitter = Mock()
        splitter.split_documents.return_value = chunks
        splitter_module = types.ModuleType("langchain_text_splitters")
        splitter_module.RecursiveCharacterTextSplitter = Mock(return_value=splitter)

        config_module = types.ModuleType("rag.config")
        config_module.PDF_PATH = pdf_path
        config_module.PERSIST_DIR = persist_dir
        config_module.embeddings = "fake embeddings"

        loader_module = types.ModuleType("rag.load_pdf")
        loader_module.load_pdf = Mock(return_value=raw_docs)

        module_names = (
            "langchain_chroma",
            "langchain_text_splitters",
            "rag.config",
            "rag.load_pdf",
        )
        missing = object()
        previous_modules = {name: sys.modules.get(name, missing) for name in module_names}
        rag_package = sys.modules.get("rag")
        previous_package_attrs = {
            name: getattr(rag_package, name, missing)
            for name in ("config", "load_pdf")
        } if rag_package is not None else {}

        try:
            with patch.dict(
                sys.modules,
                {
                    "langchain_chroma": chroma_module,
                    "langchain_text_splitters": splitter_module,
                    "rag.config": config_module,
                    "rag.load_pdf": loader_module,
                },
            ):
                result = ingest(force_reindex=force_reindex)
        finally:
            for name in module_names:
                sys.modules.pop(name, None)
                previous = previous_modules[name]
                if previous is not missing:
                    sys.modules[name] = previous
            if rag_package is not None:
                for name, previous in previous_package_attrs.items():
                    if previous is missing:
                        vars(rag_package).pop(name, None)
                    else:
                        setattr(rag_package, name, previous)

        return {
            "result": result,
            "store": store,
            "chroma": chroma_module.Chroma,
            "splitter_factory": splitter_module.RecursiveCharacterTextSplitter,
            "splitter": splitter,
            "loader": loader_module.load_pdf,
            "chunks": chunks,
            "path": pdf_path,
            "persist_dir": persist_dir,
        }

    def test_new_indexing_loads_splits_and_adds_documents(self):
        outcome = self.run_ingest()

        self.assertIs(outcome["result"], outcome["store"])
        outcome["loader"].assert_called_once_with(outcome["path"])
        outcome["splitter"].split_documents.assert_called_once()
        outcome["store"].add_documents.assert_called_once_with(
            outcome["chunks"], ids=[f"{outcome['path']}-0", f"{outcome['path']}-1"]
        )

    def test_existing_index_returns_store_without_loading_or_adding(self):
        outcome = self.run_ingest(existing_ids=["existing-id"])

        self.assertIs(outcome["result"], outcome["store"])
        outcome["loader"].assert_not_called()
        outcome["splitter"].split_documents.assert_not_called()
        outcome["store"].add_documents.assert_not_called()

    def test_force_reindex_deletes_existing_records_and_adds_chunks(self):
        outcome = self.run_ingest(
            existing_ids=["existing-id"], force_reindex=True
        )

        outcome["store"].delete.assert_called_once_with(
            where={"source": str(outcome["path"])}
        )
        outcome["loader"].assert_called_once_with(outcome["path"])
        outcome["store"].add_documents.assert_called_once()

    def test_empty_pdf_raises_value_error(self):
        with self.assertRaisesRegex(ValueError, "No extractable text found"):
            self.run_ingest(raw_docs=[])

    def test_generated_chunks_preserve_source_and_page_metadata(self):
        outcome = self.run_ingest()

        added_chunks = outcome["store"].add_documents.call_args.args[0]
        self.assertEqual(
            [chunk.metadata for chunk in added_chunks],
            [
                {"source": str(outcome["path"]), "page": 2},
                {"source": str(outcome["path"]), "page": 2},
            ],
        )

    def test_each_chunk_receives_a_unique_id(self):
        outcome = self.run_ingest()

        ids = outcome["store"].add_documents.call_args.kwargs["ids"]
        self.assertEqual(len(ids), len(outcome["chunks"]))
        self.assertEqual(len(ids), len(set(ids)))


if __name__ == "__main__":
    unittest.main()
