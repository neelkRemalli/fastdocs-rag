"""Tests for document indexing orchestration in rag.ingestion.ingest."""

import sys
import types
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from rag.ingestion import ingest


class IngestTests(unittest.TestCase):
    def run_ingest(self, *, existing_ids=None, raw_docs=None, force_reindex=False):
        pdf_path = Path("docs/sample.pdf")
        persist_dir = Path("cache/chroma")
        store = Mock()
        store.get.return_value = {"ids": existing_ids or []}
        raw_docs = ["raw document"] if raw_docs is None else raw_docs

        chroma = types.ModuleType("langchain_chroma")
        chroma.Chroma = Mock(return_value=store)

        text_splitters = types.ModuleType("langchain_text_splitters")
        splitter = Mock()
        splitter.split_documents.return_value = ["chunk one", "chunk two"]
        text_splitters.RecursiveCharacterTextSplitter = Mock(return_value=splitter)

        config = types.ModuleType("rag.config")
        config.PDF_PATH = pdf_path
        config.PERSIST_DIR = persist_dir
        config.embeddings = "fake embeddings"

        loader = types.ModuleType("rag.load_pdf")
        loader.load_pdf = Mock(return_value=raw_docs)

        module_names = (
            "langchain_chroma",
            "langchain_text_splitters",
            "rag.config",
            "rag.load_pdf",
        )
        missing = object()
        previous_modules = {name: sys.modules.get(name, missing) for name in module_names}
        rag_package = sys.modules.get("rag")
        previous_config_attr = getattr(rag_package, "config", missing)
        previous_loader_attr = getattr(rag_package, "load_pdf", missing)

        try:
            with patch.dict(
                sys.modules,
                {
                    "langchain_chroma": chroma,
                    "langchain_text_splitters": text_splitters,
                    "rag.config": config,
                    "rag.load_pdf": loader,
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
                for attr, previous in (
                    ("config", previous_config_attr),
                    ("load_pdf", previous_loader_attr),
                ):
                    if previous is missing:
                        vars(rag_package).pop(attr, None)
                    else:
                        setattr(rag_package, attr, previous)

        return (
            result,
            store,
            chroma.Chroma,
            text_splitters.RecursiveCharacterTextSplitter,
            splitter,
            loader.load_pdf,
            pdf_path,
            persist_dir,
        )

    def test_adds_split_chunks_for_new_pdf(self):
        result, store, chroma, splitter_factory, splitter, loader, path, persist_dir = (
            self.run_ingest()
        )

        self.assertIs(result, store)
        chroma.assert_called_once_with(
            persist_directory=str(persist_dir), embedding_function="fake embeddings"
        )
        store.get.assert_called_once_with(where={"source": str(path)}, limit=1)
        loader.assert_called_once_with(path)
        splitter_factory.assert_called_once_with(chunk_size=1000, chunk_overlap=150)
        splitter.split_documents.assert_called_once_with(["raw document"])
        store.add_documents.assert_called_once_with(
            ["chunk one", "chunk two"], ids=[f"{path}-0", f"{path}-1"]
        )

    def test_returns_existing_store_without_reindexing(self):
        result, store, _, _, _, loader, _, _ = self.run_ingest(
            existing_ids=["existing-id"]
        )

        self.assertIs(result, store)
        loader.assert_not_called()
        store.delete.assert_not_called()
        store.add_documents.assert_not_called()

    def test_force_reindex_deletes_existing_documents_then_adds_chunks(self):
        result, store, _, _, _, loader, path, _ = self.run_ingest(
            existing_ids=["existing-id"], force_reindex=True
        )

        self.assertIs(result, store)
        store.delete.assert_called_once_with(where={"source": str(path)})
        loader.assert_called_once_with(path)
        store.add_documents.assert_called_once()

    def test_raises_when_pdf_has_no_extractable_text(self):
        with self.assertRaisesRegex(ValueError, "No extractable text found"):
            self.run_ingest(raw_docs=[])


if __name__ == "__main__":
    unittest.main()
