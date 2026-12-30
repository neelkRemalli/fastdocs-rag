"""Tests for retrieval filtering and search arguments."""

import importlib
import sys
import types
import unittest
from unittest.mock import Mock, patch


class FakeDocument:
    def __init__(self, page_content, metadata=None):
        self.page_content = page_content
        self.metadata = metadata or {}


class RetrievalTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        fake_langchain_core = types.ModuleType("langchain_core")
        fake_langchain_core.__path__ = []
        fake_documents = types.ModuleType("langchain_core.documents")
        fake_documents.Document = FakeDocument

        fake_chroma_module = types.ModuleType("langchain_chroma")

        class FakeChroma:
            pass

        fake_chroma_module.Chroma = FakeChroma

        fake_config = types.ModuleType("rag.config")
        fake_config.PDF_PATH = "docs/default.pdf"
        fake_config.RELEVANCE_THRESHOLD = 0.3

        module_names = (
            "langchain_core",
            "langchain_core.documents",
            "langchain_chroma",
            "rag.config",
            "rag.retrieval",
        )
        cls._missing = object()
        cls._previous_modules = {
            name: sys.modules.get(name, cls._missing) for name in module_names
        }
        rag_package = sys.modules.get("rag")
        cls._previous_retrieval_attr = (
            getattr(rag_package, "retrieval", cls._missing)
            if rag_package is not None
            else cls._missing
        )

        try:
            for name in module_names:
                sys.modules.pop(name, None)
            with patch.dict(
                sys.modules,
                {
                    "langchain_core": fake_langchain_core,
                    "langchain_core.documents": fake_documents,
                    "langchain_chroma": fake_chroma_module,
                    "rag.config": fake_config,
                },
            ):
                module = importlib.import_module("rag.retrieval")
                cls.retrieve = staticmethod(module.retrieve)
        finally:
            for name in module_names:
                sys.modules.pop(name, None)
                previous = cls._previous_modules[name]
                if previous is not cls._missing:
                    sys.modules[name] = previous
            if rag_package is not None:
                if cls._previous_retrieval_attr is cls._missing:
                    vars(rag_package).pop("retrieval", None)
                else:
                    setattr(rag_package, "retrieval", cls._previous_retrieval_attr)

    def test_returns_relevant_results_and_excludes_below_threshold(self):
        relevant = FakeDocument("relevant")
        below_threshold = FakeDocument("not relevant")
        store = Mock()
        store.similarity_search_with_relevance_scores.return_value = [
            (relevant, 0.8),
            (below_threshold, 0.29),
        ]

        results = self.retrieve(store, "question", min_score=0.3)

        self.assertEqual(results, [(relevant, 0.8)])

    def test_passes_pdf_source_filter_and_k(self):
        store = Mock()
        store.similarity_search_with_relevance_scores.return_value = []

        self.retrieve(store, "question", pdf_path="docs/selected.pdf", k=7)

        store.similarity_search_with_relevance_scores.assert_called_once_with(
            "question", k=7, filter={"source": "docs/selected.pdf"}
        )

    def test_empty_search_results_returns_empty_list(self):
        store = Mock()
        store.similarity_search_with_relevance_scores.return_value = []

        results = self.retrieve(store, "question")

        self.assertEqual(results, [])


if __name__ == "__main__":
    unittest.main()
