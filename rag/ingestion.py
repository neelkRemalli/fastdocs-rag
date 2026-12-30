from __future__ import annotations

import re
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from langchain_chroma import Chroma


def clean_text(text: str) -> str:
    text = re.sub(r"\{\s*#[\w-]+\s*\}", "", text)
    return text.strip()


def ingest(
    pdf_path: str | Path | None = None,
    force_reindex: bool = False,
) -> Chroma:
    from langchain_chroma import Chroma
    from langchain_text_splitters import RecursiveCharacterTextSplitter

    from .config import PDF_PATH, PERSIST_DIR, embeddings
    from .load_pdf import load_pdf

    path = Path(pdf_path) if pdf_path is not None else PDF_PATH

    store = Chroma(
        persist_directory=str(PERSIST_DIR),
        embedding_function=embeddings,
    )

    existing = store.get(
        where={"source": str(path)},
        limit=1,
    )["ids"]

    if existing and not force_reindex:
        return store

    if existing and force_reindex:
        store.delete(where={"source": str(path)})

    raw_docs = load_pdf(path)

    if not raw_docs:
        raise ValueError(
            f"No extractable text found in '{path}'. A scanned PDF needs OCR."
        )

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=150,
    )

    chunks = splitter.split_documents(raw_docs)

    ids = [f"{path}-{i}" for i in range(len(chunks))]

    store.add_documents(chunks, ids=ids)

    return store
