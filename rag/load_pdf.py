from pathlib import Path

import pymupdf
from langchain_core.documents import Document

from .ingestion import clean_text


def load_pdf(pdf_path: str | Path) -> list[Document]:
    path = Path(pdf_path)

    if not path.is_file():
        raise FileNotFoundError(f"PDF not found: {path}")

    docs = []

    with pymupdf.open(path) as pdf:
        for page_number, page in enumerate(pdf, start=1):
            text = clean_text(page.get_text())

            if not text:
                print(f"Warning: page {page_number} is empty")
                continue

            docs.append(
                Document(
                    page_content=text,
                    metadata={
                        "source": str(path),
                        "page": page_number,
                    },
                )
            )

    return docs
