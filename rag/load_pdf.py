import logging
from pathlib import Path

import pymupdf
from langchain_core.documents import Document

from .ingestion import clean_text

logger = logging.getLogger(__name__)


def load_pdf(pdf_path: str | Path) -> list[Document]:
    path = Path(pdf_path)

    if not path.is_file():
        raise FileNotFoundError(f"PDF not found: {path}")

    try:
        pdf = pymupdf.open(path)
    except pymupdf.FileDataError as exc:
        raise ValueError(f"Invalid PDF file: {path}") from exc

    with pdf:
        if not pdf.is_pdf:
            raise ValueError(f"Invalid PDF file: {path}")

        docs = []
        for page_number, page in enumerate(pdf, start=1):
            text = clean_text(page.get_text())

            if not text:
                logger.warning("Page %s is empty", page_number)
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
