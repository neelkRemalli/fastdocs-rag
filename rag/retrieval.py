from langchain_core.documents import Document
from langchain_chroma import Chroma

from .config import PDF_PATH, RELEVANCE_THRESHOLD


def retrieve(
    store: Chroma,
    question: str,
    pdf_path: str = str(PDF_PATH),
    k: int = 4,
    min_score: float = RELEVANCE_THRESHOLD,
) -> list[tuple[Document, float]]:
    results = store.similarity_search_with_relevance_scores(
        question,
        k=k,
        filter={"source": str(pdf_path)},
    )

    return [
        (doc, score)
        for doc, score in results
        if score >= min_score
    ]
