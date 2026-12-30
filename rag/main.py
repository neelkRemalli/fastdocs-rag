from .config import PDF_PATH
from .ingestion import ingest
from .retrieval import retrieve
from .generation import generate


def main():
    store = ingest(PDF_PATH)

    print(f"Ready! Ask questions about '{PDF_PATH}'.")

    while True:
        question = input("\nQuestion (or 'q' to quit): ").strip()

        if question.lower() == "q":
            break

        if not question:
            continue

        try:
            scored_docs = retrieve(store, question, PDF_PATH)

            print("\n" + generate(question, scored_docs))

            if scored_docs:
                pages = sorted({
                    doc.metadata["page"]
                    for doc, _ in scored_docs
                })

                scores = [
                    round(score, 2)
                    for _, score in scored_docs
                ]

                print(f"Pages used: {pages} | Relevance scores: {scores}")

        except Exception as e:
            print(f"Error: {e}")


if __name__ == "__main__":
    main()
