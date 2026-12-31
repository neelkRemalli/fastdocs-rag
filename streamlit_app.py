import logging

import streamlit as st


logger = logging.getLogger(__name__)
ERROR_MESSAGE = "Sorry, I couldn't process that request. Please try again."


@st.cache_resource
def get_rag_components():
    from rag.config import PDF_PATH
    from rag.generation import generate
    from rag.ingestion import ingest
    from rag.retrieval import retrieve

    return PDF_PATH, ingest(PDF_PATH), retrieve, generate


def main():
    st.set_page_config(page_title="FastDocs RAG", page_icon="📄")
    st.title("FastDocs")
    st.caption("Ask questions about the configured document.")

    if "messages" not in st.session_state:
        st.session_state.messages = []

    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    try:
        with st.spinner("Loading the document..."):
            pdf_path, store, retrieve, generate = get_rag_components()
    except Exception:
        logger.exception("Failed to initialize the RAG application")
        st.error("The document service is unavailable. Please try again later.")
        return

    if question := st.chat_input("Ask a question about the document"):
        st.session_state.messages.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.markdown(question)

        with st.chat_message("assistant"):
            with st.spinner("Searching the document..."):
                try:
                    scored_docs = retrieve(store, question, pdf_path)
                    answer = generate(question, scored_docs)
                except Exception:
                    logger.exception("Failed to process a Streamlit question")
                    answer = ERROR_MESSAGE

            st.markdown(answer)
        st.session_state.messages.append({"role": "assistant", "content": answer})


if __name__ == "__main__":
    main()
