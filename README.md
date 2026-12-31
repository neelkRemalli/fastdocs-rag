# FastDocs RAG

A document-grounded Retrieval-Augmented Generation (RAG) application for engineering documentation.

FastDocs RAG lets users ask natural-language questions about technical PDF documentation and receive context-grounded answers with page references.

## Overview

FastDocs RAG combines semantic search and large language models to make technical documentation easier to explore. It loads a configured PDF, splits its page content into searchable chunks, stores embeddings in Chroma, and uses the most relevant passages as context for NVIDIA-powered answer generation.

## Features

- **PDF ingestion:** Extracts PDF content into page-level documents.
- **Text chunking:** Splits document content into smaller searchable passages.
- **Semantic search:** Retrieves relevant passages using vector embeddings.
- **Persistent vector storage:** Stores document embeddings in Chroma.
- **Grounded generation:** Answers questions using retrieved documentation as context.
- **Page citations:** Includes source page references in generated answers.
- **Reindexing support:** Reuses an existing index for the configured source document; supports forced reindexing through the ingestion API.
- **Streamlit interface:** Provides an interactive question-and-answer experience.
- **CLI interface:** Retains the original command-line application.

## Architecture

```text
PDF Document
     |
     v
  PDF Loading
     |
     v
  Text Cleaning
     |
     v
  Text Splitting
     |
     v
  Embeddings
     |
     v
 Chroma Vector DB
     |
     v
User Question --> Semantic Retrieval
                         |
                         v
                  Retrieved Context
                         |
                         v
                 NVIDIA Chat Model
                         |
                         v
             Grounded Answer with Page Citations
```

## Technology Stack

| Component | Technology |
| --- | --- |
| Language | Python 3.12 or newer |
| Package management | uv |
| RAG framework | LangChain |
| PDF processing | PyMuPDF |
| Embeddings | Sentence Transformers (`all-MiniLM-L6-v2`) |
| Vector database | Chroma |
| Chat model | NVIDIA Nemotron via NVIDIA API |
| Application interface | Streamlit |
| Testing | Python `unittest` |
| Deployment | Render |

## Project Structure

```text
fastdocs-rag/
├── rag/
│   ├── __init__.py
│   ├── config.py
│   ├── load_pdf.py
│   ├── ingestion.py
│   ├── retrieval.py
│   ├── generation.py
│   └── main.py
├── docs/
│   └── production_api_engineering.pdf
├── tests/
├── streamlit_app.py
├── pyproject.toml
├── uv.lock
├── render.yaml
├── .env.example
└── .gitignore
```

## Requirements

- Python 3.12 or newer
- [uv](https://docs.astral.sh/uv/)
- NVIDIA API key
- Internet access for NVIDIA model inference and the initial embedding model download

The embedding model runs locally after it has been downloaded.

## Installation

Clone the repository and enter its directory:

```bash
git clone https://github.com/neelkRemalli/fastdocs-rag.git
cd fastdocs-rag
```

Install dependencies:

```bash
uv sync
```

Create a `.env` file in the project root with your NVIDIA API key:

```dotenv
NVIDIA_API_KEY=your_nvidia_api_key
```

Never commit API keys or other secrets to version control.

## Run the Application

Start the Streamlit interface:

```bash
uv run streamlit run streamlit_app.py
```

Open the local URL provided by Streamlit. The app uses the configured PDF at `docs/production_api_engineering.pdf`.

The original CLI is also available:

```bash
uv run python -m rag.main
```

## Run Tests

Execute the test suite:

```bash
uv run python -m unittest discover -s tests
```

## Configuration

The application uses environment-based configuration. Set `NVIDIA_API_KEY` in `.env` for local use or in the deployment environment. The configured source PDF, Chroma persistence directory, relevance threshold, embedding model, and chat model are defined in `rag/config.py`.

The default document is `docs/production_api_engineering.pdf`, the Chroma index is stored in `chroma_db/`, and the embedding model is `sentence-transformers/all-MiniLM-L6-v2`. The NVIDIA chat model is `nvidia/nemotron-3.5-lightning-30b-a3b`.

## Deployment

The project is configured for deployment as a native Python web service on Render. The `render.yaml` file defines the build and start commands; configure `NVIDIA_API_KEY` in the Render environment settings.

Render build command:

```bash
uv sync --frozen --no-dev
```

Render start command:

```bash
uv run --no-sync streamlit run streamlit_app.py \
  --server.address 0.0.0.0 \
  --server.port $PORT \
  --server.headless true
```

The application uses local persistent vector storage. On Render Free instances, the filesystem is ephemeral, so the vector index may need to be rebuilt after an instance restart.

## Current Limitations

- The application uses its configured PDF rather than accepting arbitrary user uploads.
- Local embedding-model initialization requires memory and disk resources.
- Free hosting may introduce cold-start delays.
- Retrieved context does not guarantee that every generated answer is factually correct; check answers against the cited source pages.

## Engineering Principles

The project follows a practical engineering workflow:

**Build → Run → Observe → Debug → Understand → Improve**

The implementation prioritizes simplicity, modularity, grounded retrieval, testability, and maintainability over unnecessary infrastructure.

## Project

[Repository](https://github.com/neelkRemalli/fastdocs-rag)

Author: Neelk Remalli
