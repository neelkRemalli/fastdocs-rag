import os
from pathlib import Path

from dotenv import load_dotenv
from langchain_nvidia_ai_endpoints import ChatNVIDIA
from langchain_huggingface import HuggingFaceEmbeddings

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")

# API KEYS
NVIDIA_API_KEY = os.getenv("NVIDIA_API_KEY")

if not NVIDIA_API_KEY or not NVIDIA_API_KEY.strip():
    raise ValueError("Missing NVIDIA_API_KEY. Check your .env file.")

# CONFIGURATION
PDF_PATH = BASE_DIR / "docs" / "production_api_engineering.pdf"
PERSIST_DIR = BASE_DIR / "chroma_db"

RELEVANCE_THRESHOLD = 0.3

# EMBEDDING MODEL
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# CHAT MODEL
llm = ChatNVIDIA(
    model="nvidia/nemotron-3.5-lightning-30b-a3b",
    max_tokens=2048,
    reasoning_budget=1024,
)

# SYSTEM PROMPT
SYSTEM_PROMPT = (
    "You are a precise assistant. Answer the user's question using ONLY the "
    "provided context. Cite page numbers in square brackets like [page 3]. "
    "If the answer is not in the context, state that you don't know."
)
