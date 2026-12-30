import os
from pathlib import Path

from dotenv import load_dotenv
from langchain_nvidia_ai_endpoints import ChatNVIDIA
from langchain_voyageai import VoyageAIEmbeddings

load_dotenv()

# API KEYS
VOYAGE_API_KEY = os.getenv("VOYAGE_API_KEY")
NVIDIA_API_KEY = os.getenv("NVIDIA_API_KEY")

if not VOYAGE_API_KEY or not NVIDIA_API_KEY:
    raise ValueError("Missing API keys. Check your .env file.")

# CONFIGURATION
BASE_DIR = Path(__file__).resolve().parent.parent

PDF_PATH = BASE_DIR / "docs" / "production_api_engineering.pdf"
PERSIST_DIR = BASE_DIR / "chroma_db"

RELEVANCE_THRESHOLD = 0.3

# EMBEDDING MODEL
embeddings = VoyageAIEmbeddings(
    model="voyage-4-lite"
)

# CHAT MODEL
llm = ChatNVIDIA(
    model="nvidia/nemotron-3.5-lightning-30b-a3b"
)

# SYSTEM PROMPT
SYSTEM_PROMPT = (
    "You are a precise assistant. Answer the user's question using ONLY the "
    "provided context. Cite page numbers in square brackets like [page 3]. "
    "If the answer is not in the context, state that you don't know."
)
