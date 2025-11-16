import os
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

# --- Model Configuration ---
RAG_MODEL_NAME = "mistral:7b-instruct"  # Ollama Model Name
SUMMARY_MODEL_NAME = "mistral:7b-instruct" # Ollama Model Name
EMBEDDING_MODEL_NAME = os.getenv("EMBEDDING_MODEL_NAME") # HuggingFace Model for Embeddings

# --- Database Configuration ---
DATABASE_URL = os.getenv("DATABASE_URL")

# --- ChromaDB Configuration ---
CHROMA_PATH = "D:/nutritionfacts_chat/chroma_db"
#KNOWLEDGE_BASE_DIR = "knowledge_base"

# --- LLM Constants ---
MAX_PROGRESS_SUMMARY_TOKENS = 500
MAX_CHAT_HISTORY_TURNS = 5
MAX_PROGRESS_HISTORY_WEEKS = 6
RETRIEVER_K = 5 # Add a constant for 'k'
# --- API Keys ---
HUGGINGFACEHUB_API_TOKEN = os.getenv("HUGGINGFACEHUB_API_TOKEN")

if not HUGGINGFACEHUB_API_TOKEN:
    print("Warning: HUGGINGFACEHUB_API_TOKEN not set in .env file.")