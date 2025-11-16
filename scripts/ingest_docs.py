import os
import sys
import pandas as pd
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.document_loaders import DataFrameLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma

# Add the project's root directory to the Python path
# This allows for absolute imports from the 'src' directory.
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, project_root)

from src.core.config import settings

def ingest_documents():
    """
    Loads documents from a CSV, chunks them, and ingests them into a ChromaDB vector store.
    """
    logging.info("Starting document ingestion process...")

    # --- 1. Load the data from the CSV file ---
    # We are using a DataFrameLoader to read the CSV into LangChain's Document format.
    try:
        csv_path = os.path.join(project_root, "data", "transcripts_all_2024-04-18_cleaned.csv")
        df = pd.read_csv(csv_path)
        # Assuming your CSV has a 'transcript' column with the text content
        # and a 'title' column for metadata. Adjust as needed.
        loader = DataFrameLoader(df, page_content_column="transcript")
        documents = loader.load()
        logging.info(f"Loaded {len(documents)} documents from the CSV file.")
    except FileNotFoundError:
        logging.error(f"Could not find the CSV file at {csv_path}. Please check the path.")
        return
    except KeyError:
        logging.error("The CSV file does not have the 'transcript' column. Please check the file.")
        return

    # --- 2. Chunk the documents for RAG ---
    # This is a critical step to break down large documents into smaller, manageable pieces.
    # We use a RecursiveCharacterTextSplitter to maintain semantic context within chunks.
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200
    )
    docs = text_splitter.split_documents(documents)
    logging.info(f"Split documents into {len(docs)} chunks.")

    # --- 3. Create the embeddings and vector store ---
    # We use a HuggingFace embedding model for this.
    embeddings = HuggingFaceEmbeddings(model_name=settings.embedding_model_name)
    
    # We use ChromaDB as the vector store and a persistent directory to store it on disk.
    persist_directory = os.path.join(project_root, settings.chroma_db_path)
    
    # Create the vector store. This process may take some time depending on the data size.
    logging.info(f"Creating ChromaDB vector store at '{persist_directory}'...")
    Chroma.from_documents(
        documents=docs,
        embedding=embeddings,
        persist_directory=persist_directory
    )
    logging.info("ChromaDB vector store created successfully!")

if __name__ == "__main__":
    import logging
    logging.basicConfig(level=logging.INFO)
    ingest_documents()