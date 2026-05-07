import hashlib
import json
import os

from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_openai import OpenAIEmbeddings

load_dotenv()


def generate_doc_id(company_name: str) -> str:
    """
    Generates a unique document ID hash based on the company name.
    """
    clean_name = company_name.lower().strip()
    hash_object = hashlib.sha256(clean_name.encode("utf-8"))
    return hash_object.hexdigest()


def upsert_private_db():
    """
    Builds the private vector database using OpenAI embeddings and Chroma.
    """

    print("--- BOOTING VECTOR INGESTION ENGINE ---")

    embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
    db_path = "./rag-db/internal_db"

    # Connect to the local Chroma database (or create it if it doesn't exist)
    # Added local database to hard drive via 'persist_directory' so that the executor can access it
    # Added cosine similarity to get normalized percentage scores instead of euclidean distance
    # when comparing similarity between given task + context and a record value in the executor node
    print("Connecting to Chroma database...")
    vector_store = Chroma(
        persist_directory=db_path,
        embedding_function=embeddings,
        collection_metadata={"hnsw:space": "cosine"},
    )

    # Load external dataset
    data_file = "./rag-db/startup_data.json"
    if not os.path.exists(data_file):
        raise FileNotFoundError(f"{data_file} not found.")

    with open(data_file, "r") as f:
        raw_data = json.load(f)

    # Convert raw data to LangChain Document objects
    documents = []
    doc_ids = []

    for item in raw_data:
        # Format the JSON into a readable string so that the downstream LLM
        # doesn't waste tokens deciphering braces and quotation marks
        content = (
            f"COMPANY: {item['company']}\n"
            f"LOCATION: {item['location']}\n"
            f"FUNDING: {item['funding']}\n"
            f"KEY INVESTORS: {item['investors']}\n"
            f"STRATEGIC MOAT: {item['moat']}\n"
        )

        metadata = {"source": item["source_type"], "company_name": item["company"]}

        documents.append(Document(page_content=content, metadata=metadata))

        unique_id = generate_doc_id(item["company"])
        doc_ids.append(unique_id)

    print(f"Loaded {len(documents)} records from file: '{data_file}'")
    print("Vectorizing and saving to local database...")

    # The 'ids' parameter ensures that each document is uniquely identified by its ID
    # so that updates to the database do not overwrite existing entries
    vector_store.add_documents(
        documents=documents,
        ids=doc_ids,
    )

if __name__ == "__main__":
    upsert_private_db()
