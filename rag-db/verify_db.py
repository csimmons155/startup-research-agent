from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_openai import OpenAIEmbeddings

load_dotenv()


def inspect_db():
    """
    Inspects the local database and prints out the contents.
    """
    print("--- BOOTING UP DATABASE INSPECTOR ---")

    db_path = "./rag-db/internal_db"
    embeddings = OpenAIEmbeddings(model="text-embedding-3-small")

    vector_store = Chroma(
        persist_directory=db_path,
        embedding_function=embeddings,
        collection_metadata={"hnsw:space": "cosine"},
    )

    collection = vector_store._collection
    doc_count = collection.count()
    print(f"\n[DATA] Total count of documents in collection: {doc_count}")
    if doc_count == 0:
        print("\n[DATA] Database is empty")
        return

    user_input = (
        input("How many records to inspect? (Enter 'all' or a number): ")
        .strip()
        .lower()
    )
    if user_input == "all":
        fetch_limit = doc_count
    elif user_input.isdigit():
        fetch_limit = min(int(user_input), doc_count)
    else:
        print("Invalid input. Defaulting to 3 records.")
        fetch_limit = min(3, doc_count)

    print(f"\n[DATA] Fetching {fetch_limit} documents...")
    results = collection.get(limit=fetch_limit)

    for i in range(len(results["ids"])):
        print(f"\n[RECORD {i + 1}]")
        print(f"ID: {results['ids'][i]}")
        print(f"METADATA: {results['metadatas'][i]}")

        # Truncate the document text to 100 characters and print
        raw_text = results["documents"][i]
        short_text = raw_text[:100].replace("\n", " ")
        print(f"DOCUMENT: {short_text}...")


if __name__ == "__main__":
    inspect_db()
