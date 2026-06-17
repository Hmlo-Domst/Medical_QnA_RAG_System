import os
import pandas as pd
from dotenv import load_dotenv
from qdrant_client import QdrantClient
import config

def run_database_ingestion(processed_csv_path: str, collection_name: str = "medical_qna"):
    """
    Connects to Qdrant Cloud, initializes a collection with a server-side
    embedding model, and handles the idempotent batch uploading of text payloads.
    """
    print("Loading environment configuration and hidden secret keys...")
    load_dotenv()

    qdrant_url = os.getenv("QDRANT_URL")
    qdrant_api_key = os.getenv("QDRANT_API_KEY")
    # Safeguard against accidental production database wipes
    force_reindex = os.getenv("QDRANT_FORCE_REINDEX", "false").lower() == "true"

    if not qdrant_url or not qdrant_api_key:
        raise ValueError("Missing QDRANT_URL or QDRANT_API_KEY in your .env file. Please check your setup.")

    # 1. Initialize Secure Cloud Database Client Connection
    print("Connecting to your remote Qdrant Cloud Free-Tier Cluster...")
    client = QdrantClient(
        url=qdrant_url,
        api_key=qdrant_api_key
    )

    # 2. Configure Qdrant's Internal FastEmbed Machine Learning Model
    print(f"Configuring Qdrant Inference Engine to use model: '{config.EMBEDDING_MODEL}'")
    client.set_model(config.EMBEDDING_MODEL)

    print(f"Checking if collection '{collection_name}' exists...")
    collections_response = client.get_collections()
    existing_collections = [col.name for col in collections_response.collections]

    if collection_name in existing_collections:
        if not force_reindex:
            print(f"Collection '{collection_name}' already exists in your Qdrant cluster.")
            return
        else:
            print(f"Found existing collection '{collection_name}' with QDRANT_FORCE_REINDEX=true.")
            client.delete_collection(collection_name=collection_name)

    print(f"Initializing a brand-new storage collection: '{collection_name}'...")

    # Fully closed structural execution for collection provisioning
    client.create_collection(
        collection_name=collection_name,
        vectors_config=client.get_fastembed_vector_params()
    )
    print(f"Collection '{collection_name}' created successfully with optimized fastembed schema.")

    # 4. Load the Preprocessed Staging CSV File
    print(f"Reading clean preprocessed text chunks from: {processed_csv_path}")
    if not os.path.exists(processed_csv_path):
        raise FileNotFoundError(f"Staging file missing at '{processed_csv_path}'. Please run your preprocessing script first.")

    df = pd.read_csv(processed_csv_path)
    df = df.fillna("") # Ultimate null-safety fallback
    total_records = len(df)

    # 5. Execute Batch Streaming Upload Loop
    batch_size = 256
    print(f"Initializing batch data stream to cloud ({total_records} total points, chunks of {batch_size})...")

    for i in range(0, total_records, batch_size):
        batch_df = df.iloc[i : i + batch_size]

        documents = batch_df['chunk_text'].tolist()
        ids = batch_df['chunk_id'].tolist()

        metadata_payloads = batch_df[[
            'topic', 'focus', 'qtype', 'question', 'url'
        ]].to_dict(orient="records")

        # Ship the complete batch pack directly over the network to Qdrant Cloud
        client.add(
            collection_name=collection_name,
            documents=documents,
            metadata=metadata_payloads,
            ids=ids,
        )

        current_uploaded = min(i + batch_size, total_records)
        print(f"Progress Matrix: [{current_uploaded}/{total_records}] data points successfully indexed.")

    print("\n" + "="*50)
    print("DATABASE INGESTION MODULE COMPLETED SUCCESSFULLY!")
    print(f"• Target Cluster:     {qdrant_url}")
    print(f"• Active Collection:  {collection_name}")
    print(f"• Uploaded Passways:  {total_records} clean semantic points mapped.")
    print("="*50 + "\n")

if __name__ == "__main__":
    PROCESSED_DATA_FILE = "../data/chunked_medical_qna.csv"
    TARGET_COLLECTION = "medical_qna"

    run_database_ingestion(PROCESSED_DATA_FILE, TARGET_COLLECTION)