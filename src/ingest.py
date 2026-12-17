import os
from pathlib import Path
import time
import uuid
from dotenv import load_dotenv
from fastembed import TextEmbedding
import pandas as pd
from qdrant_client import QdrantClient, models

import config

REQUIRED_CSV_COLUMNS = {"chunk_id", "chunk_text", "topic", "focus", "qtype", "question", "url"}


def _to_qdrant_id(chunk_id: str) -> str:
    """Converts a deterministic hex string into a deterministic UUID string for Qdrant."""
    cleaned = "".join(ch for ch in str(chunk_id) if ch in "0123456789abcdefABCDEF")
    if len(cleaned) >= 32:
        return str(uuid.UUID(hex=cleaned[:32]))
    return str(uuid.uuid5(uuid.NAMESPACE_DNS, str(chunk_id)))


def run_database_ingestion(
        processed_csv_path: str,
        collection_name: str = config.COLLECTION_NAME,
        batch_size: int = 64,
):
    """Embeds chunked medical Q&A records with FastEmbed and upserts them into Qdrant."""
    load_dotenv()

    qdrant_url = os.getenv("QDRANT_URL")
    qdrant_api_key = os.getenv("QDRANT_API_KEY")
    force_reindex = os.getenv("QDRANT_FORCE_REINDEX", "false").lower() == "true"

    if not qdrant_url or not qdrant_api_key:
        raise ValueError("Missing QDRANT_URL or QDRANT_API_KEY in environment.")

    csv_file = Path(processed_csv_path).resolve()
    if not csv_file.exists():
        raise FileNotFoundError(f"Staging file missing at '{csv_file}'. Run preprocessing first.")

    df = pd.read_csv(csv_file).fillna("")
    missing_cols = REQUIRED_CSV_COLUMNS - set(df.columns)
    if missing_cols:
        raise ValueError(f"Missing required columns in '{csv_file}': {sorted(missing_cols)}")

    print(f"Initializing FastEmbed model: '{config.EMBEDDING_MODEL}'...")
    embedder = TextEmbedding(model_name=config.EMBEDDING_MODEL)
    sample_vec = next(iter(embedder.embed(["dimension check"])))
    vector_size = len(sample_vec)

    client = QdrantClient(url=qdrant_url, api_key=qdrant_api_key, timeout=60)

    existing_collections = {col.name for col in client.get_collections().collections}
    if collection_name in existing_collections and force_reindex:
        print(f"QDRANT_FORCE_REINDEX=true: recreating collection '{collection_name}'.")
        client.delete_collection(collection_name=collection_name)
        existing_collections.discard(collection_name)

    if collection_name not in existing_collections:
        client.create_collection(
            collection_name=collection_name,
            vectors_config=models.VectorParams(size=vector_size, distance=models.Distance.COSINE),
        )
        print(f"Created collection '{collection_name}' (dim={vector_size}, cosine).")
    else:
        print(f"Collection '{collection_name}' already exists. Resuming/upserting chunks...")

    total_records = len(df)
    for i in range(0, total_records, batch_size):
        batch_df = df.iloc[i : i + batch_size]
        documents = batch_df["chunk_text"].tolist()
        raw_ids = batch_df["chunk_id"].tolist()
        metadata_payloads = batch_df[["topic", "focus", "qtype", "question", "url"]].to_dict(
            orient="records"
        )

        vectors = [vec.tolist() for vec in embedder.embed(documents)]
        points = [
            models.PointStruct(
                id=_to_qdrant_id(raw_id),
                vector=vec,
                payload={**meta, "document": doc, "chunk_id": raw_id},
            )
            for raw_id, doc, vec, meta in zip(raw_ids, documents, vectors, metadata_payloads)
        ]

        for attempt in range(1, 4):
            try:
                client.upsert(collection_name=collection_name, points=points, wait=True)
                break
            except Exception as exc:
                if attempt < 3:
                    wait_s = attempt * 2.0
                    print(
                        f"Upsert attempt {attempt}/3 on batch [{i}:{min(i + batch_size, total_records)}] "
                        f"failed ({exc}); retrying in {wait_s:.1f}s..."
                    )
                    time.sleep(wait_s)
                else:
                    raise

        print(f"Indexed [{min(i + batch_size, total_records)}/{total_records}] chunks.")

    print(f"Ingestion complete -> Collection: '{collection_name}' ({total_records} chunks).")


if __name__ == "__main__":
    run_database_ingestion(str(config.DATA_DIR / "chunked_medical_qna.csv"), config.COLLECTION_NAME)