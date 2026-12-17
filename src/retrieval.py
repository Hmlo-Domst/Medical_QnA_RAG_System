import logging
import os

from dotenv import load_dotenv
from fastembed import TextEmbedding
from qdrant_client import QdrantClient
from sentence_transformers import CrossEncoder

import config

load_dotenv()
logger = logging.getLogger("MedicalRAG.Retrieval")

_RERANKER_INSTANCE = None
_EMBEDDER_INSTANCE = None


def get_reranker() -> CrossEncoder:
    """Returns a cached CrossEncoder singleton."""
    global _RERANKER_INSTANCE
    if _RERANKER_INSTANCE is None:
        logger.info(f"Loading CrossEncoder reranker: {config.RERANKER_MODEL}")
        _RERANKER_INSTANCE = CrossEncoder(config.RERANKER_MODEL)
    return _RERANKER_INSTANCE


def get_embedder() -> TextEmbedding:
    """Returns a cached FastEmbed TextEmbedding singleton."""
    global _EMBEDDER_INSTANCE
    if _EMBEDDER_INSTANCE is None:
        logger.info(f"Loading FastEmbed model: {config.EMBEDDING_MODEL}")
        _EMBEDDER_INSTANCE = TextEmbedding(model_name=config.EMBEDDING_MODEL)
    return _EMBEDDER_INSTANCE


def _extract_doc_and_url(point) -> tuple[str, str]:
    """Extracts chunk text and source URL from a Qdrant ScoredPoint."""
    payload = getattr(point, "payload", None) or {}
    if not isinstance(payload, dict):
        payload = {}

    raw_doc = payload.get("document") or payload.get("chunk_text") or ""
    doc_text = raw_doc.strip() if isinstance(raw_doc, str) else ""

    raw_url = payload.get("url")
    url = raw_url.strip() if isinstance(raw_url, str) and raw_url.strip() else "unknown_source"
    return doc_text, url


class MedicalRetriever:
    def __init__(self):
        self.qdrant = QdrantClient(
            url=os.getenv("QDRANT_URL"),
            api_key=os.getenv("QDRANT_API_KEY"),
        )
        self.embedder = get_embedder()
        self.collection_name = config.COLLECTION_NAME
        self.reranker = get_reranker()

    def search_and_rerank(self, resolved_query: str) -> tuple[str, set]:
        """Embeds query with FastEmbed, queries Qdrant, and reranks with CrossEncoder."""
        query_vector = next(iter(self.embedder.embed([resolved_query]))).tolist()

        response = self.qdrant.query_points(
            collection_name=self.collection_name,
            query=query_vector,
            limit=config.RETRIEVAL_TOP_K,
            with_payload=True,
        )
        raw_results = getattr(response, "points", response) or []

        if not raw_results:
            logger.warning(f"[Retriever] No results for query: '{resolved_query[:80]}'")
            return "No relevant clinical context found.", set()

        valid_docs = []
        for point in raw_results:
            doc_text, url = _extract_doc_and_url(point)
            if doc_text:
                valid_docs.append((doc_text, url))

        if not valid_docs:
            logger.warning("[Retriever] All retrieved points lacked non-empty text.")
            return "No relevant clinical context found.", set()

        pairs = [[resolved_query, doc] for doc, _ in valid_docs]
        scores = self.reranker.predict(pairs, show_progress_bar=False, batch_size=32)

        scored_docs = sorted(zip(scores, valid_docs), key=lambda x: x[0], reverse=True)
        top_chunks = [item for _, item in scored_docs[: config.RERANK_TOP_K]]

        context_list = []
        valid_urls: set = set()

        for doc_text, url in top_chunks:
            if url != "unknown_source":
                valid_urls.add(url)
            source_label = url if url != "unknown_source" else "unlisted"
            context_list.append(f"[Source: {source_label}]\n{doc_text}")

        logger.info(
            f"[Retriever] Returning {len(top_chunks)} reranked chunks from {len(valid_urls)} verified URLs."
        )
        return "\n---\n".join(context_list), valid_urls