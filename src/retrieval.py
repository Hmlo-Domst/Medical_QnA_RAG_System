import os
import logging
from dotenv import load_dotenv
from qdrant_client import QdrantClient
from sentence_transformers import CrossEncoder
import config

load_dotenv()
logger = logging.getLogger("MedicalRAG.Retrieval")

# Module-level singleton: prevents repeated disk reads and model download thrashing
# across multiple MedicalRetriever instantiations (e.g., Streamlit reruns).
_RERANKER_INSTANCE = None


def get_reranker() -> CrossEncoder:
    """Returns the cached CrossEncoder singleton, loading it once on first call."""
    global _RERANKER_INSTANCE
    if _RERANKER_INSTANCE is None:
        logger.info(f"Loading CrossEncoder reranker: {config.RERANKER_MODEL}")
        _RERANKER_INSTANCE = CrossEncoder(config.RERANKER_MODEL)
    return _RERANKER_INSTANCE


class MedicalRetriever:
    def __init__(self):
        self.qdrant = QdrantClient(
            url=os.getenv("QDRANT_URL"),
            api_key=os.getenv("QDRANT_API_KEY"),
        )
        self.qdrant.set_model(config.EMBEDDING_MODEL)
        self.collection_name = config.COLLECTION_NAME

        # Retrieve the cached singleton — does not reload model on each instantiation
        self.reranker = get_reranker()

    def search_and_rerank(self, resolved_query: str) -> tuple[str, set]:
        """
        Two-stage retrieval pipeline:
        Stage 1 — Dense vector search via Qdrant (broad candidate set, top RETRIEVAL_TOP_K).
        Stage 2 — Cross-encoder reranking to select the most relevant top RERANK_TOP_K chunks.

        Returns:
            context_str: Formatted string of top chunks with source URLs for the generator.
            valid_urls:  Set of verified source URLs for citation validation.
        """
        raw_results = self.qdrant.query(
            collection_name=self.collection_name,
            query_text=resolved_query,
            limit=config.RETRIEVAL_TOP_K,
        )

        if not raw_results:
            logger.warning(f"[Retriever] No results from Qdrant for query: '{resolved_query[:80]}'")
            return "No relevant clinical context found.", set()

        # Build (doc_text, point) tuples — keeps metadata association intact through reranking
        # Single-pass construction avoids creating an intermediate list before filtering
        valid_docs = []
        for point in raw_results:
            if hasattr(point, "document") and point.document and point.document.strip():
                valid_docs.append((point.document, point))
            elif hasattr(point, "payload") and point.payload:
                doc = point.payload.get("document", "")
                if doc.strip():
                    valid_docs.append((doc, point))

        if not valid_docs:
            logger.warning("[Retriever] All retrieved documents were empty after filtering.")
            return "No relevant clinical context found.", set()

        # Delegate tokenization and truncation to the CrossEncoder's own tokenizer.
        # Passing full doc text is correct — the model handles max_length internally.
        pairs = [[resolved_query, doc] for doc, _ in valid_docs]
        scores = self.reranker.predict(pairs, show_progress_bar=True,batch_size=32)

        scored_docs = sorted(zip(scores, valid_docs), key=lambda x: x[0], reverse=True)
        top_chunks = [result for _, result in scored_docs[:config.RERANK_TOP_K]]

        context_list = []
        valid_urls: set = set()

        for doc_text, point in top_chunks:
            # Dynamically handle both FastEmbed QueryResponse and standard ScoredPoint schemas
            if hasattr(point, "metadata") and point.metadata:
                url = point.metadata.get("url", "unknown_source")
            elif hasattr(point, "payload") and point.payload:
                url = point.payload.get("url", "unknown_source")
            else:
                url = "unknown_source"

            valid_urls.add(url)
            context_list.append(f"[Source: {url}]\n{doc_text.strip()}")

        logger.info(f"[Retriever] Returning {len(top_chunks)} reranked chunks from {len(valid_urls)} sources.")
        return "\n---\n".join(context_list), valid_urls
