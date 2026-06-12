import os
import logging
from dotenv import load_dotenv
from qdrant_client import QdrantClient
from sentence_transformers import CrossEncoder

load_dotenv()
logger = logging.getLogger("MedicalRAG.Retrieval")

class MedicalRetriever:
    def __init__(self):
        self.qdrant = QdrantClient(
            url=os.getenv("QDRANT_URL"),
            api_key=os.getenv("QDRANT_API_KEY"),
        )
        self.qdrant.set_model("BAAI/bge-small-en-v1.5")

        # Load local cross-encoder (Singleton pattern)
        logger.info("Loading local BAAI Reranker...")
        self.reranker = CrossEncoder("BAAI/bge-reranker-base")
        self.collection_name = "medical_qna"

    def search_and_rerank(self, resolved_query: str, top_k=10, rerank_k=3) -> tuple[str, set]:
        # 1. Fetch Top-10 Oversampled Documents
        raw_results = self.qdrant.query(
            collection_name=self.collection_name,
            query_text=resolved_query,
            limit=top_k,
        )

        if not raw_results:
            return "No relevant clinical context found.", set()

        # 2. Extract texts and cross-score
        docs = [point.metadata.get("document", "") for point in raw_results]
        pairs = [[resolved_query, doc[:512]] for doc in docs]

        scores = self.reranker.predict(pairs)

        # 3. Sort by cross-attention score
        scored_docs = sorted(zip(scores, raw_results), key=lambda x: x[0], reverse=True)
        top_chunks = [result for score, result in scored_docs[:rerank_k]]

        # 4. Format context and collect valid URLs
        context_list = []
        valid_urls = set()

        for point in top_chunks:
            url = point.metadata.get("url", "unknown_source")
            valid_urls.add(url)
            doc_text = point.metadata.get("document", "")
            context_list.append(f"[Source: {url}]\n{doc_text}")

        return "\n---\n".join(context_list), valid_urls