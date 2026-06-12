import asyncio
from src.router import MedicalRouter
from src.retrieval import MedicalRetriever
from src.generator import MedicalGenerator
from src.utils import parse_json_safe, validate_source_urls

class MedicalRagOrchestrator:
    def __init__(self):
        self.router = MedicalRouter()
        self.retriever = MedicalRetriever()
        self.generator = MedicalGenerator()

        # Memory Dictionary
        self.chat_history: dict[str, list] = {}

    def _get_history_text(self, session_id: str) -> str:
        history = self.chat_history.get(session_id, [])[-4:]
        if not history: return "None"
        return "\n".join([f"{msg['role'].capitalize()}: {msg['content']}" for msg in history])

    async def handle_query_stream(self, user_query: str, session_id: str):
        """Async generator yielding (UI_text_chunk, None) then finally (None, Metadata_Dict)"""

        if session_id not in self.chat_history:
            self.chat_history[session_id] = []

        history_text = self._get_history_text(session_id)

        # 1. Routing
        route_meta = await self.router.route_query(user_query, history_text)
        track = route_meta["track"]

        # Handle Static Tracks
        if track == "CHITCHAT":
            reply = "Hello! I am your clinical RAG assistant. Please ask any medical-related queries."
            self.chat_history[session_id].extend([
                {"role": "user", "content": user_query},
                {"role": "assistant", "content": reply}
            ])
            yield reply, {"abstain": False, "explanation": []}
            return

        if track == "OUT_OF_SCOPE":
            reply = "I am strictly optimized for clinical queries and cannot assist with this request."
            self.chat_history[session_id].extend([
                {"role": "user", "content": user_query},
                {"role": "assistant", "content": reply}
            ])
            yield reply, {"abstain": True, "explanation": []}
            return

        # 2. Medical Track: Retrieval
        resolved_query = route_meta["resolved_query"]
        context_str, valid_urls = await asyncio.to_thread(
            self.retriever.search_and_rerank, resolved_query
        )

        # 3. Async Generation & Interception
        full_text_response = ""
        json_buffer = ""
        is_parsing_json = False

        async for token in self.generator.stream_synthesis(context_str, history_text, resolved_query):
            if "===CITATIONS===" in token:
                is_parsing_json = True
                continue

            if is_parsing_json:
                json_buffer += token
            else:
                full_text_response += token
                yield token, None # Send text to Streamlit UI immediately

        # 4. Final Processing
        raw_json_payload = parse_json_safe(json_buffer, fallback={"abstain": False, "explanation": []})

        # Validate URLs against Qdrant metadata
        validated_claims = validate_source_urls(raw_json_payload.get("explanation", []), valid_urls)
        raw_json_payload["explanation"] = validated_claims

        # Save to memory
        self.chat_history[session_id].extend([
            {"role": "user", "content": user_query},
            {"role": "assistant", "content": full_text_response.strip()}
        ])

        # Yield the final metadata dict to Streamlit
        yield None, raw_json_payload