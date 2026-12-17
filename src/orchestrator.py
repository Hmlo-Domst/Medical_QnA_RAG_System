import logging
import re

import config
from src.generator import MedicalGenerator, strip_think_blocks
from src.retrieval import MedicalRetriever
from src.router import MedicalRouter
from src.utils import hard_truncate, validate_source_urls

logger = logging.getLogger("MedicalRAG.Orchestrator")

INJECTION_PATTERN = re.compile(
    r"(?im)^[\s>*-]*(?:SYSTEM:|###|<\|im_start\|>|<\|im_end\|>|\[INST\]|\[/INST\]|<s>|</s>|Human:|Assistant:)"
)


class MedicalRagOrchestrator:
    def __init__(self):
        self.router = MedicalRouter()
        self.retriever = MedicalRetriever()
        self.generator = MedicalGenerator()

        self.chat_history: dict[str, list] = {}
        self.medical_history: dict[str, list] = {}

    def _sanitize_history_injection(self, text: str) -> str:
        """Strips common prompt-injection role/delimiter prefixes from history text."""
        if not text:
            return ""
        return INJECTION_PATTERN.sub("", text).strip()

    def _trim_history(self, session_id: str) -> None:
        limit = config.MAX_HISTORY_TURNS
        self.chat_history[session_id] = self.chat_history[session_id][-limit:]
        self.medical_history[session_id] = self.medical_history[session_id][-limit:]

    def handle_query_stream(self, user_query: str, session_id: str):
        """Main pipeline generator yielding (text_chunk, meta_dict) tuples."""
        try:
            safe_query = hard_truncate(user_query, config.MAX_QUERY_LENGTH)
            clean_query = re.sub(r"[^\w\s.,!?'\-+/%()=<>]", "", safe_query).strip()

            if not clean_query or not re.search(r"\w", clean_query):
                reply = (
                    "Please use text to ask your medical question. "
                    "I cannot interpret pure symbols or emojis."
                )
                yield reply, {"abstain": False, "explanation": [], "contexts": []}
                return

            self.chat_history.setdefault(session_id, [])
            self.medical_history.setdefault(session_id, [])

            med_turns = self.medical_history.get(session_id, [])[-4:]
            history_text = (
                "\n".join(f"{m['role'].capitalize()}: {m['content']}" for m in med_turns)
                if med_turns
                else "None"
            )

            route_meta = self.router.route_query(clean_query, history_text)
            track = route_meta.get("track", "OUT_OF_SCOPE")
            sanitized_query = route_meta.get("sanitized_query", "").strip()
            if track == "MEDICAL" and not sanitized_query:
                sanitized_query = clean_query

            if track == "CHITCHAT":
                reply = (
                    "Hello! I am your clinical AI assistant. "
                    "How can I help you with your medical queries today?"
                )
                self.chat_history[session_id].extend([
                    {"role": "user", "content": user_query, "track": track},
                    {"role": "assistant", "content": reply, "track": track},
                ])
                self._trim_history(session_id)
                yield reply, {"abstain": False, "explanation": [], "contexts": []}
                return

            if track == "OUT_OF_SCOPE":
                reply = (
                    "I am strictly optimised for clinical and medical queries. "
                    "I cannot assist with non-medical tasks, coding, calculations, or general requests."
                )
                self.chat_history[session_id].extend([
                    {"role": "user", "content": user_query, "track": track},
                    {"role": "assistant", "content": reply, "track": track},
                ])
                self._trim_history(session_id)
                yield reply, {"abstain": False, "explanation": [], "contexts": []}
                return

            if track == "META_MEMORY":
                sanitized_history = self._sanitize_history_injection(history_text)
                context_str = (
                    "CONTEXT: The user is asking about the conversation history. "
                    "Rely entirely on the CHAT HISTORY provided to answer."
                )
                raw_response = ""
                for token in self.generator.stream_text(context_str, sanitized_history, user_query):
                    raw_response += token
                    yield token, None

                final_reply = strip_think_blocks(raw_response)
                self.chat_history[session_id].extend([
                    {"role": "user", "content": user_query, "track": track},
                    {"role": "assistant", "content": final_reply, "track": track},
                ])
                self._trim_history(session_id)
                yield None, {"abstain": False, "explanation": [], "contexts": []}
                return

            # --- Track: MEDICAL ---
            context_str, valid_urls = self.retriever.search_and_rerank(sanitized_query)
            context_chunks = [
                chunk.strip() for chunk in context_str.split("\n---\n") if chunk.strip()
            ]
            clean_history = self._sanitize_history_injection(history_text)

            raw_response = ""
            for token in self.generator.stream_text(context_str, clean_history, sanitized_query):
                raw_response += token
                yield token, None

            final_reply = strip_think_blocks(raw_response)
            raw_json_payload = self.generator.extract_citations(context_str, final_reply)
            validated_claims = validate_source_urls(
                raw_json_payload.get("explanation", []), valid_urls
            )
            raw_json_payload["explanation"] = validated_claims
            raw_json_payload["contexts"] = context_chunks

            self.chat_history[session_id].extend([
                {"role": "user", "content": user_query, "track": track},
                {
                    "role": "assistant",
                    "content": final_reply,
                    "track": track,
                    "citations": validated_claims,
                    "abstain": bool(raw_json_payload.get("abstain", False)),
                },
            ])
            self.medical_history[session_id].extend([
                {"role": "user", "content": sanitized_query},
                {"role": "assistant", "content": final_reply},
            ])
            self._trim_history(session_id)

            yield None, raw_json_payload

        except Exception as exc:
            logger.error(f"[Orchestrator] Pipeline error: {exc}", exc_info=True)
            yield "An error occurred while processing your query. Please try again.", {
                "abstain": True,
                "explanation": [],
                "contexts": [],
            }