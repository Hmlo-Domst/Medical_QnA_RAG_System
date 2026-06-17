import logging
import re
import config
from src.router import MedicalRouter
from src.retrieval import MedicalRetriever
from src.generator import MedicalGenerator
from src.utils import hard_truncate, validate_source_urls

logger = logging.getLogger("MedicalRAG.Orchestrator")


class MedicalRagOrchestrator:
    def __init__(self):
        self.router    = MedicalRouter()
        self.retriever = MedicalRetriever()
        self.generator = MedicalGenerator()

        # Dual-track memory layout:
        # chat_history    — complete log of ALL turns (UI rendering)
        # medical_history — MEDICAL turns only (router context window)
        # Separation avoids O(n) filtering and prevents chitchat/OOS from
        # polluting the clinical context passed to the router on each query.
        self.chat_history:    dict[str, list] = {}
        self.medical_history: dict[str, list] = {}

    # -------------------------------------------------------------------------
    # Private: History Injection Sanitizer
    # -------------------------------------------------------------------------
    def _sanitize_history_injection(self, text: str) -> str:
        """
        Strips common prompt injection delimiters from history text before
        passing it into any generator prompt. Blocks persistent injection vectors
        that survive the router by embedding payloads in earlier turns.

        Patterns covered:
        - OpenAI/Groq system role markers: SYSTEM:
        - Markdown heading hijack: ###
        - ChatML delimiters: <|im_start|>, <|im_end|>
        - Llama instruction delimiters: [INST], [/INST]
        - Sequence boundary tokens: <s>, </s>
        - Role-play framing: Human:, Assistant:
        """
        if not text:
            return ""
        return re.sub(
            r"(SYSTEM:|###|<\|im_start\|>|<\|im_end\|>|\[INST\]|\[/INST\]|<s>|</s>|Human:|Assistant:)",
            "",
            text,
            flags=re.IGNORECASE
        ).strip()

    # -------------------------------------------------------------------------
    # Public: Main Streaming Entry Point
    # -------------------------------------------------------------------------
    def handle_query_stream(self, user_query: str, session_id: str):
        """
        Main pipeline generator. Yields (text_chunk, meta_dict) tuples:
        - During streaming: yields (token_str, None)
        - On completion:    yields (None, final_metadata_dict)
        - On error:         yields (error_message_str, abstain_dict)
        """
        try:
            # --- Step 1: Input Sanitization ---

            # Hard truncation: prevents token-draining via oversized inputs
            safe_query = hard_truncate(user_query, config.MAX_QUERY_LENGTH)

            # Symbol strip: removes emojis and special chars that can confuse the router.
            # Hyphen placed at end of character class to avoid range interpretation.
            clean_query = re.sub(r"[^\w\s.,!?'\-]", "", safe_query).strip()

            if not clean_query:
                reply = "Please use text to ask your medical question. I cannot interpret pure symbols or emojis."
                yield reply, {"abstain": False, "explanation": []}
                return

            # --- Step 2: Session Initialization ---
            if session_id not in self.chat_history:
                self.chat_history[session_id] = []
            if session_id not in self.medical_history:
                self.medical_history[session_id] = []

            # --- Step 3: Build History Context ---
            # O(1) slice from pre-filtered medical_history (no scan needed)
            med_turns    = self.medical_history.get(session_id, [])[-4:]
            history_text = (
                "\n".join(f"{m['role'].capitalize()}: {m['content']}" for m in med_turns)
                if med_turns else "None"
            )

            # --- Step 4: Route Query ---
            route_meta      = self.router.route_query(clean_query, history_text)
            track           = route_meta.get("track", "OUT_OF_SCOPE")
            sanitized_query = route_meta.get("sanitized_query", clean_query).strip() or clean_query

            # ── Track: CHITCHAT ──────────────────────────────────────────────
            if track == "CHITCHAT":
                reply = "Hello! I am your clinical AI assistant. How can I help you with your medical queries today?"
                self.chat_history[session_id].extend([
                    {"role": "user",      "content": user_query, "track": track},
                    {"role": "assistant", "content": reply,      "track": track},
                ])
                yield reply, {"abstain": False, "explanation": []}
                return

            # ── Track: OUT_OF_SCOPE ──────────────────────────────────────────
            if track == "OUT_OF_SCOPE":
                reply = (
                    "I am strictly optimised for clinical and medical queries. "
                    "I cannot assist with non-medical tasks, coding, calculations, or general requests."
                )
                self.chat_history[session_id].extend([
                    {"role": "user",      "content": user_query, "track": track},
                    {"role": "assistant", "content": reply,      "track": track},
                ])
                yield reply, {"abstain": False, "explanation": []}
                return

            # ── Track: META_MEMORY ───────────────────────────────────────────
            if track == "META_MEMORY":
                # FIX: Sanitize history before injecting into the generator prompt.
                # Prevents persistent injection payloads embedded in earlier turns
                # from re-executing via the META_MEMORY path.
                sanitized_history = self._sanitize_history_injection(history_text)
                context_str       = (
                    "CONTEXT: The user is asking about the conversation history. "
                    "Rely entirely on the CHAT HISTORY provided to answer."
                )
                full_text_response = ""
                for token in self.generator.stream_text(context_str, sanitized_history, sanitized_query):
                    full_text_response += token
                    yield token, None

                self.chat_history[session_id].extend([
                    {"role": "user",      "content": user_query,                "track": track},
                    {"role": "assistant", "content": full_text_response.strip(), "track": track},
                ])
                yield None, {"abstain": False, "explanation": []}
                return

            # ── Track: MEDICAL ───────────────────────────────────────────────

            # Step 5: Retrieval + Reranking
            context_str, valid_urls = self.retriever.search_and_rerank(sanitized_query)

            # Step 6: FIX — Sanitize history before MEDICAL generation too.
            # The injection guard must apply to all generator calls, not only META_MEMORY.
            clean_history = self._sanitize_history_injection(history_text)

            # Step 7: Pass 1 — Stream clinical prose to UI
            full_text_response = ""
            for token in self.generator.stream_text(context_str, clean_history, sanitized_query):
                full_text_response += token
                yield token, None

            # Step 8: Pass 2 — Extract structured citations
            raw_json_payload  = self.generator.extract_citations(context_str, full_text_response)
            validated_claims  = validate_source_urls(raw_json_payload.get("explanation", []), valid_urls)
            raw_json_payload["explanation"] = validated_claims

            # Step 9: Persist to both memory tracks
            self.chat_history[session_id].extend([
                {"role": "user", "content": user_query, "track": track},
                {
                    "role":      "assistant",
                    "content":   full_text_response.strip(),
                    "track":     track,
                    "citations": validated_claims,
                    "abstain":   raw_json_payload.get("abstain", False),
                },
            ])
            # FIX: Store sanitized_query (pronoun-resolved, spell-corrected) in medical_history,
            # NOT clean_query (raw emoji-stripped). This ensures future pronoun resolution
            # by the router uses the clean, unambiguous version of the user's intent.
            self.medical_history[session_id].extend([
                {"role": "user",      "content": sanitized_query},
                {"role": "assistant", "content": full_text_response.strip()},
            ])

            yield None, raw_json_payload

        except Exception as exc:
            logger.error(f"[Orchestrator] Pipeline error: {exc}", exc_info=True)
            yield "An error occurred while processing your query. Please try again.", {
                "abstain": True,
                "explanation": [],
            }
