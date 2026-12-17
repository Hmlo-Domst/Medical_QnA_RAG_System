import logging

from langchain_core.messages import SystemMessage
from langchain_core.prompts import ChatPromptTemplate
from langchain_groq import ChatGroq

import config
from src.utils import parse_json_safe

logger = logging.getLogger("MedicalRAG.Router")

VALID_TRACKS = {"MEDICAL", "META_MEMORY", "CHITCHAT", "OUT_OF_SCOPE"}


class MedicalRouter:
    def __init__(self):
        self.llm = ChatGroq(
            model=config.ROUTER_MODEL,
            temperature=0.0,
            model_kwargs={"response_format": {"type": "json_object"}},
        )

        self.prompt = ChatPromptTemplate.from_messages([
            SystemMessage(content=config.ROUTER_SYSTEM_POLICY),
            ("human", "=== HISTORY ===\n{history}\n\n=== USER QUERY ===\n{query}"),
        ])

    def route_query(self, user_query: str, history_context: str) -> dict:
        """Classifies and sanitizes the query with a fail-secure OUT_OF_SCOPE fallback."""
        logger.info(f"[Router] Analyzing input: '{user_query[:80]}'")
        fallback = {"track": "OUT_OF_SCOPE", "sanitized_query": ""}

        try:
            messages = self.prompt.format_messages(history=history_context, query=user_query)
            raw_response = self.llm.invoke(messages)
            parsed = parse_json_safe(raw_response.content, fallback)

            track = str(parsed.get("track", "OUT_OF_SCOPE")).upper().strip()
            if track not in VALID_TRACKS:
                logger.warning(f"[Router] Unrecognized track '{track}'; falling back to OUT_OF_SCOPE.")
                track = "OUT_OF_SCOPE"

            sanitized = parsed.get("sanitized_query", "")
            sanitized_query = sanitized.strip() if isinstance(sanitized, str) else ""

            result = {"track": track, "sanitized_query": sanitized_query}
            logger.info(
                f"[Router] Decision -> Track: {result['track']} | "
                f"Clean Query: '{result['sanitized_query'][:80]}'"
            )
            return result

        except Exception as exc:
            logger.error(f"[Router] Exception during routing: {exc}", exc_info=True)
            return fallback.copy()