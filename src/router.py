import logging
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from src.utils import parse_json_safe
import config

logger = logging.getLogger("MedicalRAG.Router")


class MedicalRouter:
    def __init__(self):
        # FIX: Uses dedicated ROUTER_MODEL (fast, lightweight) instead of GENERATOR_MODEL.
        # This provides model isolation, independent rate-limit quota, and faster classification.
        self.llm = ChatGroq(
            model=config.ROUTER_MODEL,
            temperature=0.0,
            model_kwargs={"response_format": {"type": "json_object"}}
        )

        self.prompt = ChatPromptTemplate.from_messages([
            ("system", config.ROUTER_SYSTEM_POLICY),
            ("human", "=== HISTORY ===\n{history}\n\n=== USER QUERY ===\n{query}")
        ])

    def route_query(self, user_query: str, history_context: str) -> dict:
        """
        Executes the routing and semantic sanitization policy.
        Returns a dict with 'track' and 'sanitized_query' keys.
        Falls back to OUT_OF_SCOPE on any failure (fail-secure posture).
        """
        logger.info(f"[Router] Analyzing input: '{user_query[:80]}'")

        # Fail-secure fallback: default to OUT_OF_SCOPE on any LLM or parse failure
        fallback = {"track": "OUT_OF_SCOPE", "sanitized_query": ""}

        try:
            messages = self.prompt.format_messages(history=history_context, query=user_query)
            raw_response = self.llm.invoke(messages)
            result = parse_json_safe(raw_response.content, fallback)

            logger.info(
                f"[Router] Decision -> Track: {result.get('track')} | "
                f"Clean Query: '{result.get('sanitized_query', '')[:80]}'"
            )
            return result

        except Exception as exc:
            logger.error(f"[Router] Exception during routing: {exc}", exc_info=True)
            return fallback
