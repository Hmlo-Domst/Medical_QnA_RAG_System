import logging
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate, SystemMessagePromptTemplate, HumanMessagePromptTemplate
from langchain_core.messages import AIMessageChunk
from src.utils import parse_json_safe
import config

logger = logging.getLogger("MedicalRAG.Generator")


class MedicalGenerator:
    def __init__(self):
        # Pass 1: Slight temperature for natural, empathetic clinical prose
        self.text_llm = ChatGroq(
            model=config.GENERATOR_MODEL,
            temperature=0.1,
        )

        # Pass 2: Zero temperature for deterministic JSON citation extraction
        self.json_llm = ChatGroq(
            model=config.ROUTER_MODEL,
            temperature=0.0,
            model_kwargs={"response_format": {"type": "json_object"}}
        )

        # Text generation prompt: context + history + query -> clinical prose
        self.text_prompt = ChatPromptTemplate.from_messages([
            SystemMessagePromptTemplate.from_template(config.GENERATOR_SYSTEM_PROMPT),
            HumanMessagePromptTemplate.from_template(
                "=== CHAT HISTORY ===\n{history}\n\n"
                "=== CONTEXT ===\n{context}\n\n"
                "=== USER QUERY ===\n{query}"
            )
        ])

        # Citation extraction prompt: context + answer -> JSON claims with source URLs
        self.citation_prompt = ChatPromptTemplate.from_messages([
            SystemMessagePromptTemplate.from_template(config.CITATION_SYSTEM_PROMPT),
            HumanMessagePromptTemplate.from_template(
                "=== CONTEXT ===\n{context}\n\n"
                "=== SYSTEM_ANSWER ===\n{answer}"
            )
        ])

    def stream_text(self, context_str: str, history_text: str, sanitized_query: str):
        """
        Pass 1 — Streams the clinical answer token by token.
        Yields string chunks for real-time Streamlit rendering.
        """
        messages = self.text_prompt.format_messages(
            history=history_text,
            context=context_str,
            query=sanitized_query
        )
        for chunk in self.text_llm.stream(messages):
            if isinstance(chunk, AIMessageChunk) and chunk.content:
                yield chunk.content

    def extract_citations(self, context_str: str, system_answer: str) -> dict:
        """
        Pass 2 — Extracts structured citation claims from the completed answer.
        Uses a separate JSON-mode LLM call for deterministic output.
        Returns a dict with 'abstain' (bool) and 'explanation' (list of claim dicts).
        """
        messages = self.citation_prompt.format_messages(
            context=context_str,
            answer=system_answer
        )
        raw_response = self.json_llm.invoke(messages)

        fallback = {"abstain": False, "explanation": []}
        return parse_json_safe(raw_response.content, fallback)
