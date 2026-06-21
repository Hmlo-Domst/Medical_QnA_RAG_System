import logging
import re
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate, SystemMessagePromptTemplate, HumanMessagePromptTemplate
from langchain_core.messages import AIMessageChunk
from src.utils import parse_json_safe
import config

logger = logging.getLogger("MedicalRAG.Generator")

# Robust regular expression to capture any spacing, casing, or bracket variations of metadata headers
LEAK_PATTERN = re.compile(
    r"(===\s*CONTEXT\s*===)"
    r"|(---\s*START\s*REFERENCES\s*---)"
    r"|(---\s*END\s*REFERENCES\s*---)"
    r"|(\[\s*SOURCE\s*:)"
    r"|(\[\s*CONTEXT\s*BLOCK\s*\])"
    r"|(===\s*CHAT\s*HISTORY\s*===)"
    r"|(\[BACKGROUND)",
    re.IGNORECASE
)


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
            model_kwargs={"response_format": {"type": "json_object"}},
        )

        # Text generation prompt: context + history + query -> clinical prose
        self.text_prompt = ChatPromptTemplate.from_messages([
            SystemMessagePromptTemplate.from_template(config.GENERATOR_SYSTEM_PROMPT),
            HumanMessagePromptTemplate.from_template(
                "Review the verified medical references provided below to address the patient's inquiry:\n"
                "--- START REFERENCES ---\n"
                "{context}\n"
                "--- END REFERENCES ---\n\n"
                "Prior Conversation History:\n{history}\n\n"
                "Patient Inquiry: {query}\n\n"
                "Clinical Analysis and Guidance:"
            ),
        ])

        # Citation extraction prompt: context + answer -> JSON claims with source URLs
        self.citation_prompt = ChatPromptTemplate.from_messages([
            SystemMessagePromptTemplate.from_template(config.CITATION_SYSTEM_PROMPT),
            HumanMessagePromptTemplate.from_template(
                "=== CONTEXT ===\n{context}\n\n"
                "=== SYSTEM_ANSWER ===\n{answer}"
            ),
        ])

    def stream_text(self, context_str: str, history_text: str, sanitized_query: str):
        """
        Pass 1 — Streams the clinical answer token by token.
        Features a regex-driven line-buffered stream interceptor to drop prompt echoes.
        """
        messages = self.text_prompt.format_messages(
            history=history_text,
            context=context_str,
            query=sanitized_query,
        )

        line_buffer = ""

        for chunk in self.text_llm.stream(messages):
            if isinstance(chunk, AIMessageChunk) and chunk.content:
                line_buffer += chunk.content

                # Split and evaluate completed lines in real-time
                while "\n" in line_buffer:
                    line, line_buffer = line_buffer.split("\n", 1)

                    # Only pass the line to the UI if it is completely clear of metadata patterns
                    if not LEAK_PATTERN.search(line):
                        yield line + "\n"

        # Safe flush for any trailing tokens remaining after the stream finishes
        if line_buffer:
            if not LEAK_PATTERN.search(line_buffer):
                yield line_buffer

    def extract_citations(self, context_str: str, system_answer: str) -> dict:
        """
        Pass 2 — Extracts structured citation claims from the completed answer.
        Uses a separate JSON-mode LLM call for deterministic output.
        """
        messages = self.citation_prompt.format_messages(
            context=context_str,
            answer=system_answer,
        )
        raw_response = self.json_llm.invoke(messages)

        fallback = {"abstain": False, "explanation": []}
        return parse_json_safe(raw_response.content, fallback)