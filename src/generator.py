import logging
import re

from langchain_core.messages import AIMessageChunk, SystemMessage
from langchain_core.prompts import (
    ChatPromptTemplate,
    HumanMessagePromptTemplate,
    SystemMessagePromptTemplate,
)
from langchain_groq import ChatGroq

import config
from src.utils import parse_json_safe

logger = logging.getLogger("MedicalRAG.Generator")

LEAK_PATTERN = re.compile(
    r"(===\s*CONTEXT\s*===)"
    r"|(---\s*START\s*REFERENCES\s*---)"
    r"|(---\s*END\s*REFERENCES\s*---)"
    r"|(\[\s*SOURCE\s*:)"
    r"|(\[\s*CONTEXT\s*BLOCK\s*\])"
    r"|(===\s*CHAT\s*HISTORY\s*===)"
    r"|(\[BACKGROUND)",
    re.IGNORECASE,
)

THINK_CLOSED_RE = re.compile(r"<think>.*?</think>", flags=re.DOTALL | re.IGNORECASE)
THINK_OPEN_RE = re.compile(r"<think>.*$", flags=re.DOTALL | re.IGNORECASE)


def strip_think_blocks(text: str) -> str:
    """Removes complete or unclosed <think> reasoning blocks from model output."""
    if not isinstance(text, str) or not text:
        return ""
    cleaned = THINK_CLOSED_RE.sub("", text)
    cleaned = THINK_OPEN_RE.sub("", cleaned)
    return cleaned.replace("</think>", "").strip()


class MedicalGenerator:
    def __init__(self):
        self.text_llm = ChatGroq(
            model=config.GENERATOR_MODEL,
            temperature=0.1,
        )

        self.json_llm = ChatGroq(
            model=config.ROUTER_MODEL,
            temperature=0.0,
            model_kwargs={"response_format": {"type": "json_object"}},
        )

        self.text_prompt = ChatPromptTemplate.from_messages([
            SystemMessage(content=config.GENERATOR_SYSTEM_PROMPT),
            HumanMessagePromptTemplate.from_template(
                "Review the verified medical references provided below to address the inquiry:\n"
                "--- START REFERENCES ---\n"
                "{context}\n"
                "--- END REFERENCES ---\n\n"
                "Prior Conversation History:\n{history}\n\n"
                "Inquiry: {query}\n\n"
                "Clinical Response:"
            ),
        ])

        self.citation_prompt = ChatPromptTemplate.from_messages([
            SystemMessage(content=config.CITATION_SYSTEM_PROMPT),
            HumanMessagePromptTemplate.from_template(
                "=== CONTEXT ===\n{context}\n\n"
                "=== SYSTEM_ANSWER ===\n{answer}"
            ),
        ])

    def stream_text(self, context_str: str, history_text: str, sanitized_query: str):
        """Streams clinical prose token-by-token while dropping leaked prompt delimiters."""
        messages = self.text_prompt.format_messages(
            history=history_text,
            context=context_str,
            query=sanitized_query,
        )

        line_buffer = ""

        for chunk in self.text_llm.stream(messages):
            if isinstance(chunk, AIMessageChunk) and chunk.content:
                line_buffer += chunk.content

                while "\n" in line_buffer:
                    line, line_buffer = line_buffer.split("\n", 1)
                    if not LEAK_PATTERN.search(line):
                        yield line + "\n"

        if line_buffer and not LEAK_PATTERN.search(line_buffer):
            yield line_buffer

    def extract_citations(self, context_str: str, system_answer: str) -> dict:
        """Extracts structured claims and source URLs from the cleaned answer."""
        cleaned_answer = strip_think_blocks(system_answer)
        if not cleaned_answer:
            return {"abstain": True, "explanation": []}

        messages = self.citation_prompt.format_messages(
            context=context_str,
            answer=cleaned_answer,
        )
        raw_response = self.json_llm.invoke(messages)

        fallback = {"abstain": True, "explanation": []}
        parsed = parse_json_safe(raw_response.content, fallback)
        if not isinstance(parsed.get("abstain"), bool):
            parsed["abstain"] = True
        if not isinstance(parsed.get("explanation"), list):
            parsed["explanation"] = []
        return parsed