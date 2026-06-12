import logging
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from src.utils import parse_json_safe

logger = logging.getLogger("MedicalRAG.Router")

CLINICAL_BYPASS_TRIGGERS = frozenset([
    "write", "poem", "joke", "recipe", "song", "story",
    "code", "script", "translate", "calculate", "essay",
])

ROUTER_PROMPT = """You are a strictly clinical AI routing gateway.
Analyze the user query and the chat history. Output a strict JSON object.

Rules for "track":
1. CHITCHAT: Pure greetings (hi, hello).
2. OUT_OF_SCOPE: Non-medical requests.
3. MEDICAL: Any health, disease, symptom, or drug query.

Rules for "resolved_query":
Copy the user's exact query, but replace ANY pronouns (it, they, he) with the specific medical nouns they refer to from the chat history.
Do not summarize or delete details.

Output Schema:
{{
  "track": "MEDICAL" | "CHITCHAT" | "OUT_OF_SCOPE",
  "resolved_query": "<resolved string>"
}}

=== HISTORY ===
{history}

=== QUERY ===
{query}
"""

class MedicalRouter:
    def __init__(self):
        # We use a fast, cheap model for routing
        self.llm = ChatGroq(model="llama-3.1-8b-instant", temperature=0.0)
        self.prompt = ChatPromptTemplate.from_template(ROUTER_PROMPT)

    async def route_query(self, query: str, history_text: str) -> dict:
        # Security Guardrail Check
        if any(t in query.lower() for t in CLINICAL_BYPASS_TRIGGERS):
            logger.warning("Bypass trigger detected. Forcing OUT_OF_SCOPE.")
            return {"track": "OUT_OF_SCOPE", "resolved_query": query}

        # Format prompt and invoke asynchronously
        messages = self.prompt.format_messages(history=history_text, query=query)
        raw_response = await self.llm.ainvoke(messages)

        fallback = {"track": "MEDICAL", "resolved_query": query}
        parsed_route = parse_json_safe(raw_response.content, fallback)

        logger.info(f"Routed to {parsed_route.get('track')} | Query: {parsed_route.get('resolved_query')}")
        return parsed_route