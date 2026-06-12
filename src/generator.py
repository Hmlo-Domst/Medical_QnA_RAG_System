import logging
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate

logger = logging.getLogger("MedicalRAG.Generator")

GENERATION_PROMPT = """You are a clinical AI assistant. Answer using ONLY the verified context below.

=== CONTEXT ===
{context}

=== CHAT HISTORY ===
{history}

=== QUERY ===
{query}

INSTRUCTIONS:
1. First, output a conversational, plain-text response directly addressing the user's query.
2. Then, on a new line, output exactly "===CITATIONS==="
3. Finally, output a strict JSON object mapping your claims to the provided URLs.
4. If the context cannot answer the query, set "abstain": true.

JSON FORMAT:
{{
  "abstain": false,
  "explanation": [
    {{"claim": "Your specific text claim.", "source_url": "Exact URL from context."}}
  ]
}}
"""

class MedicalGenerator:
    def __init__(self):
        # We use a heavier, highly capable model for synthesis
        self.llm = ChatGroq(model="qwen/qwen3-32b", temperature=0.0)
        self.prompt = ChatPromptTemplate.from_template(GENERATION_PROMPT)

    async def stream_synthesis(self, context: str, history: str, query: str):
        messages = self.prompt.format_messages(context=context, history=history, query=query)
        # Yields tokens directly from the LangChain astream wrapper
        async for chunk in self.llm.astream(messages):
            yield chunk.content