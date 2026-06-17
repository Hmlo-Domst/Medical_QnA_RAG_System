import os
import warnings
import logging
import re
import uuid
import streamlit as st

# Ultimate Kill Switch for Hugging Face Warnings
os.environ["TRANSFORMERS_NO_ADVISORY_WARNINGS"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
warnings.filterwarnings("ignore")
logging.getLogger("transformers").setLevel(logging.ERROR)

import config
from src.orchestrator import MedicalRagOrchestrator

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger("MedicalRAG.UI")

st.set_page_config(page_title="Secure Medical QnA", layout="centered")
st.title("Enterprise Medical AI")

# Force unique UUID mappings across explicit individual browser states
if "session_id" not in st.session_state:
    st.session_state.session_id = str(uuid.uuid4())
session_id = st.session_state.session_id

if "engine" not in st.session_state:
    logger.info(f"Initializing new MedicalRagOrchestrator instance for session {session_id}.")
    st.session_state.engine = MedicalRagOrchestrator()

engine = st.session_state.engine

def clean_thought_tags(text: str) -> str:
    """Removes the <think>...</think> reasoning blocks dynamically."""
    cleaned = re.sub(r'<think>.*?(?:</think>|$)', '', text, flags=re.DOTALL)
    return cleaned.strip()

def render_citations(claims: list):
    """Deduplicates and presents reference source blocks uniformly via an O(n) lookup strategy."""
    if not claims:
        return
    unique_urls = list(dict.fromkeys(c.get('source_url') for c in claims if c.get('source_url')))
    for idx, url in enumerate(unique_urls):
        if url == "unverified_citation":
            st.error(f"Citation {idx+1}: Hallucination blocked.", icon="🚨")
        elif url != "unknown_source":
            st.caption(f"Source {idx+1}: [{url}]({url})")

# 1. Historical Log Rendering Loop
for msg in engine.chat_history.get(session_id, []):
    with st.chat_message(msg["role"]):
        st.write(clean_thought_tags(msg["content"]))
        if msg.get("abstain"):
            st.warning("System flagged insufficient context. Consult a doctor.", icon="⚠️")
        if msg.get("citations"):
            render_citations(msg["citations"])

# 2. Main Execution Context Block
# Enforces max_chars at the UI level to prevent massive network payloads
if user_query := st.chat_input("Ask a medical question...", max_chars=config.MAX_QUERY_LENGTH):

    with st.chat_message("user"):
        st.write(user_query)

    with st.chat_message("assistant"):
        text_placeholder = st.empty()
        citations_placeholder = st.empty()

        accumulated_text = ""
        final_metadata = None

        try:
            # Stream response chunks live
            for text_chunk, meta_dict in engine.handle_query_stream(user_query, session_id):
                if text_chunk:
                    accumulated_text += text_chunk
                    display_text = clean_thought_tags(accumulated_text)
                    text_placeholder.markdown(display_text + "▌")

                if meta_dict is not None:
                    final_metadata = meta_dict
                    display_text = clean_thought_tags(accumulated_text)
                    text_placeholder.markdown(display_text)

            # Render Guardrail Warnings & Citations cleanly at the end
            with citations_placeholder.container():
                if final_metadata and final_metadata.get("abstain"):
                    st.warning("System flagged insufficient context. Consult a doctor.", icon="⚠️")
                if final_metadata and final_metadata.get("explanation"):
                    render_citations(final_metadata.get("explanation"))

        except Exception as e:
            logger.error(f"Streamlit Execution Error: {str(e)}", exc_info=True)
            st.error("An internal pipeline error occurred. Please try again.")