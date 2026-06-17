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

# Global UI Setup
st.set_page_config(page_title="Secure Medical QnA", layout="centered", page_icon="🩺")

# -------------------------------------------------------------------------
# Custom Injection Layer: Fixes Overlap & Implements Sticky Footer
# -------------------------------------------------------------------------
st.markdown("""
    <style>
    /* Fixes the chat input text-counter overlap with the send icon button */
    .stChatInput div data-testid="stChatInputTextInput" {
        padding-right: 80px !important;
    }
    /* Styles the persistent clinical safety disclaimer footer */
    .clinical-footer {
        position: fixed;
        left: 0;
        bottom: 0;
        width: 100%;
        background-color: rgba(255, 75, 75, 0.05);
        color: #ff4b4b;
        text-align: center; /* This guarantees absolute horizontal centering */
        padding: 10px;
        font-size: 13px;
        font-weight: 500;
        border-top: 1px solid rgba(255, 75, 75, 0.2);
        z-index: 999;
        backdrop-filter: blur(5px);
    }
    /* Adjust chat padding to clear room for the sticky footer */
    .stChatFloatingInputContainer {
        bottom: 40px !important;
    }
    </style>
    
    <div class="clinical-footer">
        <b>Disclaimer:</b> AI can make mistakes. Always verify clinical outputs and consult a licensed Medical Doctor before taking any action.
    </div>
""", unsafe_allow_html=True)

st.title("MedQA Chatbot")
st.markdown("---")

# Force unique UUID mappings across explicit individual browser states
if "session_id" not in st.session_state:
    st.session_state.session_id = str(uuid.uuid4())
session_id = st.session_state.session_id

if "engine" not in st.session_state:
    logger.info(f"Initializing new MedicalRagOrchestrator instance for session {session_id}.")
    st.session_state.engine = MedicalRagOrchestrator()

engine = st.session_state.engine

# -------------------------------------------------------------------------
# Helper Component Modules
# -------------------------------------------------------------------------
def clean_thought_tags(text: str) -> str:
    """Removes the <think>...</think> reasoning blocks dynamically."""
    if not text: return ""
    return re.sub(r'<think>.*?(?:</think>|$)', '', text, flags=re.DOTALL).strip()

def render_citations(claims: list):
    """Deduplicates and presents reference source blocks uniformly via an O(n) lookup strategy."""
    if not claims:
        return
    unique_urls = list(dict.fromkeys(c.get('source_url') for c in claims if c.get('source_url')))
    for idx, url in enumerate(unique_urls):
        if url == "unverified_citation":
            st.error(f"Citation {idx+1}: Hallucination blocked.", icon="🚨")
        elif url != "unknown_source":
            st.caption(f"🔗 Reference {idx+1}: [{url}]({url})")

def update_sidebar_library():
    """Extracts all validated citations across the chat session to populate the Sidebar with full URLs."""
    with st.sidebar:
        st.header("Reference Library")
        st.markdown("---")
        st.write("Sources used during this active consulting session:")

        all_history = engine.chat_history.get(session_id, [])
        global_urls = set()

        # Aggregate unique source links from conversation history logs
        for msg in all_history:
            if msg.get("citations"):
                for claim in msg["citations"]:
                    url = claim.get('source_url')
                    if url and url not in ["unverified_citation", "unknown_source"]:
                        global_urls.add(url)

        if global_urls:
            for url in sorted(global_urls):
                # Displays complete, unaltered URL paths
                st.markdown(f"• [{url}]({url})")
        else:
            st.info("No documents referenced yet. Query the system to source medical text.")

# -------------------------------------------------------------------------
# 1. Historical Log Rendering Loop
# -------------------------------------------------------------------------
for msg in engine.chat_history.get(session_id, []):
    with st.chat_message(msg["role"]):
        st.write(clean_thought_tags(msg["content"]))
        if msg.get("abstain"):
            st.warning("System flagged insufficient context. Consult a doctor.", icon="⚠️")
        if msg.get("citations"):
            render_citations(msg["citations"])

# -------------------------------------------------------------------------
# 2. Main Execution Context Block
# -------------------------------------------------------------------------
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

# Refresh sidebar data tracking variables to reflect new turns
update_sidebar_library()