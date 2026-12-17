import logging
import os
import uuid
import warnings

import streamlit as st

os.environ["TRANSFORMERS_NO_ADVISORY_WARNINGS"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
warnings.filterwarnings("ignore")
logging.getLogger("transformers").setLevel(logging.ERROR)

import config
from src.generator import strip_think_blocks
from src.orchestrator import MedicalRagOrchestrator

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger("MedicalRAG.UI")

st.set_page_config(page_title="Secure Medical QnA", layout="centered", page_icon="🩺")

st.markdown(
    """
    <style>
    .stChatInput div [data-testid="stChatInputTextInput"] {
        padding-right: 80px !important;
    }
    .clinical-footer {
        position: fixed;
        left: 0;
        bottom: 0;
        width: 100%;
        background-color: rgba(255, 75, 75, 0.05);
        color: #ff4b4b;
        text-align: center;
        padding: 10px;
        font-size: 13px;
        font-weight: 500;
        border-top: 1px solid rgba(255, 75, 75, 0.2);
        z-index: 999;
        backdrop-filter: blur(5px);
    }
    .stChatFloatingInputContainer {
        bottom: 40px !important;
    }
    </style>

    <div class="clinical-footer">
        <b>Disclaimer:</b> AI can make mistakes. Always verify clinical outputs and consult a licensed Medical Doctor before taking any action.
    </div>
    """,
    unsafe_allow_html=True,
)

st.title("MedQA Chatbot")
st.markdown("---")

if "session_id" not in st.session_state:
    st.session_state.session_id = str(uuid.uuid4())
session_id = st.session_state.session_id

if "engine" not in st.session_state:
    logger.info(
        f"Initializing new MedicalRagOrchestrator instance for session {session_id}."
    )
    st.session_state.engine = MedicalRagOrchestrator()

engine = st.session_state.engine


def render_citations(claims: list):
    if not claims:
        return
    unique_urls = list(
        dict.fromkeys(
            c.get("source_url")
            for c in claims
            if isinstance(c, dict) and c.get("source_url")
        )
    )
    for idx, url in enumerate(unique_urls):
        if url == "unverified_citation":
            st.error(f"Citation {idx + 1}: Hallucination blocked.", icon="🚨")
        elif url != "unknown_source":
            st.caption(f"🔗 Reference {idx + 1}: [{url}]({url})")


def update_sidebar_library():
    with st.sidebar:
        st.header("Reference Library")
        st.markdown("---")
        st.write("Sources used during this active consulting session:")

        all_history = engine.chat_history.get(session_id, [])
        global_urls = set()

        for msg in all_history:
            for claim in msg.get("citations") or []:
                url = claim.get("source_url") if isinstance(claim, dict) else None
                if url and url not in {"unverified_citation", "unknown_source"}:
                    global_urls.add(url)

        if global_urls:
            for url in sorted(global_urls):
                st.markdown(f"• [{url}]({url})")
        else:
            st.info(
                "No documents referenced yet. Query the system to source medical text."
            )


for msg in engine.chat_history.get(session_id, []):
    with st.chat_message(msg["role"]):
        st.write(strip_think_blocks(msg["content"]))
        if msg.get("abstain"):
            st.warning(
                "System flagged insufficient context. Consult a doctor.", icon="⚠️"
            )
        if msg.get("citations"):
            render_citations(msg["citations"])

if user_query := st.chat_input(
    "Ask a medical question...", max_chars=config.MAX_QUERY_LENGTH
):
    with st.chat_message("user"):
        st.write(user_query)

    with st.chat_message("assistant"):
        text_placeholder = st.empty()
        citations_placeholder = st.empty()

        accumulated_text = ""
        final_metadata = None

        try:
            for text_chunk, meta_dict in engine.handle_query_stream(
                user_query, session_id
            ):
                if text_chunk:
                    accumulated_text += text_chunk
                    display_text = strip_think_blocks(accumulated_text)
                    text_placeholder.markdown(display_text + "▌")

                if meta_dict is not None:
                    final_metadata = meta_dict
                    display_text = strip_think_blocks(accumulated_text)
                    text_placeholder.markdown(display_text)

            with citations_placeholder.container():
                if final_metadata and final_metadata.get("abstain"):
                    st.warning(
                        "System flagged insufficient context. Consult a doctor.",
                        icon="⚠️",
                    )
                if final_metadata and final_metadata.get("explanation"):
                    render_citations(final_metadata.get("explanation"))

        except Exception as e:
            logger.error(f"Streamlit Execution Error: {e!s}", exc_info=True)
            st.error("An internal pipeline error occurred. Please try again.")

update_sidebar_library()
