import streamlit as st
import asyncio
from src.orchestrator import MedicalRagOrchestrator

st.set_page_config(page_title="Secure Medical QnA", layout="centered")
st.title("Enterprise Medical AI")

# Initialize backend engine once per session
if "engine" not in st.session_state:
    st.session_state.engine = MedicalRagOrchestrator()

engine = st.session_state.engine
session_id = "demo_patient_001"

# Render previous chat messages
for msg in engine.chat_history.get(session_id, []):
    with st.chat_message(msg["role"]):
        st.write(msg["content"])

# Handle new user input
if user_query := st.chat_input("Ask a medical question..."):
    with st.chat_message("user"):
        st.write(user_query)

    with st.chat_message("assistant"):
        text_placeholder = st.empty()
        citations_placeholder = st.empty()

        async def process_stream():
            accumulated_text = ""
            metadata = None

            # Consume the tuple generator from orchestrator.py
            async for text_chunk, meta_dict in engine.handle_query_stream(user_query, session_id):
                if text_chunk:
                    accumulated_text += text_chunk
                    text_placeholder.markdown(accumulated_text + "▌")
                if meta_dict:
                    metadata = meta_dict
                    text_placeholder.markdown(accumulated_text) # Remove cursor

            return metadata

        try:
            # Bridge synchronous Streamlit to Asynchronous Backend
            final_metadata = asyncio.run(process_stream())

            # Render guardrail warnings and citations below the text
            with citations_placeholder.container():
                if final_metadata and final_metadata.get("abstain"):
                    st.warning("System flagged insufficient context. Consult a doctor.", icon="⚠️")

                for idx, claim in enumerate(final_metadata.get("explanation", [])):
                    url = claim.get('source_url', 'unknown')
                    if url == "unverified_citation":
                        st.error(f"Citation {idx+1}: Hallucination blocked.", icon="🚨")
                    elif url:
                        st.caption(f"Source {idx+1}: [{url}]({url})")

        except Exception as e:
            st.error(f"Pipeline Execution Error: {e}")