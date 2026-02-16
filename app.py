"""
RAG ChatBot - Streamlit Web UI

A chat interface that lets you:
  1. Upload PDF documents
  2. Ingest them into a vector database
  3. Choose an LLM provider (Gemini / Claude / Sarvam)
  4. Ask questions and compare answers across models
"""

import os
import tempfile
import streamlit as st
from rag_engine import ingest_files, query, reset_database, get_stats, MODEL_CONFIG


# ---------------------------------------------------------------------------
# Page Config
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="RAG ChatBot",
    page_icon="📚",
    layout="wide",
)

# ---------------------------------------------------------------------------
# Session State Initialization
# ---------------------------------------------------------------------------
if "messages" not in st.session_state:
    st.session_state.messages = []

PROVIDERS = list(MODEL_CONFIG.keys())  # ["Google Gemini", "Anthropic Claude", "Sarvam AI"]


# ---------------------------------------------------------------------------
# Sidebar: Settings & Document Management
# ---------------------------------------------------------------------------
with st.sidebar:
    st.header("📄 Document Management")

    # --- Model Selection ---
    selected_provider = st.selectbox(
        "LLM Provider",
        PROVIDERS,
        index=0,  # Google Gemini as default
        help="Select which LLM to use for answering questions.",
    )

    st.divider()

    # --- API Keys (show only the relevant one + expand for others) ---
    st.subheader("API Keys")

    # Always show the selected provider's key input prominently
    env_key = MODEL_CONFIG[selected_provider]["env_key"]
    api_key = st.text_input(
        f"{selected_provider} API Key",
        type="password",
        value=os.environ.get(env_key, ""),
        help=f"Required for {selected_provider}. Set via env var {env_key} or enter here.",
        key=f"key_{selected_provider}",
    )
    if api_key:
        os.environ[env_key] = api_key

    # Show other provider keys in an expander
    with st.expander("Other provider keys"):
        for provider in PROVIDERS:
            if provider == selected_provider:
                continue
            other_env_key = MODEL_CONFIG[provider]["env_key"]
            other_key = st.text_input(
                f"{provider} API Key",
                type="password",
                value=os.environ.get(other_env_key, ""),
                help=f"Set via env var {other_env_key} or enter here.",
                key=f"key_{provider}",
            )
            if other_key:
                os.environ[other_env_key] = other_key

    st.divider()

    # --- File Upload ---
    uploaded_files = st.file_uploader(
        "Upload files (PDF, CSV, TXT)",
        type=["pdf", "csv", "txt"],
        accept_multiple_files=True,
        help="Upload PDF, CSV, or TXT files to build the knowledge base.",
    )

    # Ingest Button
    if st.button("🔄 Ingest Documents", type="primary", use_container_width=True):
        if not uploaded_files:
            st.warning("Please upload at least one file.")
        else:
            with st.spinner("Ingesting documents... This may take a moment."):
                # Save uploaded files to temp directory
                temp_paths = []
                original_names = []
                for uploaded_file in uploaded_files:
                    suffix = os.path.splitext(uploaded_file.name)[1]
                    with tempfile.NamedTemporaryFile(
                        delete=False, suffix=suffix
                    ) as tmp:
                        tmp.write(uploaded_file.getbuffer())
                        temp_paths.append(tmp.name)
                        original_names.append(uploaded_file.name)

                # Run ingestion
                result = ingest_files(temp_paths, original_names)

                # Cleanup temp files
                for path in temp_paths:
                    os.unlink(path)

                st.success(
                    f"Ingested {result['files_processed']} file(s), "
                    f"{result['chunks_stored']} chunks stored."
                )

    st.divider()

    # Database stats
    stats = get_stats()
    st.metric("Chunks in Database", stats["total_chunks"])

    # Reset button
    if st.button("🗑️ Reset Database", use_container_width=True):
        reset_database()
        st.session_state.messages = []
        st.rerun()

    st.divider()
    st.caption("Built with Streamlit + ChromaDB + Multi-LLM")


# ---------------------------------------------------------------------------
# Main Area: Chat Interface
# ---------------------------------------------------------------------------
st.title("📚 RAG ChatBot")
st.caption(f"Using **{selected_provider}** ({MODEL_CONFIG[selected_provider]['model']})")

# Display chat history
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

        # Show provider badge and sources
        if message.get("provider"):
            st.caption(f"Answered by: {message['provider']}")

        if message.get("sources"):
            with st.expander("📎 Sources used"):
                for i, source in enumerate(message["sources"], 1):
                    st.markdown(f"**Source {i}** — `{source['source']}`")
                    st.text(source["text"])
                    st.divider()

# Chat input
if prompt := st.chat_input("Ask a question about your documents..."):
    # Check API key for selected provider
    env_key = MODEL_CONFIG[selected_provider]["env_key"]
    if not os.environ.get(env_key):
        st.error(f"Please enter your {selected_provider} API key in the sidebar.")
        st.stop()

    # Add user message
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    # Generate response
    with st.chat_message("assistant"):
        with st.spinner(f"Asking {selected_provider}..."):
            result = query(prompt, provider=selected_provider)

        st.markdown(result["answer"])
        st.caption(f"Answered by: {result['provider']}")

        # Show sources
        if result["sources"]:
            with st.expander("📎 Sources used"):
                for i, source in enumerate(result["sources"], 1):
                    st.markdown(f"**Source {i}** — `{source['source']}`")
                    st.text(source["text"])
                    st.divider()

    # Save assistant message
    st.session_state.messages.append({
        "role": "assistant",
        "content": result["answer"],
        "sources": result["sources"],
        "provider": result["provider"],
    })
