"""
RAG Chatbot — Streamlit application.
Upload PDF or HTML files and ask questions about their content.
"""

import streamlit as st
from document_parser import parse_uploaded_file
from vector_store import VectorStore
from llm_provider import get_provider

# ── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="RAG Chatbot",
    page_icon="📄",
    layout="wide",
)

# ── Custom styling ───────────────────────────────────────────────────────────
st.markdown("""
<style>
    .stApp { max-width: 1200px; margin: 0 auto; }
    .source-tag {
        display: inline-block;
        background: #f0f2f6;
        padding: 2px 8px;
        border-radius: 4px;
        font-size: 0.8em;
        color: #555;
        margin-top: 4px;
    }
</style>
""", unsafe_allow_html=True)

# ── Session state initialization ─────────────────────────────────────────────
if "vector_store" not in st.session_state:
    st.session_state.vector_store = VectorStore()

if "messages" not in st.session_state:
    st.session_state.messages = []

if "uploaded_files" not in st.session_state:
    st.session_state.uploaded_files = set()


# ── Sidebar: Settings & File Upload ─────────────────────────────────────────
with st.sidebar:
    st.header("Settings")

    provider_type = st.selectbox(
        "LLM Provider",
        options=["ollama", "anthropic"],
        index=0,
        help="Choose 'ollama' for local inference or 'anthropic' for Claude API.",
    )

    if provider_type == "ollama":
        ollama_model = st.text_input(
            "Ollama Model",
            value="mistral",
            help="Model name as shown by `ollama list` (e.g. mistral, llama3, phi3).",
        )
        api_key = ""
    else:
        ollama_model = ""
        api_key = st.text_input(
            "Anthropic API Key",
            type="password",
            help="Your Anthropic API key.",
        )

    top_k = st.slider(
        "Context chunks (top-k)",
        min_value=1,
        max_value=15,
        value=5,
        help="Number of most-relevant text chunks to include as context.",
    )

    st.divider()
    st.header("Documents")

    uploaded_files = st.file_uploader(
        "Upload PDF or HTML files",
        type=["pdf", "html", "htm"],
        accept_multiple_files=True,
    )

    # Process newly uploaded files
    if uploaded_files:
        for file in uploaded_files:
            if file.name not in st.session_state.uploaded_files:
                spinner_msg = (
                    f"Loading embedding model & processing {file.name}..."
                    if st.session_state.vector_store.is_empty
                    else f"Processing {file.name}..."
                )
                with st.spinner(spinner_msg):
                    file_bytes = file.read()
                    chunks = parse_uploaded_file(file_bytes, file.name)
                    st.session_state.vector_store.add_chunks(chunks)
                    st.session_state.uploaded_files.add(file.name)
                    st.success(f"Indexed **{file.name}** ({len(chunks)} chunks)")

    # Show index stats
    vs = st.session_state.vector_store
    if not vs.is_empty:
        st.caption(
            f"**{len(st.session_state.uploaded_files)}** file(s) indexed "
            f"· **{vs.num_chunks}** chunks"
        )

    if st.button("Clear all documents", type="secondary"):
        st.session_state.vector_store.clear()
        st.session_state.uploaded_files = set()
        st.session_state.messages = []
        st.rerun()


# ── Main chat area ───────────────────────────────────────────────────────────
st.title("📄 RAG Chatbot")

if st.session_state.vector_store.is_empty:
    st.info("Upload a PDF or HTML file in the sidebar to get started.")

# Display chat history
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# Chat input
if question := st.chat_input("Ask a question about your documents..."):
    # Show user message
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    if st.session_state.vector_store.is_empty:
        response = "Please upload a document first so I have something to search through."
        st.session_state.messages.append({"role": "assistant", "content": response})
        with st.chat_message("assistant"):
            st.markdown(response)
    else:
        # Retrieve relevant chunks
        results = st.session_state.vector_store.search(question, top_k=top_k)

        # Build context string from retrieved chunks
        context_parts = []
        sources = []
        for chunk, score in results:
            page_info = f" (page {chunk.page})" if chunk.page else ""
            context_parts.append(chunk.text)
            source_label = f"{chunk.source}{page_info} — relevance: {score:.2f}"
            if source_label not in sources:
                sources.append(source_label)

        context = "\n\n---\n\n".join(context_parts)

        # Get LLM provider
        provider = get_provider(
            provider_type=provider_type,
            ollama_model=ollama_model,
            api_key=api_key,
        )

        # Stream the response
        with st.chat_message("assistant"):
            try:
                response_text = st.write_stream(
                    provider.generate(question, context)
                )
            except Exception as e:
                error_msg = str(e)
                if "ollama" in error_msg.lower() or "connection" in error_msg.lower():
                    response_text = (
                        "Could not connect to Ollama. Make sure it's running "
                        "(`ollama serve`) and you've pulled a model "
                        "(`ollama pull mistral`).\n\n"
                        "Or switch to the **Anthropic** provider in the sidebar."
                    )
                else:
                    response_text = f"Error generating response: {error_msg}"
                st.markdown(response_text)

            # Show sources
            if sources:
                with st.expander("Sources", expanded=False):
                    for src in sources:
                        st.caption(f"📎 {src}")

        st.session_state.messages.append({
            "role": "assistant",
            "content": response_text,
        })
