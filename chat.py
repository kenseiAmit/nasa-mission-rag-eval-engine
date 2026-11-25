#!/usr/bin/env python3
"""
NASA Mission Archive RAG Chat with Live RAGAS Evaluation.

Interactive Streamlit workbench for querying primary-source NASA mission archives
(Apollo 11, Apollo 13, Challenger STS-51L) with expandable source citations and
per-turn asynchronous RAGAS v0.4.3 evaluation.
"""

import importlib
import os
from pathlib import Path
from typing import Any, Dict, List, Optional

import streamlit as st

import llm_client
from openai_config import get_api_key
import rag_client
import ragas_evaluator

importlib.reload(ragas_evaluator)

RAGAS_AVAILABLE = ragas_evaluator.RAGAS_AVAILABLE

st.set_page_config(
    page_title="NASA Mission Archive RAG & Evaluation",
    page_icon="🚀",
    layout="wide",
)

if not RAGAS_AVAILABLE:
    st.warning("RAGAS not available. Install with: pip install -r requirements.txt")


def discover_chroma_backends() -> Dict[str, Dict[str, str]]:
    """Discover available ChromaDB backends in the project directory."""
    return rag_client.discover_chroma_backends()


@st.cache_resource
def initialize_rag_system(chroma_dir: str, collection_name: str):
    """Initialize the RAG system with specified backend (cached for performance)."""
    try:
        return rag_client.initialize_rag_system(chroma_dir, collection_name)
    except Exception as exc:
        return None, False, f"ChromaDB initialization failed ({type(exc).__name__})."


def retrieve_documents(
    collection,
    query: str,
    n_results: int = 3,
    mission_filter: Optional[str] = None,
) -> Optional[Dict]:
    """Retrieve relevant documents from ChromaDB with optional filtering."""
    try:
        return rag_client.retrieve_documents(collection, query, n_results, mission_filter)
    except Exception as exc:
        st.error(f"Document retrieval failed ({type(exc).__name__}). Check database and model configuration.")
        return None


def format_context(documents: List[str], metadatas: List[Dict]) -> str:
    """Format retrieved documents into context."""
    return rag_client.format_context(documents, metadatas)


def generate_response(
    openai_key: str,
    user_message: str,
    context: str,
    conversation_history: List[Dict],
    model: str = "gpt-4.1-mini",
) -> Optional[str]:
    """Generate response using OpenAI with context."""
    try:
        return llm_client.generate_response(
            openai_key, user_message, context, conversation_history, model
        )
    except Exception as exc:
        st.error(f"Response generation failed ({type(exc).__name__}). Check model configuration.")
        return None


def evaluate_response_quality(question: str, answer: str, contexts: List[str]) -> Dict[str, Any]:
    """Evaluate response quality using RAGAS metrics."""
    try:
        return ragas_evaluator.evaluate_response_quality(question, answer, contexts)
    except Exception as exc:
        return {"error": f"Evaluation failed ({type(exc).__name__}). Check evaluator configuration."}


def display_evaluation_metrics(scores: Dict[str, Any], container=None):
    """Display evaluation metrics in the sidebar."""
    target = container if container is not None else st.sidebar
    if "error" in scores:
        target.error(f"Evaluation Error: {scores['error']}")
        return

    target.subheader("📊 Response Quality")
    for metric_name, score in scores.items():
        if isinstance(score, (int, float)):
            target.metric(
                label=metric_name.replace("_", " ").title(),
                value=f"{score:.3f}",
                delta=None,
            )
            target.progress(max(0.0, min(1.0, float(score))))


def _render_sources(sources: List[Dict[str, Any]]) -> None:
    """Render retrieved source attributions in a collapsible expander."""
    if not sources:
        return
    with st.expander(f"📚 Retrieved Mission Sources ({len(sources)})"):
        for idx, src in enumerate(sources, start=1):
            mission = str(src.get("mission", "Unknown")).replace("_", " ").title()
            label = src.get("source_name", "Unknown source")
            chunk_idx = src.get("chunk_index")
            chunk_str = f" (chunk {chunk_idx})" if chunk_idx is not None else ""
            st.markdown(f"**Source {idx}: `{label}`{chunk_str} — {mission}**")
            clean_excerpt = " ".join((src.get("excerpt") or "").split())
            st.caption(clean_excerpt)


def main():
    st.title("🚀 NASA Space Mission Chat with Evaluation")
    st.markdown("Grounded RAG over Apollo 11, Apollo 13, and Challenger STS-51L primary archives with real-time RAGAS evaluation")

    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "current_backend" not in st.session_state:
        st.session_state.current_backend = None
    if "last_evaluation" not in st.session_state:
        st.session_state.last_evaluation = None
    if "last_contexts" not in st.session_state:
        st.session_state.last_contexts = []

    with st.sidebar:
        st.header("🔧 Configuration")

        with st.spinner("Discovering ChromaDB backends..."):
            available_backends = discover_chroma_backends()

        if not available_backends:
            st.error("No ChromaDB backends found!")
            st.info(
                "Run the embedding pipeline first:\n"
                "`python embedding_pipeline.py --data-path ./data_text`"
            )
            st.stop()

        st.subheader("📊 ChromaDB Backend")
        backend_options = {k: v["display_name"] for k, v in available_backends.items()}

        selected_backend_key = st.selectbox(
            "Select Document Collection",
            options=list(backend_options.keys()),
            format_func=lambda x: backend_options[x],
            help="Choose which document collection to use for retrieval",
        )
        selected_backend = available_backends[selected_backend_key]

        st.subheader("🔑 OpenAI Settings")
        openai_key = st.text_input(
            "OpenAI API Key",
            type="password",
            value=get_api_key() or "",
            help="Enter your OpenAI API key",
        )

        if not openai_key or not openai_key.strip():
            st.warning("Please enter your OpenAI API key")
            st.stop()
        else:
            openai_key = openai_key.strip()
            os.environ["OPENAI_API_KEY"] = openai_key
            os.environ["CHROMA_OPENAI_API_KEY"] = openai_key

        model_choice = st.selectbox(
            "OpenAI Model",
            options=["gpt-4.1-mini", "gpt-4.1", "gpt-4o"],
            help="Choose the OpenAI model for responses",
        )

        st.subheader("🔍 Retrieval Settings")
        n_docs = st.slider("Documents to retrieve", 1, 10, 3)
        mission_choice = st.selectbox(
            "Mission filter",
            options=["All missions", "Apollo 11", "Apollo 13", "Challenger"],
        )
        mission_filter = (
            None
            if mission_choice == "All missions"
            else mission_choice.lower().replace(" ", "_")
        )

        st.subheader("📊 Evaluation Settings")
        enable_evaluation = st.checkbox("Enable RAGAS Evaluation", value=RAGAS_AVAILABLE)

        if st.button("🗑️ Clear Conversation"):
            st.session_state.messages = []
            st.session_state.last_evaluation = None
            st.session_state.last_contexts = []
            st.rerun()

        metrics_container = st.container()

        if st.session_state.current_backend != selected_backend_key:
            st.session_state.current_backend = selected_backend_key
            st.cache_resource.clear()

    with st.spinner("Initializing RAG system..."):
        collection, success, error = initialize_rag_system(
            selected_backend["directory"],
            selected_backend["collection_name"],
        )

    if not success:
        st.error(f"Failed to initialize RAG system: {error}")
        st.stop()

    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            if message["role"] == "assistant" and message.get("sources"):
                _render_sources(message["sources"])

    evaluated_this_turn = False

    if prompt := st.chat_input("Ask about NASA space missions..."):
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            with st.spinner("Searching documents and generating response..."):
                docs_result = retrieve_documents(
                    collection,
                    prompt,
                    n_docs,
                    mission_filter,
                )

                context = ""
                contexts_list: List[str] = []
                source_summaries: List[Dict[str, Any]] = []
                if docs_result and docs_result.get("documents"):
                    retrieved_documents = docs_result["documents"][0]
                    retrieved_metadata = (docs_result.get("metadatas") or [[]])[0]
                    context = format_context(retrieved_documents, retrieved_metadata)
                    contexts_list = rag_client.format_attributed_contexts(
                        retrieved_documents, retrieved_metadata
                    )
                    st.session_state.last_contexts = contexts_list
                    for doc, meta in zip(retrieved_documents, retrieved_metadata):
                        meta = meta or {}
                        fp = meta.get("file_path")
                        source_name = Path(str(fp)).name if fp else (meta.get("source") or "Unknown")
                        source_summaries.append(
                            {
                                "source_name": source_name,
                                "mission": meta.get("mission", "unknown"),
                                "chunk_index": meta.get("chunk_index"),
                                "excerpt": doc[:280].strip() + ("..." if len(doc) > 280 else ""),
                            }
                        )

                response = generate_response(
                    openai_key,
                    prompt,
                    context,
                    st.session_state.messages[:-1],
                    model_choice,
                )

                if response is not None:
                    st.markdown(response)
                    _render_sources(source_summaries)

                    if enable_evaluation and RAGAS_AVAILABLE:
                        with st.spinner("Evaluating response quality..."):
                            evaluation_scores = evaluate_response_quality(
                                prompt,
                                response,
                                contexts_list,
                            )
                            st.session_state.last_evaluation = evaluation_scores
                            display_evaluation_metrics(evaluation_scores, metrics_container)
                            evaluated_this_turn = True

                    st.session_state.messages.append(
                        {
                            "role": "assistant",
                            "content": response,
                            "sources": source_summaries,
                        }
                    )
                else:
                    st.session_state.messages.pop()

    if not evaluated_this_turn and st.session_state.last_evaluation and enable_evaluation:
        display_evaluation_metrics(st.session_state.last_evaluation, metrics_container)


if __name__ == "__main__":
    main()
