"""Semantic retrieval, query-level mission inference, and source-attributed context formatting."""

import os
from pathlib import Path
from typing import Dict, List, Optional

import chromadb
from chromadb.config import Settings
from openai import OpenAI

from openai_config import get_api_key, openai_client_options


def discover_chroma_backends(extra_roots: Optional[List[Path]] = None) -> Dict[str, Dict[str, str]]:
    """Discover available ChromaDB persistent backends in the project directory."""
    candidates = list(extra_roots or []) + [Path("."), Path(__file__).resolve().parent]
    search_roots = []
    seen_roots = set()
    for candidate_root in candidates:
        resolved_root = candidate_root.resolve()
        if resolved_root not in seen_roots and resolved_root.is_dir():
            seen_roots.add(resolved_root)
            search_roots.append(candidate_root)

    discovered_dirs = []
    seen_dirs = set()
    for root in search_roots:
        for directory in sorted(root.glob("chroma*")):
            if not directory.is_dir():
                continue
            resolved_dir = directory.resolve()
            if resolved_dir not in seen_dirs:
                seen_dirs.add(resolved_dir)
                discovered_dirs.append(directory)

    healthy_backends: Dict[str, Dict[str, str]] = {}
    fallback_backends: Dict[str, Dict[str, str]] = {}

    for directory in discovered_dirs:
        try:
            client = chromadb.PersistentClient(
                path=str(directory),
                settings=Settings(anonymized_telemetry=False),
            )
            collections = client.list_collections()
            for collection_info in collections:
                collection_name = getattr(collection_info, "name", str(collection_info))
                collection = client.get_collection(collection_name)
                count = collection.count()
                key = f"{directory.resolve()}::{collection_name}"
                entry = {
                    "directory": str(directory.resolve()),
                    "collection_name": collection_name,
                    "display_name": f"{directory.name} / {collection_name} ({count} chunks)",
                }
                if count > 0:
                    healthy_backends[key] = entry
                else:
                    fallback_backends[key] = entry
        except Exception as exc:
            key = f"{directory.resolve()}::unavailable"
            fallback_backends[key] = {
                "directory": str(directory.resolve()),
                "collection_name": "nasa_space_missions_text",
                "display_name": f"{directory.name} / unavailable: {type(exc).__name__}"[:100],
            }

    return {**healthy_backends, **fallback_backends}


def initialize_rag_system(chroma_dir: str, collection_name: str):
    """Initialize the RAG system with a persistent ChromaDB collection."""
    if not chroma_dir or not collection_name:
        raise ValueError("A ChromaDB directory and collection name are required")
    client = chromadb.PersistentClient(
        path=chroma_dir,
        settings=Settings(anonymized_telemetry=False),
    )
    collection = client.get_collection(name=collection_name)
    return collection, True, None


def _infer_mission_from_query(query: str) -> Optional[str]:
    """Infer mission metadata filter when the query unambiguously names a single NASA mission."""
    lowered = query.lower()
    detected = set()
    if "apollo 11" in lowered or "apollo11" in lowered or "as-506" in lowered:
        detected.add("apollo_11")
    if "apollo 13" in lowered or "apollo13" in lowered:
        detected.add("apollo_13")
    if "challenger" in lowered or "sts-51l" in lowered or "sts 51l" in lowered or "51-l" in lowered:
        detected.add("challenger")
    if len(detected) == 1:
        return next(iter(detected))
    return None


def retrieve_documents(
    collection,
    query: str,
    n_results: int = 3,
    mission_filter: Optional[str] = None,
) -> Optional[Dict]:
    """Retrieve deduplicated, distance-sorted documents from ChromaDB with optional mission routing."""
    if not query or not query.strip():
        raise ValueError("query must not be empty")
    if n_results <= 0:
        raise ValueError("n_results must be greater than zero")
    collection_count = collection.count()
    if collection_count == 0:
        return {"documents": [[]], "metadatas": [[]], "ids": [[]], "distances": [[]]}

    api_key = get_api_key()
    if not api_key:
        raise RuntimeError("Set OPENAI_API_KEY before running semantic retrieval")
    embedding_model = (collection.metadata or {}).get(
        "embedding_model",
        os.getenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small"),
    )
    embedding_response = OpenAI(**openai_client_options(api_key), timeout=60.0).embeddings.create(
        model=embedding_model,
        input=query.strip(),
    )
    where = None
    if mission_filter and mission_filter.strip().lower() not in {"all", "all missions"}:
        where = {"mission": mission_filter.strip().lower().replace(" ", "_")}
    else:
        inferred_mission = _infer_mission_from_query(query)
        if inferred_mission:
            where = {"mission": inferred_mission}

    candidate_k = min(max(n_results * 2, n_results), collection_count)
    results = collection.query(
        query_embeddings=[embedding_response.data[0].embedding],
        n_results=candidate_k,
        where=where,
    )
    documents = ((results.get("documents") or [[]])[0]) or []
    metadatas = list(((results.get("metadatas") or [[]])[0]) or [])
    ids = list(((results.get("ids") or [[]])[0]) or [])
    distances = list(((results.get("distances") or [[]])[0]) or [])
    metadatas.extend({} for _ in range(len(documents) - len(metadatas)))
    ids.extend(None for _ in range(len(documents) - len(ids)))
    distances.extend(None for _ in range(len(documents) - len(distances)))

    seen = set()
    ordered = sorted(
        zip(documents, metadatas, ids, distances),
        key=lambda item: float("inf") if item[3] is None else item[3],
    )
    unique = []
    for document, metadata, doc_id, distance in ordered:
        normalized = (document or "").strip()
        if not normalized or normalized in seen:
            continue
        seen.add(normalized)
        unique.append((document, metadata, doc_id, distance))
        if len(unique) >= n_results:
            break

    return {
        "documents": [[item[0] for item in unique]],
        "metadatas": [[item[1] for item in unique]],
        "ids": [[item[2] for item in unique]],
        "distances": [[item[3] for item in unique]],
    }


def format_attributed_contexts(documents: List[str], metadatas: List[Dict]) -> List[str]:
    """Return deduplicated chunk strings prefixed with structured source attribution headers."""
    if not documents:
        return []

    attributed: List[str] = []
    seen = set()
    source_number = 0
    for index, document in enumerate(documents):
        if not document or not document.strip() or document.strip() in seen:
            continue
        seen.add(document.strip())
        source_number += 1
        metadata = metadatas[index] if index < len(metadatas) else {}
        metadata = metadata or {}
        mission = str(metadata.get("mission", "Unknown mission")).replace("_", " ").title()
        file_path = metadata.get("file_path")
        source = Path(str(file_path)).name if file_path else (metadata.get("source") or "Unknown source")
        category = str(metadata.get("document_category", "general")).replace("_", " ").title()
        chunk_index = metadata.get("chunk_index")
        chunk_label = f", chunk {chunk_index}" if chunk_index is not None else ""
        content = document[:3000]
        attributed.append(
            f"--- Source {source_number}: {source}{chunk_label} | Mission: {mission} | Category: {category} ---\n"
            f"{content}"
        )
    return attributed


def format_context(documents: List[str], metadatas: List[Dict]) -> str:
    """Format retrieved documents into a unified source-attributed prompt context block."""
    attributed = format_attributed_contexts(documents, metadatas)
    if not attributed:
        return ""
    return "Retrieved NASA mission sources:\n\n" + "\n\n".join(attributed)
