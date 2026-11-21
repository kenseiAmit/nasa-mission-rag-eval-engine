#!/usr/bin/env python3
"""
ChromaDB Embedding Pipeline for NASA Primary-Source Space Mission Archives.

Processes plain-text NASA mission transcripts and technical evaluation reports
from Apollo 11, Apollo 13, and Challenger (STS-51L) into a persistent ChromaDB
vector index backed by OpenAI embeddings (`text-embedding-3-small`, cosine HNSW).
"""

import argparse
from datetime import datetime
import hashlib
import json
import logging
from pathlib import Path
import re
import time
from typing import Any, Dict, List, Optional, Tuple

import chromadb
from chromadb.config import Settings
from openai import OpenAI

from openai_config import get_api_key, openai_client_options

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    handlers=[logging.StreamHandler()],
)
logger = logging.getLogger(__name__)


class ChromaEmbeddingPipelineTextOnly:
    """Idempotent document chunking and ChromaDB embedding pipeline for NASA text archives."""

    def __init__(
        self,
        openai_api_key: Optional[str] = None,
        chroma_persist_directory: str = "./chroma_db",
        collection_name: str = "nasa_space_missions_text",
        embedding_model: str = "text-embedding-3-small",
        chunk_size: int = 1000,
        chunk_overlap: int = 200,
    ):
        if chunk_size <= 0:
            raise ValueError("chunk_size must be greater than zero")
        if chunk_overlap < 0 or chunk_overlap >= chunk_size:
            raise ValueError("chunk_overlap must be between zero and chunk_size - 1")

        self.openai_client = (
            OpenAI(**openai_client_options(openai_api_key), timeout=60.0)
            if openai_api_key and openai_api_key.strip()
            else None
        )
        self.chroma_persist_directory = str(chroma_persist_directory)
        self.collection_name = collection_name
        self.embedding_model = embedding_model
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.chroma_client = chromadb.PersistentClient(
            path=self.chroma_persist_directory,
            settings=Settings(anonymized_telemetry=False),
        )
        self.collection = self.chroma_client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine", "embedding_model": embedding_model},
        )

    @staticmethod
    def _normalize_file_path(file_path: Path) -> str:
        """Normalize file_path to a portable relative path when under cwd."""
        try:
            return file_path.resolve().relative_to(Path.cwd().resolve()).as_posix()
        except ValueError:
            return str(file_path)

    def chunk_text(self, text: str, metadata: Dict[str, Any]) -> List[Tuple[str, Dict[str, Any]]]:
        """Split text into sentence/line-aligned chunks with overlap and chunk_index metadata."""
        if not text:
            return []

        chunks = []
        start = 0
        chunk_index = 0
        while start < len(text):
            end = min(start + self.chunk_size, len(text))
            if end < len(text):
                boundaries = [
                    text.rfind("\n", start, end) + 1,
                    text.rfind(". ", start, end) + 1,
                    text.rfind("? ", start, end) + 1,
                    text.rfind("! ", start, end) + 1,
                ]
                boundary = max(boundaries)
                if boundary > start + self.chunk_overlap:
                    end = boundary

            chunk = text[start:end]
            if chunk.strip():
                chunk_metadata = dict(metadata)
                chunk_metadata["chunk_index"] = chunk_index
                chunks.append((chunk, chunk_metadata))
                chunk_index += 1

            if end == len(text):
                break
            start = end - self.chunk_overlap

        return chunks

    def check_document_exists(self, doc_id: str) -> bool:
        """Check if a document with the given ID already exists in the collection."""
        return bool(self.collection.get(ids=[doc_id]).get("ids"))

    def update_document(self, doc_id: str, text: str, metadata: Dict[str, Any]) -> bool:
        """Update an existing document in the collection."""
        try:
            embedding = self.get_embedding(text)
            self.collection.update(
                ids=[doc_id],
                documents=[text],
                metadatas=[metadata],
                embeddings=[embedding],
            )
            logger.debug("Updated document: %s", doc_id)
            return True
        except Exception as exc:
            logger.error("Error updating document %s (%s)", doc_id, type(exc).__name__)
            return False

    def delete_documents_by_source(self, source_pattern: str) -> int:
        """Delete all documents whose `source` metadata contains `source_pattern`."""
        if not source_pattern or not source_pattern.strip():
            raise ValueError("source_pattern must not be empty")
        try:
            all_docs = self.collection.get(include=["metadatas"])
            ids_to_delete = []
            for i, metadata in enumerate(all_docs.get("metadatas") or []):
                if source_pattern in (metadata or {}).get("source", ""):
                    ids_to_delete.append(all_docs["ids"][i])

            if ids_to_delete:
                self.collection.delete(ids=ids_to_delete)
                logger.info(
                    "Deleted %d documents matching source pattern: %s",
                    len(ids_to_delete),
                    source_pattern,
                )
                return len(ids_to_delete)
            logger.info("No documents found matching source pattern: %s", source_pattern)
            return 0
        except Exception as exc:
            logger.error("Error deleting documents by source (%s)", type(exc).__name__)
            raise

    def get_file_documents(self, file_path: Path) -> List[str]:
        """Get all document IDs associated with a specific source file."""
        try:
            mission = self.extract_mission_from_path(file_path)
            normalized_path = self._normalize_file_path(file_path)
            raw_path = str(file_path)

            all_docs = self.collection.get(include=["metadatas"])
            file_doc_ids = []
            for i, metadata in enumerate(all_docs.get("metadatas") or []):
                meta = metadata or {}
                stored_path = meta.get("file_path")
                if stored_path in {normalized_path, raw_path} or (
                    stored_path is None
                    and meta.get("source") == file_path.stem
                    and meta.get("mission") == mission
                ):
                    file_doc_ids.append(all_docs["ids"][i])

            return file_doc_ids
        except Exception as exc:
            logger.error("Error getting file documents (%s)", type(exc).__name__)
            raise

    def get_embedding(self, text: str) -> List[float]:
        """Get OpenAI embedding for a single text string."""
        return self.get_embeddings([text])[0]

    def get_embeddings(self, texts: List[str]) -> List[List[float]]:
        """Create embeddings for a batch of text chunks."""
        if not texts:
            return []
        if self.openai_client is None:
            raise RuntimeError("An OpenAI API key is required to create embeddings")
        try:
            response = self.openai_client.embeddings.create(
                model=self.embedding_model,
                input=texts,
            )
            items = sorted(response.data, key=lambda item: item.index)
            return [item.embedding for item in items]
        except Exception as exc:
            logger.error("Embedding request failed (%s)", type(exc).__name__)
            raise RuntimeError("OpenAI embedding request failed") from None

    def generate_document_id(self, file_path: Path, metadata: Dict[str, Any]) -> str:
        """Generate deterministic document ID from mission, source, SHA-1 path hash, and chunk index."""
        mission = (
            re.sub(r"[^a-zA-Z0-9]+", "_", str(metadata.get("mission", "unknown")))
            .strip("_")
            .lower()
        )
        source = (
            re.sub(r"[^a-zA-Z0-9]+", "_", str(metadata.get("source", "document")))
            .strip("_")
            .lower()
        )
        source_path = str(metadata.get("file_path") or self._normalize_file_path(file_path))
        path_hash = hashlib.sha1(source_path.encode("utf-8")).hexdigest()[:10]
        chunk_index = int(metadata.get("chunk_index", 0))
        return f"{mission}_{source}_{path_hash}_chunk_{chunk_index:04d}"

    def process_text_file(self, file_path: Path) -> List[Tuple[str, Dict[str, Any]]]:
        """Read a plain text archive file and return `(chunk, metadata)` pairs."""
        try:
            with open(file_path, "r", encoding="utf-8") as handle:
                content = handle.read()

            if not content.strip():
                return []

            metadata = {
                "source": file_path.stem,
                "file_path": self._normalize_file_path(file_path),
                "file_type": "text",
                "content_type": "full_text",
                "mission": self.extract_mission_from_path(file_path),
                "data_type": self.extract_data_type_from_path(file_path),
                "document_category": self.extract_document_category_from_filename(file_path.name),
                "file_size": len(content),
                "processed_timestamp": datetime.now().isoformat(),
            }

            return self.chunk_text(content, metadata)
        except Exception as exc:
            logger.error("Error processing text file %s (%s)", file_path, type(exc).__name__)
            raise

    def extract_mission_from_path(self, file_path: Path) -> str:
        """Extract canonical mission identifier from file path."""
        path_str = str(file_path).lower()
        if "apollo11" in path_str or "apollo_11" in path_str:
            return "apollo_11"
        if "apollo13" in path_str or "apollo_13" in path_str:
            return "apollo_13"
        if "challenger" in path_str:
            return "challenger"
        return "unknown"

    def extract_data_type_from_path(self, file_path: Path) -> str:
        """Extract archive data type from file path."""
        path_str = str(file_path).lower()
        if "transcript" in path_str:
            return "transcript"
        if "textract" in path_str:
            return "textract_extracted"
        if "audio" in path_str:
            return "audio_transcript"
        if "flight_plan" in path_str:
            return "flight_plan"
        return "document"

    def extract_document_category_from_filename(self, filename: str) -> str:
        """Extract NASA document category from filename."""
        filename_lower = filename.lower()
        if "pao" in filename_lower:
            return "public_affairs_officer"
        if "cm" in filename_lower:
            return "command_module"
        if "tec" in filename_lower:
            return "technical"
        if "flight_plan" in filename_lower:
            return "flight_plan"
        if "mission_audio" in filename_lower:
            return "mission_audio"
        if "ntrs" in filename_lower:
            return "nasa_archive"
        if "19900066485" in filename_lower:
            return "technical_report"
        if "19710015566" in filename_lower:
            return "mission_report"
        if "full_text" in filename_lower:
            return "complete_document"
        return "general_document"

    def scan_text_files_only(self, base_path: str) -> List[Path]:
        """Scan mission subdirectories (`apollo11`, `apollo13`, `challenger`) for `.txt` files."""
        base = Path(base_path)
        if not base.is_dir():
            raise FileNotFoundError(f"Data directory does not exist: {base}")

        data_dirs = ["apollo11", "apollo13", "challenger"]
        search_base = base
        if not any((base / d).is_dir() for d in data_dirs) and (base / "data_text").is_dir():
            search_base = base / "data_text"

        files_to_process = []
        for data_dir in data_dirs:
            dir_path = search_base / data_dir
            if dir_path.exists():
                logger.info("Scanning directory: %s", dir_path)
                text_files = sorted(dir_path.glob("**/*.txt"))
                files_to_process.extend(text_files)
                logger.info("Found %d text files in %s", len(text_files), data_dir)

        filtered_files = []
        for file_path in files_to_process:
            if (
                file_path.name.startswith(".")
                or "summary" in file_path.name.lower()
                or file_path.suffix.lower() != ".txt"
            ):
                continue
            filtered_files.append(file_path)

        logger.info("Total text files to process: %d", len(filtered_files))
        return filtered_files

    def add_documents_to_collection(
        self,
        documents: List[Tuple[str, Dict[str, Any]]],
        file_path: Path,
        batch_size: int = 50,
        update_mode: str = "skip",
    ) -> Dict[str, int]:
        """Batch-embed and persist chunks into ChromaDB using `skip`, `update`, or `replace` semantics."""
        if update_mode not in {"skip", "update", "replace"}:
            raise ValueError("update_mode must be one of: skip, update, replace")
        if batch_size <= 0:
            raise ValueError("batch_size must be greater than zero")
        if not documents:
            return {"added": 0, "updated": 0, "skipped": 0}

        stats = {"added": 0, "updated": 0, "skipped": 0}
        file_doc_ids = self.get_file_documents(file_path)
        current_ids = {
            self.generate_document_id(file_path, metadata) for _, metadata in documents
        }
        stale_ids = [doc_id for doc_id in file_doc_ids if doc_id not in current_ids]
        staged_batches = []
        seen_existing_ids = set()

        for offset in range(0, len(documents), batch_size):
            batch = documents[offset : offset + batch_size]
            ids = [self.generate_document_id(file_path, metadata) for _, metadata in batch]
            existing_ids = set(self.collection.get(ids=ids).get("ids", []))
            seen_existing_ids.update(existing_ids)
            if update_mode == "skip":
                stats["skipped"] += sum(doc_id in existing_ids for doc_id in ids)
                write_indexes = [i for i, doc_id in enumerate(ids) if doc_id not in existing_ids]
            else:
                write_indexes = list(range(len(batch)))

            if not write_indexes:
                continue
            write_ids = [ids[i] for i in write_indexes]
            write_docs = [batch[i][0] for i in write_indexes]
            write_metadata = [batch[i][1] for i in write_indexes]
            embeddings = self.get_embeddings(write_docs)
            update_indexes = [
                i
                for i, doc_id in enumerate(write_ids)
                if update_mode == "update" and doc_id in existing_ids
            ]
            add_indexes = [i for i in range(len(write_ids)) if i not in update_indexes]
            staged_batches.append(
                (write_ids, write_docs, write_metadata, embeddings, update_indexes, add_indexes)
            )

        if update_mode == "replace":
            ids_to_remove = sorted(set(file_doc_ids) | seen_existing_ids)
            if ids_to_remove:
                self.collection.delete(ids=ids_to_remove)
        elif update_mode == "update" and stale_ids:
            self.collection.delete(ids=stale_ids)

        for write_ids, write_docs, write_metadata, embeddings, update_indexes, add_indexes in staged_batches:
            if update_indexes:
                self.collection.update(
                    ids=[write_ids[i] for i in update_indexes],
                    documents=[write_docs[i] for i in update_indexes],
                    metadatas=[write_metadata[i] for i in update_indexes],
                    embeddings=[embeddings[i] for i in update_indexes],
                )
                stats["updated"] += len(update_indexes)
            if add_indexes:
                self.collection.add(
                    ids=[write_ids[i] for i in add_indexes],
                    documents=[write_docs[i] for i in add_indexes],
                    metadatas=[write_metadata[i] for i in add_indexes],
                    embeddings=[embeddings[i] for i in add_indexes],
                )
                stats["added"] += len(add_indexes)
        return stats

    def process_all_text_data(
        self,
        base_path: str,
        update_mode: str = "skip",
        batch_size: int = 50,
    ) -> Dict[str, Any]:
        """Process all mission text files and persist embeddings into ChromaDB."""
        stats: Dict[str, Any] = {
            "files_processed": 0,
            "documents_added": 0,
            "documents_updated": 0,
            "documents_skipped": 0,
            "errors": 0,
            "total_chunks": 0,
            "missions": {},
        }

        if update_mode not in {"skip", "update", "replace"}:
            raise ValueError("update_mode must be one of: skip, update, replace")
        if batch_size <= 0:
            raise ValueError("batch_size must be greater than zero")
        files = self.scan_text_files_only(base_path)
        for file_path in files:
            mission = self.extract_mission_from_path(file_path)
            mission_stats = stats["missions"].setdefault(
                mission,
                {"files": 0, "chunks": 0, "added": 0, "updated": 0, "skipped": 0},
            )
            try:
                documents = self.process_text_file(file_path)
                result = self.add_documents_to_collection(
                    documents,
                    file_path,
                    batch_size=batch_size,
                    update_mode=update_mode,
                )
            except Exception as exc:
                stats["errors"] += 1
                logger.error("Failed to process %s (%s)", file_path, type(exc).__name__)
                continue

            stats["files_processed"] += 1
            stats["total_chunks"] += len(documents)
            mission_stats["files"] += 1
            mission_stats["chunks"] += len(documents)
            for key in ("added", "updated", "skipped"):
                mission_stats[key] += result[key]
                stats[f"documents_{key}"] += result[key]

        return stats

    def get_collection_info(self) -> Dict[str, Any]:
        """Get summary metadata about the ChromaDB collection."""
        return {
            "collection_name": self.collection.name,
            "document_count": self.collection.count(),
            "metadata": self.collection.metadata or {},
        }

    def query_collection(self, query_text: str, n_results: int = 5) -> Dict[str, Any]:
        """Run a direct semantic similarity query against the collection."""
        if n_results <= 0:
            raise ValueError("n_results must be greater than zero")
        if self.collection.count() == 0:
            return {"documents": [[]], "metadatas": [[]], "ids": [[]], "distances": [[]]}
        return self.collection.query(
            query_embeddings=[self.get_embedding(query_text)],
            n_results=min(n_results, self.collection.count()),
        )

    def get_collection_stats(self) -> Dict[str, Any]:
        """Aggregate chunk counts by mission, data_type, document_category, and file_type."""
        all_docs = self.collection.get(include=["metadatas"])
        metadatas = all_docs.get("metadatas") or []

        stats: Dict[str, Any] = {
            "collection_name": self.collection.name,
            "total_documents": len(metadatas),
            "missions": {},
            "data_types": {},
            "document_categories": {},
            "file_types": {},
        }

        for raw_meta in metadatas:
            metadata = raw_meta or {}
            mission = metadata.get("mission", "unknown")
            data_type = metadata.get("data_type", "unknown")
            doc_category = metadata.get("document_category", "unknown")
            file_type = metadata.get("file_type", "unknown")

            stats["missions"][mission] = stats["missions"].get(mission, 0) + 1
            stats["data_types"][data_type] = stats["data_types"].get(data_type, 0) + 1
            stats["document_categories"][doc_category] = (
                stats["document_categories"].get(doc_category, 0) + 1
            )
            stats["file_types"][file_type] = stats["file_types"].get(file_type, 0) + 1

        return stats


def main() -> None:
    """CLI entry point for indexing and inspecting NASA archive collections."""
    parser = argparse.ArgumentParser(description="ChromaDB Embedding Pipeline for NASA Archives")
    parser.add_argument("--data-path", default="./data_text", help="Path to mission text directories")
    parser.add_argument("--openai-key", default=get_api_key(), help="OpenAI API key")
    parser.add_argument("--chroma-dir", default="./chroma_db_openai", help="ChromaDB persist directory")
    parser.add_argument("--collection-name", default="nasa_space_missions_text", help="Collection name")
    parser.add_argument("--embedding-model", default="text-embedding-3-small", help="OpenAI embedding model")
    parser.add_argument("--chunk-size", type=int, default=1000, help="Text chunk size")
    parser.add_argument("--chunk-overlap", type=int, default=200, help="Chunk overlap size")
    parser.add_argument("--batch-size", type=int, default=100, help="Batch size for processing")
    parser.add_argument(
        "--update-mode",
        choices=["skip", "update", "replace"],
        default="skip",
        help="How to handle existing documents: skip, update, or replace",
    )
    parser.add_argument("--test-query", help="Optional test query after processing")
    parser.add_argument("--stats-only", action="store_true", help="Only show collection statistics")
    parser.add_argument("--delete-source", help="Delete all documents matching source pattern")

    args = parser.parse_args()

    if not args.stats_only and not args.delete_source and not args.openai_key:
        parser.error("Provide --openai-key or set OPENAI_API_KEY to process or query documents.")

    pipeline = ChromaEmbeddingPipelineTextOnly(
        openai_api_key=args.openai_key,
        chroma_persist_directory=args.chroma_dir,
        collection_name=args.collection_name,
        embedding_model=args.embedding_model,
        chunk_size=args.chunk_size,
        chunk_overlap=args.chunk_overlap,
    )

    if args.delete_source:
        pipeline.delete_documents_by_source(args.delete_source)
        return

    if args.stats_only:
        stats = pipeline.get_collection_stats()
        print(json.dumps(stats, indent=2))
        return

    start_time = time.time()
    stats = pipeline.process_all_text_data(
        args.data_path,
        update_mode=args.update_mode,
        batch_size=args.batch_size,
    )
    processing_time = time.time() - start_time

    logger.info("Files processed: %d | Total chunks: %d | Elapsed: %.2fs",
                stats["files_processed"], stats["total_chunks"], processing_time)

    if args.test_query:
        results = pipeline.query_collection(args.test_query)
        if results and "documents" in results:
            for idx, doc in enumerate(results["documents"][0][:3], start=1):
                logger.info("Result %d: %s...", idx, doc[:200])


if __name__ == "__main__":
    main()
