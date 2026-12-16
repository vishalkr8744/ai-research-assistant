"""
VectorStoreManager — per-user FAISS index lifecycle.

Each user gets a dedicated directory under vectorstore/<user_id>/.
The index is created on first upload and updated (merged) on subsequent
uploads, so the store accumulates all of the user's documents.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Optional

from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document as LCDocument
from langchain_huggingface import HuggingFaceEmbeddings

from utils.helpers import ensure_dir
from utils.logger import setup_logger

logger = setup_logger()

# ── Embedding model ───────────────────────────────────────────────────────────
EMBED_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
VECTORSTORE_ROOT = Path("vectorstore")
INDEX_DIR_NAME = "faiss_index"
TOP_K_DEFAULT = 5


class VectorStoreManager:
    """
    Manages per-user FAISS vector stores backed by
    ``sentence-transformers/all-MiniLM-L6-v2`` embeddings.

    Usage
    -----
    vsm = VectorStoreManager()
    vsm.add_documents(user_id=1, chunks=chunks)
    results = vsm.similarity_search(user_id=1, query="...", k=5)
    """

    def __init__(self) -> None:
        logger.info("Loading embedding model '%s' …", EMBED_MODEL_NAME)
        self._embeddings = HuggingFaceEmbeddings(
            model_name=EMBED_MODEL_NAME,
            model_kwargs={"device": "cpu"},
            encode_kwargs={"normalize_embeddings": True},
        )
        # Cache open FAISS indices: {user_id: FAISS}
        self._stores: dict[int, FAISS] = {}
        logger.info("VectorStoreManager ready.")

    # ── Public API ────────────────────────────────────────────────────────────

    def add_documents(self, user_id: int, chunks: list[LCDocument]) -> int:
        """
        Embed *chunks* and upsert them into the user's FAISS index.

        If an index already exists on disk it is loaded first and the new
        vectors are merged in; the merged index is then re-saved.

        Args:
            user_id: Owning user's primary key.
            chunks:  LangChain Document objects to embed.

        Returns:
            Total number of vectors now in the user's index.
        """
        if not chunks:
            logger.warning("add_documents called with empty chunk list.")
            return 0

        logger.info(
            "Embedding %d chunks for user %d …", len(chunks), user_id
        )

        existing = self._load_store(user_id)

        if existing is not None:
            existing.add_documents(chunks)
            self._stores[user_id] = existing
        else:
            new_store = FAISS.from_documents(chunks, self._embeddings)
            self._stores[user_id] = new_store

        self._save_store(user_id)
        total = self._stores[user_id].index.ntotal
        logger.info(
            "Index for user %d now has %d vectors.", user_id, total
        )
        return total

    def similarity_search(
        self,
        user_id: int,
        query: str,
        k: int = TOP_K_DEFAULT,
        score_threshold: float = 0.0,
    ) -> list[LCDocument]:
        """
        Retrieve the *k* most semantically similar chunks.

        Args:
            user_id:         Owning user's primary key.
            query:           Natural-language search query.
            k:               Number of results to return.
            score_threshold: Minimum similarity score (0–1).

        Returns:
            List of matching Document objects (may be empty).
        """
        store = self._get_or_load_store(user_id)
        if store is None:
            logger.warning("No vector store found for user %d.", user_id)
            return []

        try:
            if score_threshold > 0.0:
                results = store.similarity_search_with_score(query, k=k)
                return [
                    doc
                    for doc, score in results
                    if score >= score_threshold
                ]
            return store.similarity_search(query, k=k)
        except Exception as exc:
            logger.error("similarity_search failed for user %d: %s", user_id, exc)
            return []

    def similarity_search_with_scores(
        self, user_id: int, query: str, k: int = TOP_K_DEFAULT
    ) -> list[tuple[LCDocument, float]]:
        """
        Like :meth:`similarity_search` but also returns relevance scores.

        Returns:
            List of (Document, score) tuples, highest score first.
        """
        store = self._get_or_load_store(user_id)
        if store is None:
            return []
        try:
            return store.similarity_search_with_score(query, k=k)
        except Exception as exc:
            logger.error("similarity_search_with_scores failed: %s", exc)
            return []

    def has_store(self, user_id: int) -> bool:
        """Return True if a persisted index exists for *user_id*."""
        return self._index_path(user_id).exists()

    def get_vector_count(self, user_id: int) -> int:
        """Return the number of vectors in the user's index (0 if none)."""
        store = self._get_or_load_store(user_id)
        if store is None:
            return 0
        return store.index.ntotal

    def delete_store(self, user_id: int) -> None:
        """Delete the persisted FAISS index for a user."""
        import shutil

        idx_path = self._index_path(user_id)
        if idx_path.exists():
            shutil.rmtree(idx_path)
            logger.info("Deleted vector store for user %d.", user_id)
        self._stores.pop(user_id, None)

    def format_context(self, docs: list[LCDocument], max_chars: int = 4_000) -> str:
        """
        Concatenate retrieved chunks into a numbered context block.

        Args:
            docs:      Retrieved documents.
            max_chars: Hard character cap on the assembled context.

        Returns:
            Formatted context string.
        """
        parts: list[str] = []
        used = 0
        for i, doc in enumerate(docs, start=1):
            src = doc.metadata.get("filename", doc.metadata.get("source", "unknown"))
            page = doc.metadata.get("page", "?")
            header = f"[{i}] Source: {src}, Page: {page}"
            body = doc.page_content.strip()
            snippet = f"{header}\n{body}"
            if used + len(snippet) > max_chars:
                break
            parts.append(snippet)
            used += len(snippet)
        return "\n\n---\n\n".join(parts)

    # ── Internal helpers ──────────────────────────────────────────────────────

    def _index_path(self, user_id: int) -> Path:
        return VECTORSTORE_ROOT / str(user_id) / INDEX_DIR_NAME

    def _save_store(self, user_id: int) -> None:
        idx_path = self._index_path(user_id)
        ensure_dir(idx_path)
        self._stores[user_id].save_local(str(idx_path))
        logger.debug("Saved FAISS index for user %d → %s", user_id, idx_path)

    def _load_store(self, user_id: int) -> Optional[FAISS]:
        """Load index from disk (or return None if it doesn't exist)."""
        idx_path = self._index_path(user_id)
        if not idx_path.exists():
            return None
        try:
            store = FAISS.load_local(
                str(idx_path),
                self._embeddings,
                allow_dangerous_deserialization=True,
            )
            logger.debug("Loaded FAISS index for user %d.", user_id)
            return store
        except Exception as exc:
            logger.error("Failed to load index for user %d: %s", user_id, exc)
            return None

    def _get_or_load_store(self, user_id: int) -> Optional[FAISS]:
        """Return in-memory store, loading from disk if necessary."""
        if user_id not in self._stores:
            store = self._load_store(user_id)
            if store is not None:
                self._stores[user_id] = store
        return self._stores.get(user_id)
