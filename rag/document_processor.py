"""
DocumentProcessor — load PDFs, split into chunks, and attach metadata.

Handles multiple file uploads and merges them into a single list of
LangChain Document objects ready for embedding.
"""

from __future__ import annotations

import os
import tempfile
from pathlib import Path
from typing import BinaryIO, Optional

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader
from langchain_core.documents import Document as LCDocument

from utils.helpers import ensure_dir, sanitize_filename
from utils.logger import setup_logger

logger = setup_logger()

# ── Defaults ──────────────────────────────────────────────────────────────────
DEFAULT_CHUNK_SIZE = 1_000      # characters per chunk
DEFAULT_CHUNK_OVERLAP = 200     # character overlap between consecutive chunks
DEFAULT_SEPARATORS = ["\n\n", "\n", ".", "!", "?", " ", ""]


class DocumentProcessor:
    """
    Handles PDF ingestion: loading → splitting → metadata enrichment.

    Usage
    -----
    processor = DocumentProcessor()
    chunks = processor.process_pdf_bytes(pdf_bytes, filename="paper.pdf")
    """

    def __init__(
        self,
        chunk_size: int = DEFAULT_CHUNK_SIZE,
        chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
    ) -> None:
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self._splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=DEFAULT_SEPARATORS,
            length_function=len,
        )
        logger.info(
            "DocumentProcessor ready (chunk_size=%s, overlap=%s).",
            chunk_size,
            chunk_overlap,
        )

    # ── Public API ────────────────────────────────────────────────────────────

    def process_pdf_bytes(
        self, pdf_bytes: bytes, filename: str, user_id: Optional[int] = None
    ) -> tuple[list[LCDocument], int, int]:
        """
        Process raw PDF bytes into enriched LangChain document chunks.

        Args:
            pdf_bytes: Raw PDF content.
            filename:  Original filename (used in metadata).
            user_id:   Optional owner ID attached to metadata.

        Returns:
            Tuple of (chunks, page_count, chunk_count).

        Raises:
            ValueError: If the bytes do not appear to be a valid PDF.
            RuntimeError: If PDF parsing fails.
        """
        if not pdf_bytes[:4] == b"%PDF":
            raise ValueError(f"'{filename}' does not appear to be a valid PDF.")

        # Write to a temp file so PyPDFLoader can open it
        with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as tmp:
            tmp.write(pdf_bytes)
            tmp_path = tmp.name

        try:
            pages = self._load_pdf(tmp_path)
            page_count = len(pages)
            logger.info("Loaded %d pages from '%s'.", page_count, filename)

            # Enrich page-level metadata before splitting
            safe_name = sanitize_filename(filename)
            for i, page in enumerate(pages):
                page.metadata.update(
                    {
                        "source": safe_name,
                        "filename": filename,
                        "page": i + 1,
                        "total_pages": page_count,
                        "user_id": user_id,
                    }
                )

            chunks = self._split_documents(pages)
            # Attach chunk index so citations can reference exact position
            for idx, chunk in enumerate(chunks):
                chunk.metadata["chunk_index"] = idx

            logger.info(
                "Produced %d chunks from '%s' (%d pages).",
                len(chunks),
                filename,
                page_count,
            )
            return chunks, page_count, len(chunks)

        except Exception as exc:
            logger.error("Failed to process '%s': %s", filename, exc)
            raise RuntimeError(f"PDF processing failed for '{filename}': {exc}") from exc
        finally:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass

    def process_pdf_file(
        self, file_path: str | Path, user_id: Optional[int] = None
    ) -> tuple[list[LCDocument], int, int]:
        """
        Process a PDF already saved to disk.

        Args:
            file_path: Path to the PDF file.
            user_id:   Optional owner ID.

        Returns:
            Tuple of (chunks, page_count, chunk_count).
        """
        path = Path(file_path)
        if not path.exists():
            raise FileNotFoundError(f"File not found: {file_path}")
        pdf_bytes = path.read_bytes()
        return self.process_pdf_bytes(pdf_bytes, path.name, user_id=user_id)

    def process_multiple_pdfs(
        self,
        pdf_files: list[tuple[bytes, str]],
        user_id: Optional[int] = None,
    ) -> tuple[list[LCDocument], dict[str, dict]]:
        """
        Process multiple PDFs in sequence and aggregate statistics.

        Args:
            pdf_files: List of (pdf_bytes, filename) tuples.
            user_id:   Optional owner ID.

        Returns:
            Tuple of (all_chunks, stats_by_filename).
            stats_by_filename maps filename → {pages, chunks, error}.
        """
        all_chunks: list[LCDocument] = []
        stats: dict[str, dict] = {}

        for pdf_bytes, filename in pdf_files:
            try:
                chunks, pages, n_chunks = self.process_pdf_bytes(
                    pdf_bytes, filename, user_id=user_id
                )
                all_chunks.extend(chunks)
                stats[filename] = {"pages": pages, "chunks": n_chunks, "error": None}
            except Exception as exc:
                logger.error("Skipping '%s' — error: %s", filename, exc)
                stats[filename] = {"pages": 0, "chunks": 0, "error": str(exc)}

        logger.info(
            "Processed %d PDFs → %d total chunks.", len(pdf_files), len(all_chunks)
        )
        return all_chunks, stats

    def save_pdf_to_disk(
        self, pdf_bytes: bytes, filename: str, user_id: int
    ) -> str:
        """
        Persist uploaded PDF bytes under uploads/<user_id>/.

        Args:
            pdf_bytes: Raw PDF content.
            filename:  Original filename.
            user_id:   Owning user's ID.

        Returns:
            Absolute path string to the saved file.
        """
        upload_dir = ensure_dir(Path("uploads") / str(user_id))
        safe_name = sanitize_filename(filename)
        dest = upload_dir / safe_name
        # Avoid overwriting: append counter if needed
        stem, suffix = os.path.splitext(safe_name)
        counter = 1
        while dest.exists():
            dest = upload_dir / f"{stem}_{counter}{suffix}"
            counter += 1
        dest.write_bytes(pdf_bytes)
        logger.info("Saved PDF to '%s'.", dest)
        return str(dest)

    # ── Internal helpers ──────────────────────────────────────────────────────

    def _load_pdf(self, path: str) -> list[LCDocument]:
        """Load pages from a PDF file via PyPDFLoader."""
        loader = PyPDFLoader(path)
        return loader.load()

    def _split_documents(self, docs: list[LCDocument]) -> list[LCDocument]:
        """Split documents into chunks using the configured splitter."""
        return self._splitter.split_documents(docs)

    @staticmethod
    def get_document_summary_text(chunks: list[LCDocument], max_chars: int = 3_000) -> str:
        """
        Concatenate a sample of chunk texts for a quick summary preview.

        Args:
            chunks:    List of document chunks.
            max_chars: Maximum character budget.

        Returns:
            Concatenated text string.
        """
        combined = "\n\n".join(c.page_content for c in chunks)
        if len(combined) > max_chars:
            combined = combined[:max_chars] + "\n\n[... content truncated ...]"
        return combined
