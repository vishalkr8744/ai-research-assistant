"""
CitationAgent — extract, format, and validate bibliographic citations.

Identifies references within documents, normalises them to standard
citation styles (APA, MLA, Chicago), and generates bibliographies.
"""

from __future__ import annotations

import os

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.documents import Document as LCDocument
from langchain_groq import ChatGroq

from utils.logger import setup_logger

logger = setup_logger()

_SYSTEM_PROMPT = """You are a meticulous Academic Citation Specialist with expertise \
in APA 7th edition, MLA 9th edition, and Chicago 17th edition citation styles.

Your tasks:
1. **Extract** all references, sources, and citations mentioned in the text.
2. **Format** each citation in the requested style.
3. **Generate** a properly ordered bibliography / reference list.
4. **Annotate** each source with a one-sentence description of its relevance.
5. If no formal citations are found, extract all named sources, authors, publications,
   URLs, and data sources mentioned anywhere in the text.

Output must be clean, properly formatted Markdown.
Never invent citations not present in the source material."""


class CitationAgent:
    """
    Citation extraction and formatting agent.

    Args:
        api_key:     Groq API key (defaults to GROQ_API_KEY env var).
        temperature: Very low temperature for precision (default 0.0).
    """

    def __init__(
        self,
        api_key: str | None = None,
        temperature: float = 0.0,
        max_tokens: int = 4_096,
    ) -> None:
        self._llm = ChatGroq(
            api_key=api_key or os.getenv("GROQ_API_KEY", ""),
            model="openai/gpt-oss-120b",
            temperature=temperature,
            max_tokens=max_tokens,
        )
        self._parser = StrOutputParser()
        logger.info("CitationAgent initialised.")

    def extract_citations(self, context: str, style: str = "APA") -> str:
        """
        Extract all citations from context and reformat to *style*.

        Args:
            context: Document text containing references.
            style:   Target citation style ("APA", "MLA", or "Chicago").

        Returns:
            Markdown-formatted reference list.
        """
        if not context.strip():
            return "⚠️ No document context provided. Upload PDFs first."

        style = style.upper()
        if style not in {"APA", "MLA", "CHICAGO"}:
            style = "APA"

        user_content = (
            f"Extract and reformat ALL citations and references to **{style}** style.\n\n"
            f"## Document Content\n{context}"
        )

        try:
            messages = [
                SystemMessage(content=_SYSTEM_PROMPT),
                HumanMessage(content=user_content),
            ]
            chain = self._llm | self._parser
            result = chain.invoke(messages)
            logger.info("CitationAgent extracted citations (style=%s).", style)
            return result
        except Exception as exc:
            logger.error("CitationAgent.extract_citations failed: %s", exc)
            raise RuntimeError(f"Citation extraction failed: {exc}") from exc

    def generate_bibliography(
        self, chunks: list[LCDocument], style: str = "APA"
    ) -> str:
        """
        Generate a bibliography from document metadata and content.

        Args:
            chunks: RAG document chunks with source metadata.
            style:  Citation style ("APA", "MLA", or "Chicago").

        Returns:
            Formatted bibliography as Markdown.
        """
        if not chunks:
            return "No documents available to generate bibliography."

        # Build a source map: filename → pages seen
        source_map: dict[str, set] = {}
        for chunk in chunks:
            src = chunk.metadata.get("filename", chunk.metadata.get("source", "Unknown"))
            page = chunk.metadata.get("page", "?")
            source_map.setdefault(src, set()).add(page)

        source_lines = []
        for filename, pages in source_map.items():
            sorted_pages = sorted(p for p in pages if isinstance(p, int))
            page_range = (
                f"pp. {sorted_pages[0]}–{sorted_pages[-1]}"
                if len(sorted_pages) > 1
                else (f"p. {sorted_pages[0]}" if sorted_pages else "")
            )
            source_lines.append(f"- **{filename}** ({page_range})")

        sources_text = "\n".join(source_lines)
        user_content = (
            f"Generate a properly formatted **{style}** bibliography for the "
            f"following uploaded documents:\n\n{sources_text}\n\n"
            "For each document, create a complete citation entry. "
            "Since full metadata (publisher, year, etc.) may not be available, "
            "use the filename as the title and note '[Details unavailable]' where needed."
        )

        try:
            messages = [
                SystemMessage(content=_SYSTEM_PROMPT),
                HumanMessage(content=user_content),
            ]
            chain = self._llm | self._parser
            result = chain.invoke(messages)
            logger.info("CitationAgent generated bibliography (%d sources).", len(source_map))
            return result
        except Exception as exc:
            logger.error("CitationAgent.generate_bibliography failed: %s", exc)
            raise RuntimeError(f"Bibliography generation failed: {exc}") from exc

    def run(self, query: str, context: str) -> str:
        """
        General-purpose citation task handler.

        Args:
            query:   Specific citation-related instruction.
            context: Document text to process.

        Returns:
            LLM response as Markdown string.
        """
        if not context.strip():
            return "⚠️ No context available. Please upload documents first."
        try:
            messages = [
                SystemMessage(content=_SYSTEM_PROMPT),
                HumanMessage(content=f"{query}\n\n## Document Content\n{context}"),
            ]
            chain = self._llm | self._parser
            return chain.invoke(messages)
        except Exception as exc:
            logger.error("CitationAgent.run failed: %s", exc)
            raise RuntimeError(f"Citation task failed: {exc}") from exc
