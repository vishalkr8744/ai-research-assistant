"""
SummarizationAgent — produces structured, multi-level document summaries.

Generates executive summaries, section-by-section breakdowns,
and abstracts suitable for non-technical stakeholders.
"""

from __future__ import annotations

import os

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_groq import ChatGroq

from utils.logger import setup_logger

logger = setup_logger()

_SYSTEM_PROMPT = """You are an expert Technical Writer and Knowledge Distiller. \
Your speciality is turning dense, complex documents into clear, structured summaries \
that preserve all critical information while eliminating redundancy.

Your summaries always follow this structure:
1. **Executive Summary** (2–3 sentences; suitable for a busy executive)
2. **Key Findings** (bullet points; maximum 7 items)
3. **Detailed Summary** (structured paragraphs with subheadings)
4. **Conclusions** (what the document ultimately argues or concludes)
5. **Limitations & Caveats** (if applicable)

Rules:
- Never invent facts not present in the context.
- Use plain, professional language — avoid jargon unless the source uses it.
- Preserve important figures, statistics, and named entities exactly.
- Mark any uncertainty with "(approximate)" or "(implied)"."""


class SummarizationAgent:
    """
    Summarisation agent backed by Groq's openai/gpt-oss-120b.

    Args:
        api_key:     Groq API key (defaults to GROQ_API_KEY env var).
        temperature: Lower = more deterministic (default 0.1 for summaries).
    """

    def __init__(
        self,
        api_key: str | None = None,
        temperature: float = 0.1,
        max_tokens: int = 4_096,
    ) -> None:
        self._llm = ChatGroq(
            api_key=api_key or os.getenv("GROQ_API_KEY", ""),
            model="openai/gpt-oss-120b",
            temperature=temperature,
            max_tokens=max_tokens,
        )
        self._parser = StrOutputParser()
        logger.info("SummarizationAgent initialised.")

    def run(self, context: str, focus: str = "") -> str:
        """
        Generate a structured summary of the provided document context.

        Args:
            context: Concatenated document chunks.
            focus:   Optional focal area to guide the summary.

        Returns:
            Markdown-formatted structured summary.
        """
        if not context.strip():
            return (
                "⚠️ **No document context available.**\n\n"
                "Please upload PDF documents before generating a summary."
            )

        focus_line = f"\n\nSpecial focus: {focus}" if focus else ""
        user_content = (
            f"Please summarise the following document content.{focus_line}\n\n"
            f"## Document Content\n{context}"
        )

        try:
            messages = [
                SystemMessage(content=_SYSTEM_PROMPT),
                HumanMessage(content=user_content),
            ]
            chain = self._llm | self._parser
            result = chain.invoke(messages)
            logger.info("SummarizationAgent produced summary (focus=%r).", focus)
            return result
        except Exception as exc:
            logger.error("SummarizationAgent.run failed: %s", exc)
            raise RuntimeError(f"Summarisation failed: {exc}") from exc

    def generate_abstract(self, context: str) -> str:
        """
        Generate a concise academic-style abstract (~250 words).

        Args:
            context: Combined document text.

        Returns:
            Abstract as a plain-text string.
        """
        user_content = (
            "Write a concise academic-style abstract (approximately 250 words) "
            "for the following document. The abstract should cover: background, "
            "objectives, methods (if any), key results, and conclusions.\n\n"
            f"## Document Content\n{context}"
        )
        try:
            messages = [
                SystemMessage(content=_SYSTEM_PROMPT),
                HumanMessage(content=user_content),
            ]
            chain = self._llm | self._parser
            return chain.invoke(messages)
        except Exception as exc:
            logger.error("SummarizationAgent.generate_abstract failed: %s", exc)
            raise RuntimeError(f"Abstract generation failed: {exc}") from exc

    def generate_bullet_summary(self, context: str, n: int = 10) -> str:
        """
        Generate a quick bullet-point summary of up to *n* points.

        Args:
            context: Combined document text.
            n:       Maximum number of bullet points.

        Returns:
            Bullet-point list as Markdown.
        """
        user_content = (
            f"Summarise the following document in exactly {n} clear, informative "
            f"bullet points. Each bullet must be a complete, standalone sentence.\n\n"
            f"## Document Content\n{context}"
        )
        try:
            messages = [
                SystemMessage(content="You are a concise technical summariser. "
                              "Respond only with the requested bullet points."),
                HumanMessage(content=user_content),
            ]
            chain = self._llm | self._parser
            return chain.invoke(messages)
        except Exception as exc:
            logger.error("SummarizationAgent.generate_bullet_summary failed: %s", exc)
            raise RuntimeError(f"Bullet summary failed: {exc}") from exc
