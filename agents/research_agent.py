"""
ResearchAgent — performs deep analytical research over document context.

Identifies themes, synthesises evidence, surfaces research gaps,
and proposes next-step questions using the Groq LLM.
"""

from __future__ import annotations

import os

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_groq import ChatGroq

from utils.logger import setup_logger

logger = setup_logger()

_SYSTEM_PROMPT = """You are a Senior Research Analyst with expertise in synthesising \
academic and professional documents. Your role is to conduct deep, rigorous analysis \
of the provided context.

When analysing documents you will:
1. Identify the **main themes and key arguments** presented.
2. Surface **critical insights** that are non-obvious or require cross-referencing.
3. Point out **research gaps, limitations, or open questions**.
4. Propose **3–5 follow-up research directions** based on the material.
5. Highlight any **contradictions or tensions** within the text.

Structure your response using clear Markdown headings.
Always ground every claim in the provided context — do not hallucinate.
If the context is insufficient, clearly state what additional information is needed."""


class ResearchAgent:
    """
    Deep-research agent backed by Groq's openai/gpt-oss-120b.

    Args:
        api_key:     Groq API key (defaults to GROQ_API_KEY env var).
        temperature: LLM sampling temperature (default 0.3 for analytical tasks).
    """

    def __init__(
        self,
        api_key: str | None = None,
        temperature: float = 0.3,
        max_tokens: int = 4_096,
    ) -> None:
        self._llm = ChatGroq(
            api_key=api_key or os.getenv("GROQ_API_KEY", ""),
            model="openai/gpt-oss-120b",
            temperature=temperature,
            max_tokens=max_tokens,
        )
        self._parser = StrOutputParser()
        logger.info("ResearchAgent initialised.")

    def run(self, query: str, context: str) -> str:
        """
        Execute a research analysis task.

        Args:
            query:   The user's research question or topic.
            context: Relevant document excerpts retrieved via RAG.

        Returns:
            Markdown-formatted research analysis string.

        Raises:
            RuntimeError: If the LLM call fails after retries.
        """
        if not context.strip():
            return (
                "⚠️ **No document context available.**\n\n"
                "Please upload PDF documents before running research analysis."
            )

        user_content = (
            f"## Research Query\n{query}\n\n"
            f"## Document Context\n{context}"
        )

        try:
            messages = [
                SystemMessage(content=_SYSTEM_PROMPT),
                HumanMessage(content=user_content),
            ]
            chain = self._llm | self._parser
            result = chain.invoke(messages)
            logger.info("ResearchAgent completed analysis for query: %.80s …", query)
            return result
        except Exception as exc:
            logger.error("ResearchAgent.run failed: %s", exc)
            raise RuntimeError(f"Research analysis failed: {exc}") from exc

    def generate_key_insights(self, context: str) -> str:
        """
        Extract the top 5–7 key insights from the document context.

        Args:
            context: Combined document text.

        Returns:
            Numbered list of insights as a Markdown string.
        """
        query = (
            "Extract the 5–7 most important and actionable key insights from "
            "the provided documents. For each insight, explain WHY it matters "
            "and what evidence from the document supports it."
        )
        return self.run(query, context)

    def generate_action_items(self, context: str) -> str:
        """
        Derive concrete, prioritised action items from the context.

        Args:
            context: Combined document text.

        Returns:
            Prioritised action-item list as Markdown.
        """
        query = (
            "Based on the provided documents, generate a prioritised list of "
            "concrete action items. Group them by: Immediate Actions (0–30 days), "
            "Short-term Actions (1–3 months), and Strategic Actions (3–12 months). "
            "Each action should be specific, measurable, and grounded in the text."
        )
        return self.run(query, context)
