"""
QAAgent — precise question-answering grounded in retrieved document context.

Always cites the source document and page number for every factual claim,
and explicitly flags when a question cannot be answered from the context.
"""

from __future__ import annotations

import os
from typing import Optional

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_groq import ChatGroq

from utils.logger import setup_logger

logger = setup_logger()

_SYSTEM_PROMPT = """You are a precise and trustworthy Document QA Expert. \
Your answers are always:

1. **Grounded** — every factual claim must come from the provided context.
2. **Cited** — include the source filename and page number using the format
   *(Source: filename.pdf, Page X)* after each claim.
3. **Honest** — if the answer is not in the context, say exactly:
   "I cannot find the answer to this question in the provided documents."
   Never speculate or use external knowledge.
4. **Structured** — use Markdown for readability: headers, bullets, bold for
   key terms, code blocks for technical snippets.
5. **Concise** — answer the question directly; avoid padding.

If multiple sources support the same point, cite all of them."""


class QAAgent:
    """
    QA agent that grounds all answers in retrieved document excerpts.

    Args:
        api_key:     Groq API key (defaults to GROQ_API_KEY env var).
        temperature: Low temperature for factual accuracy (default 0.05).
    """

    def __init__(
        self,
        api_key: str | None = None,
        temperature: float = 0.05,
        max_tokens: int = 4_096,
    ) -> None:
        self._llm = ChatGroq(
            api_key=api_key or os.getenv("GROQ_API_KEY", ""),
            model="openai/gpt-oss-120b",
            temperature=temperature,
            max_tokens=max_tokens,
        )
        self._parser = StrOutputParser()
        logger.info("QAAgent initialised.")

    def run(
        self,
        question: str,
        context: str,
        chat_history: Optional[list[dict[str, str]]] = None,
    ) -> str:
        """
        Answer a question using the provided document context.

        Args:
            question:     User's natural-language question.
            context:      Relevant document excerpts (RAG output).
            chat_history: Optional list of prior turns for multi-turn QA.
                          Each element: {"role": "user"|"assistant", "content": "..."}.

        Returns:
            Cited, Markdown-formatted answer string.
        """
        if not context.strip():
            return (
                "⚠️ **No document context available.**\n\n"
                "Please upload PDF documents and ask a question related to them."
            )

        # Build history prefix
        history_block = ""
        if chat_history:
            turns = []
            for turn in chat_history[-6:]:   # last 3 exchanges
                role = turn.get("role", "")
                content = turn.get("content", "")
                turns.append(f"**{role.capitalize()}:** {content}")
            history_block = "## Previous Conversation\n" + "\n\n".join(turns) + "\n\n"

        user_content = (
            f"{history_block}"
            f"## Question\n{question}\n\n"
            f"## Document Context\n{context}"
        )

        try:
            messages = [
                SystemMessage(content=_SYSTEM_PROMPT),
                HumanMessage(content=user_content),
            ]
            chain = self._llm | self._parser
            result = chain.invoke(messages)
            logger.info("QAAgent answered: %.80s …", question)
            return result
        except Exception as exc:
            logger.error("QAAgent.run failed: %s", exc)
            raise RuntimeError(f"QA failed: {exc}") from exc

    def generate_faq(self, context: str, n: int = 8) -> str:
        """
        Auto-generate an FAQ from the document content.

        Args:
            context: Combined document text.
            n:       Number of FAQ pairs to generate.

        Returns:
            Q&A pairs formatted in Markdown.
        """
        user_content = (
            f"Generate {n} frequently-asked questions AND comprehensive answers "
            "based solely on the following document content. "
            "Format each as:\n**Q: <question>**\nA: <answer>\n\n"
            f"## Document Content\n{context}"
        )
        try:
            messages = [
                SystemMessage(
                    content="You are a helpful educator who creates clear, "
                    "informative FAQs from document content."
                ),
                HumanMessage(content=user_content),
            ]
            chain = self._llm | self._parser
            result = chain.invoke(messages)
            logger.info("QAAgent generated %d FAQ pairs.", n)
            return result
        except Exception as exc:
            logger.error("QAAgent.generate_faq failed: %s", exc)
            raise RuntimeError(f"FAQ generation failed: {exc}") from exc
