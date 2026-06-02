"""
Agentic AI Workflow – Memory Manager
Author: Phaneendra Katta
Manages context window to maintain coherent multi-turn conversations
within GPT-4 token limits. Auto-summarises when limit is approached.
"""

import logging
from langchain_core.messages import BaseMessage, SystemMessage, HumanMessage, AIMessage

logger = logging.getLogger(__name__)

APPROX_CHARS_PER_TOKEN = 4  # rough estimate


class MemoryManager:
    """
    Manages conversation history within token budget.
    Strategy:
      1. Always keep the last N messages in full
      2. If total token estimate exceeds budget, summarise older messages
    """

    def __init__(self, max_tokens: int = 3000, keep_last_n: int = 6):
        self.max_tokens  = max_tokens
        self.keep_last_n = keep_last_n

    def _estimate_tokens(self, messages: list[BaseMessage]) -> int:
        total_chars = sum(len(str(m.content)) for m in messages)
        return total_chars // APPROX_CHARS_PER_TOKEN

    def _summarise_older_messages(self, messages: list[BaseMessage]) -> str:
        """Create a brief summary of older messages to save context space."""
        lines = []
        for msg in messages:
            role    = type(msg).__name__.replace("Message", "")
            content = str(msg.content)[:200]  # truncate long messages
            lines.append(f"{role}: {content}")
        return "Earlier conversation summary:\n" + "\n".join(lines)

    def get_managed_messages(self, messages: list[BaseMessage]) -> list[BaseMessage]:
        """
        Return a token-budget-aware slice of the conversation history.
        Older messages are summarised when the window is exceeded.
        """
        if not messages:
            return []

        # Always keep recent messages in full
        recent   = messages[-self.keep_last_n:]
        older    = messages[:-self.keep_last_n]

        if not older:
            return recent

        estimated = self._estimate_tokens(recent)

        if estimated > self.max_tokens:
            # Even recent messages are too long — truncate aggressively
            logger.warning("Context window tight — keeping only last 2 messages.")
            return messages[-2:]

        if self._estimate_tokens(older) + estimated > self.max_tokens:
            # Summarise older messages into a single system message
            summary = self._summarise_older_messages(older)
            logger.info("Summarising older messages to fit context window.")
            return [SystemMessage(content=summary)] + recent

        return messages
