"""
Agentic AI Workflow – Agent State Definition
Author: Phaneendra Katta
Defines the typed state shared across all LangGraph nodes.
"""

from typing import Annotated, TypedDict
from langgraph.graph.message import add_messages


class AgentState(TypedDict):
    """
    Shared state object that flows through the LangGraph state machine.
    Each node reads from and writes to this state.
    """
    # Conversation messages (append-only via add_messages reducer)
    messages: Annotated[list, add_messages]

    # Current task classification (set by router node)
    task_type: str          # "research" | "calculate" | "lookup" | "respond"

    # Tools invoked in this turn
    tools_used: list[str]

    # Intermediate reasoning steps (for explainability)
    reasoning_steps: list[str]

    # Final structured answer
    final_answer: str

    # Conversation turn counter (for context window management)
    turn_count: int

    # Whether the agent should continue or terminate
    should_continue: bool
