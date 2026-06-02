"""
Agentic AI Workflow – LangGraph State Machine Builder
Author: Phaneendra Katta
Builds the multi-step agentic workflow graph with:
  - Router node    → classifies task and decides next node
  - Research node  → retrieves data via tool calls
  - Calculator node → performs numeric reasoning
  - Responder node → generates final grounded answer
  - Memory node    → manages context window
"""

import json
import logging
from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage, ToolMessage
from langgraph.graph import StateGraph, END

from agent.graph.state import AgentState
from agent.tools.search_tool     import search_tool, SEARCH_TOOL_SCHEMA
from agent.tools.calculator_tool import calculator_tool, CALCULATOR_TOOL_SCHEMA
from agent.tools.lookup_tool     import lookup_tool, LOOKUP_TOOL_SCHEMA
from agent.memory.manager        import MemoryManager
from api.config import settings

logger = logging.getLogger(__name__)

# ── LLM ──────────────────────────────────────────────────────
llm = ChatOpenAI(
    model=settings.OPENAI_MODEL,
    openai_api_key=settings.OPENAI_API_KEY,
    temperature=0.1,
)

llm_with_tools = llm.bind_tools([
    SEARCH_TOOL_SCHEMA,
    CALCULATOR_TOOL_SCHEMA,
    LOOKUP_TOOL_SCHEMA,
])

memory_manager = MemoryManager(max_tokens=3000)

# ── Tool dispatcher ───────────────────────────────────────────
TOOL_MAP = {
    "search_data":  search_tool,
    "calculate":    calculator_tool,
    "lookup_data":  lookup_tool,
}


# ── Node: Router ─────────────────────────────────────────────
def router_node(state: AgentState) -> AgentState:
    """Classifies the user's intent and routes to the appropriate node."""
    logger.info("Router node: classifying task...")

    last_msg = state["messages"][-1].content.lower()

    if any(kw in last_msg for kw in ["calculate", "average", "sum", "compare", "percentage", "how many"]):
        task_type = "calculate"
    elif any(kw in last_msg for kw in ["find", "search", "look up", "what is", "who is", "retrieve"]):
        task_type = "research"
    elif any(kw in last_msg for kw in ["list", "show", "give me", "all employees", "department"]):
        task_type = "lookup"
    else:
        task_type = "respond"

    logger.info(f"Routed to: {task_type}")
    state["task_type"] = task_type
    state["reasoning_steps"].append(f"Router: classified task as '{task_type}'")
    return state


# ── Node: Research ────────────────────────────────────────────
def research_node(state: AgentState) -> AgentState:
    """Retrieves relevant data using OpenAI function calling."""
    logger.info("Research node: invoking tools...")

    managed_messages = memory_manager.get_managed_messages(state["messages"])

    system = SystemMessage(content=(
        "You are a data research agent. Use the available tools to retrieve "
        "relevant information needed to answer the user's question. "
        "Always call a tool before responding."
    ))

    response = llm_with_tools.invoke([system] + managed_messages)

    if response.tool_calls:
        for tool_call in response.tool_calls:
            tool_name = tool_call["name"]
            tool_args = tool_call["args"]
            logger.info(f"Calling tool: {tool_name}({tool_args})")

            tool_fn = TOOL_MAP.get(tool_name)
            if tool_fn:
                result = tool_fn(**tool_args)
                state["tools_used"].append(tool_name)
                state["messages"].append(
                    ToolMessage(content=json.dumps(result), tool_call_id=tool_call["id"])
                )
                state["reasoning_steps"].append(f"Research: called {tool_name}, got {len(str(result))} chars")

    state["messages"].append(response)
    return state


# ── Node: Calculator ──────────────────────────────────────────
def calculator_node(state: AgentState) -> AgentState:
    """Performs numeric reasoning and computation using function calling."""
    logger.info("Calculator node: performing computation...")

    system = SystemMessage(content=(
        "You are a precise data analyst. Use the calculator tool to perform "
        "exact computations. Show your working step by step."
    ))

    managed_messages = memory_manager.get_managed_messages(state["messages"])
    response = llm_with_tools.invoke([system] + managed_messages)

    if response.tool_calls:
        for tool_call in response.tool_calls:
            if tool_call["name"] == "calculate":
                result = calculator_tool(**tool_call["args"])
                state["tools_used"].append("calculator")
                state["messages"].append(
                    ToolMessage(content=json.dumps(result), tool_call_id=tool_call["id"])
                )
                state["reasoning_steps"].append(f"Calculator: computed result = {result}")

    state["messages"].append(response)
    return state


# ── Node: Responder ───────────────────────────────────────────
def responder_node(state: AgentState) -> AgentState:
    """Generates the final structured, grounded answer."""
    logger.info("Responder node: generating final answer...")

    system = SystemMessage(content=(
        "You are a precise AI assistant. Based on the retrieved data and computations "
        "in this conversation, provide a clear, concise, and accurate final answer. "
        "Be specific with numbers. Do not hallucinate beyond the data provided."
    ))

    managed_messages = memory_manager.get_managed_messages(state["messages"])
    response = llm.invoke([system] + managed_messages)

    state["final_answer"] = response.content
    state["messages"].append(response)
    state["turn_count"]    = state.get("turn_count", 0) + 1
    state["should_continue"] = False
    state["reasoning_steps"].append("Responder: final answer generated")

    return state


# ── Conditional edge: decide next node after router ───────────
def route_after_router(state: AgentState) -> str:
    task = state.get("task_type", "respond")
    return {
        "research":  "research",
        "calculate": "calculator",
        "lookup":    "research",     # lookup uses research node with lookup tool
        "respond":   "responder",
    }.get(task, "responder")


# ── Graph builder ─────────────────────────────────────────────
def build_agent_graph() -> StateGraph:
    graph = StateGraph(AgentState)

    graph.add_node("router",     router_node)
    graph.add_node("research",   research_node)
    graph.add_node("calculator", calculator_node)
    graph.add_node("responder",  responder_node)

    graph.set_entry_point("router")

    graph.add_conditional_edges("router", route_after_router, {
        "research":   "research",
        "calculator": "calculator",
        "responder":  "responder",
    })

    # After research/calculator → always go to responder for final answer
    graph.add_edge("research",   "responder")
    graph.add_edge("calculator", "responder")
    graph.add_edge("responder",  END)

    return graph.compile()


# Compiled agent (singleton)
agent_graph = build_agent_graph()
