"""
Agentic AI Workflow – FastAPI Entry Point
Author: Phaneendra Katta
"""

import os
import logging
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from langchain_core.messages import HumanMessage

from agent.graph.builder import agent_graph

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(
    title="Agentic AI Workflow API",
    description="Multi-step agentic AI using LangGraph + OpenAI function calling",
    version="1.0.0",
)


class ChatRequest(BaseModel):
    question: str
    session_id: str = "default"


class ChatResponse(BaseModel):
    answer:          str
    steps_taken:     int
    tools_used:      list[str]
    reasoning_steps: list[str]
    turn_count:      int


# In-memory session store (replace with Redis in production)
sessions: dict[str, list] = {}


@app.post("/chat", response_model=ChatResponse, tags=["Agent"])
async def chat(request: ChatRequest):
    """
    Send a message to the agentic AI. The agent will:
    1. Route your query to the right node
    2. Use tools autonomously (search, calculator, lookup)
    3. Manage conversation memory across turns
    4. Return a grounded, structured answer
    """
    if not request.question.strip():
        raise HTTPException(status_code=400, detail="Question cannot be empty.")

    history = sessions.get(request.session_id, [])
    history.append(HumanMessage(content=request.question))

    initial_state = {
        "messages":        history,
        "task_type":       "",
        "tools_used":      [],
        "reasoning_steps": [],
        "final_answer":    "",
        "turn_count":      len(history),
        "should_continue": True,
    }

    try:
        result = await agent_graph.ainvoke(initial_state)
    except Exception as e:
        logger.error(f"Agent error: {e}")
        raise HTTPException(status_code=500, detail=f"Agent error: {str(e)}")

    # Persist updated history
    sessions[request.session_id] = result["messages"]

    return ChatResponse(
        answer=result.get("final_answer", "No answer generated."),
        steps_taken=len(result.get("reasoning_steps", [])),
        tools_used=result.get("tools_used", []),
        reasoning_steps=result.get("reasoning_steps", []),
        turn_count=result.get("turn_count", 1),
    )


@app.delete("/session/{session_id}", tags=["Session"])
async def clear_session(session_id: str):
    sessions.pop(session_id, None)
    return {"message": f"Session '{session_id}' cleared."}


@app.get("/health", tags=["Health"])
async def health():
    return {"status": "healthy", "version": "1.0.0"}
