# Agentic AI Workflow Prototype

> Multi-step agentic AI system using LangGraph for stateful graph-based orchestration, OpenAI function calling for autonomous tool use, and context window management for coherent multi-turn reasoning.

[![Python](https://img.shields.io/badge/Python-3.10+-blue)](https://python.org)
[![LangGraph](https://img.shields.io/badge/LangGraph-0.1-purple)](https://langchain-ai.github.io/langgraph/)
[![LangChain](https://img.shields.io/badge/LangChain-0.2-orange)](https://langchain.com)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.111-green)](https://fastapi.tiangolo.com)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow)](LICENSE)

---

## What It Does

A production-quality prototype of an agentic AI system that can:

- **Autonomously reason** across multiple steps to answer complex questions
- **Use tools** (web search, calculator, data lookup) via OpenAI function calling
- **Maintain state** across conversation turns using LangGraph's graph-based memory
- **Manage context windows** to stay within token limits across long conversations
- **Route intelligently** between agent nodes based on task type

---

## Architecture

```
User Input
    │
    ▼
FastAPI Endpoint
    │
    ▼
LangGraph State Machine
    │
    ├─► [Router Node]  → decides which agent node to invoke
    │        │
    │        ├─► [Research Node]  → web/data search via function calling
    │        ├─► [Calculator Node] → mathematical reasoning
    │        ├─► [Responder Node] → final answer generation
    │        └─► [Memory Node]    → conversation history management
    │
    ▼
Structured JSON Response
```

---

## Tech Stack

| Component | Technology |
|---|---|
| Agent Orchestration | LangGraph (stateful graph) |
| LLM | OpenAI GPT-4 (function calling) |
| Chains & Prompts | LangChain |
| API | FastAPI |
| Memory | LangGraph state + conversation buffer |
| Tools | Custom Python tools (search, calculator, lookup) |

---

## Project Structure

```
agentic-ai-workflow/
├── agent/
│   ├── graph/
│   │   ├── builder.py        # LangGraph state machine definition
│   │   └── state.py          # AgentState TypedDict
│   ├── tools/
│   │   ├── search_tool.py    # Web/data search tool
│   │   ├── calculator_tool.py # Math reasoning tool
│   │   └── lookup_tool.py    # Structured data lookup tool
│   └── memory/
│       └── manager.py        # Context window & conversation memory
├── api/
│   └── main.py               # FastAPI entry point
├── tests/
│   └── test_agent.py
├── requirements.txt
├── .env.example
├── .gitignore
└── README.md
```

---

## Setup & Run

```bash
git clone https://github.com/Phanikatta/agentic-ai-workflow.git
cd agentic-ai-workflow
pip install -r requirements.txt
cp .env.example .env  # Add OPENAI_API_KEY
uvicorn api.main:app --reload --port 8001
```

Visit `http://localhost:8001/docs` for the interactive API.

---

## Example Interaction

**Input:** "What is the average skill score of the Engineering team and how does it compare to the company average?"

**Agent flow:**
1. Router → Research Node (lookup Engineering data)
2. Research Node → Calculator Node (compute averages)
3. Calculator Node → Responder Node (format final answer)

**Output:**
```json
{
  "answer": "The Engineering team has an average skill score of 81.2, which is 7.4 points above the company average of 73.8.",
  "steps_taken": 3,
  "tools_used": ["data_lookup", "calculator"],
  "conversation_turn": 1
}
```

---

## Key Features

- **Stateful multi-turn** conversations using LangGraph's graph state
- **OpenAI function calling** for structured, reliable tool invocation
- **Context window management** — automatic summarisation when nearing token limits
- **Modular tool architecture** — easily add new tools as Python functions

---

## Author

**Phaneendra Katta** | [LinkedIn](https://linkedin.com/in/phaneendra-katta-258453316) | [Portfolio](https://portfolio-lfbj.vercel.app)
