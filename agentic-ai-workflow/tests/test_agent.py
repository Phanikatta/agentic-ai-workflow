"""
Agentic AI – Tool Tests
Author: Phaneendra Katta
"""

import pytest
from agent.tools.calculator_tool import calculator_tool
from agent.tools.search_tool     import search_tool
from agent.tools.lookup_tool     import lookup_tool
from agent.memory.manager        import MemoryManager
from langchain_core.messages     import HumanMessage, AIMessage


def test_calculator_average():
    result = calculator_tool("average", [80, 90, 70, 85])
    assert result["result"] == 81.25


def test_calculator_sum():
    result = calculator_tool("sum", [10, 20, 30])
    assert result["result"] == 60


def test_calculator_empty():
    result = calculator_tool("average", [])
    assert "error" in result


def test_search_tool_returns_results():
    result = search_tool("Python")
    assert result["count"] > 0
    assert all("Python" in r["skill"] or "Python" in r["name"] for r in result["results"])


def test_search_tool_department_filter():
    result = search_tool("engineer", department="Engineering")
    assert all(r["dept"] == "Engineering" for r in result["results"])


def test_lookup_department_summary():
    result = lookup_tool("department_summary")
    assert "departments" in result
    assert len(result["departments"]) > 0


def test_lookup_top_performers():
    result = lookup_tool("top_performers", top_n=3)
    assert len(result["top_performers"]) == 3
    scores = [r["score"] for r in result["top_performers"]]
    assert scores == sorted(scores, reverse=True)


def test_memory_manager_returns_recent():
    manager  = MemoryManager(max_tokens=100, keep_last_n=2)
    messages = [HumanMessage(content=f"Message {i}") for i in range(10)]
    managed  = manager.get_managed_messages(messages)
    # Should return at most keep_last_n + summary
    assert len(managed) <= 3   # summary + 2 recent


def test_memory_manager_empty():
    manager = MemoryManager()
    assert manager.get_managed_messages([]) == []
