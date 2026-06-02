"""
Agentic AI – Lookup Tool
Author: Phaneendra Katta
"""
from agent.tools.search_tool import DEMO_DATA

LOOKUP_TOOL_SCHEMA = {
    "type": "function",
    "function": {
        "name": "lookup_data",
        "description": "Look up structured employee or department data.",
        "parameters": {
            "type": "object",
            "properties": {
                "lookup_type": {
                    "type": "string",
                    "enum": ["all_employees", "department_summary", "top_performers"],
                },
                "department": {"type": "string", "description": "Optional department filter"},
                "top_n":      {"type": "integer", "description": "Number of top results (default 5)"},
            },
            "required": ["lookup_type"],
        },
    },
}


def lookup_tool(lookup_type: str, department: str = None, top_n: int = 5) -> dict:
    data = DEMO_DATA
    if department:
        data = [d for d in data if d["dept"].lower() == department.lower()]

    if lookup_type == "all_employees":
        return {"employees": data, "count": len(data)}

    if lookup_type == "department_summary":
        depts = {}
        for d in DEMO_DATA:
            depts.setdefault(d["dept"], []).append(d["score"])
        return {
            "departments": [
                {"dept": k, "avg_score": round(sum(v)/len(v), 2), "count": len(v)}
                for k, v in depts.items()
            ]
        }

    if lookup_type == "top_performers":
        sorted_data = sorted(data, key=lambda x: x["score"], reverse=True)
        return {"top_performers": sorted_data[:top_n]}

    return {"error": f"Unknown lookup_type: {lookup_type}"}
