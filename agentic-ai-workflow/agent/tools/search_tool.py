"""
Agentic AI – Search Tool
Author: Phaneendra Katta
"""

SEARCH_TOOL_SCHEMA = {
    "type": "function",
    "function": {
        "name": "search_data",
        "description": "Search for information about employees, skills, or company data.",
        "parameters": {
            "type": "object",
            "properties": {
                "query":      {"type": "string", "description": "Search query"},
                "department": {"type": "string", "description": "Filter by department (optional)"},
            },
            "required": ["query"],
        },
    },
}

# Demo data store (replace with real DB connection)
DEMO_DATA = [
    {"name": "Alice Johnson",  "dept": "Engineering", "skill": "Python",     "score": 88},
    {"name": "Bob Kumar",      "dept": "Engineering", "skill": "SQL",        "score": 80},
    {"name": "Chitra Reddy",   "dept": "Product",     "skill": "Leadership", "score": 85},
    {"name": "David Naik",     "dept": "Engineering", "skill": "FastAPI",    "score": 82},
    {"name": "Eva Singh",      "dept": "Design",      "skill": "Figma",      "score": 90},
    {"name": "Farhan Ali",     "dept": "Engineering", "skill": "Docker",     "score": 88},
    {"name": "Geeta Sharma",   "dept": "HR",          "skill": "Leadership", "score": 92},
    {"name": "Harish Patel",   "dept": "Product",     "skill": "Excel",      "score": 88},
    {"name": "Ishita Verma",   "dept": "Engineering", "skill": "TypeScript", "score": 78},
    {"name": "Jai Mehta",      "dept": "Engineering", "skill": "Python",     "score": 90},
]


def search_tool(query: str, department: str = None) -> dict:
    results = DEMO_DATA
    if department:
        results = [r for r in results if r["dept"].lower() == department.lower()]
    q = query.lower()
    filtered = [r for r in results if q in r["name"].lower() or q in r["skill"].lower() or q in r["dept"].lower()]
    return {
        "query":   query,
        "results": filtered or results,
        "count":   len(filtered or results),
    }
