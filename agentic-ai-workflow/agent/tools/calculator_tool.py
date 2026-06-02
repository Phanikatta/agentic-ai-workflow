"""
Agentic AI – Calculator Tool
Author: Phaneendra Katta
"""
import statistics

CALCULATOR_TOOL_SCHEMA = {
    "type": "function",
    "function": {
        "name": "calculate",
        "description": "Perform mathematical calculations on a list of numbers.",
        "parameters": {
            "type": "object",
            "properties": {
                "operation": {
                    "type": "string",
                    "enum": ["average", "sum", "max", "min", "count", "percentage"],
                    "description": "The operation to perform",
                },
                "numbers":    {"type": "array",  "items": {"type": "number"}},
                "total":      {"type": "number", "description": "Denominator for percentage (optional)"},
            },
            "required": ["operation", "numbers"],
        },
    },
}


def calculator_tool(operation: str, numbers: list[float], total: float = None) -> dict:
    if not numbers:
        return {"error": "No numbers provided"}

    ops = {
        "average":    lambda n: round(statistics.mean(n), 2),
        "sum":        lambda n: round(sum(n), 2),
        "max":        lambda n: max(n),
        "min":        lambda n: min(n),
        "count":      lambda n: len(n),
        "percentage": lambda n: round(sum(n) / total * 100, 2) if total else {"error": "total required"},
    }

    fn = ops.get(operation)
    if not fn:
        return {"error": f"Unknown operation: {operation}"}

    result = fn(numbers)
    return {"operation": operation, "result": result, "input_count": len(numbers)}
