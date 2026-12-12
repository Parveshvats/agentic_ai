from datetime import datetime

from langchain_core.tools import tool
import numexpr


@tool(parse_docstring=True)
def calculator(expression: str) -> str:
    """Evaluate a mathematical expression with supported math functions.

    Args:
        expression: A numeric expression using operators such as +, -, *, /,
            **, and functions such as sqrt(). Example: '(348 * 19) + 42'.
    """
    print("**********************Calculator tool called.**************************")
    result = numexpr.evaluate(expression.strip()).item()
    return str(result)


@tool
def get_time() -> str:
    """Return the current local time with its UTC offset."""
    print("*********************Time tool called.***************************")
    return datetime.now().astimezone().isoformat(timespec="seconds")


TOOLS = [calculator, get_time]
