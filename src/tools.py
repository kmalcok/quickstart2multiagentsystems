"""
tools.py
========
Ajanların kullanacağı araçları (tool) tanımlar.

Bir "tool" aslında LLM'in çağırabileceği normal bir Python fonksiyonudur.
"@tool" dekoratörü ile işaretlenince LLM fonksiyonun adını, ne işe yaradığını
(docstring) ve parametrelerini (tip ipuçları) otomatik öğrenir.
"""

from langchain_core.tools import tool


# ---------------------------------------------------------------------------
# 1) CALCULATOR TOOL (used by the math agent)
# ---------------------------------------------------------------------------
@tool
def calculate(expression: str) -> str:
    """Matematiksel bir ifadeyi hesaplar (ör. "2 + 2", "15 * 7")."""
    # SECURITY NOTE: eval() is dangerous because it can run arbitrary Python.
    # For learning purposes we add a simple guard by allowing only safe chars.
    # In real projects use a safe library like "numexpr" or a math parser.
    allowed_chars = set("0123456789+-*/(). ")
    if not set(expression).issubset(allowed_chars):
        return "Error: expression contains invalid characters. Use only numbers and +-*/()."

    try:
        # Evaluate the expression and return the result as text.
        result = eval(expression)
        return f"{expression} = {result}"
    except Exception as e:
        return f"Calculation error: {e}"


# ---------------------------------------------------------------------------
# 2) WEB SEARCH TOOL (used by the researcher agent)
# ---------------------------------------------------------------------------
# A real project would call Tavily, SerpAPI or DuckDuckGo here (those need an
# API key). For learning we use a small fake knowledge base that needs no key,
# so the system runs deterministically without internet access.
_FAKE_KNOWLEDGE_BASE = {
    "langgraph": (
        "LangGraph is a library by the LangChain team for building stateful, "
        "multi-agent applications. You model your app as a graph of nodes and edges."
    ),
    "python": (
        "Python is a highly readable, general-purpose programming language, "
        "widely used in AI and data science."
    ),
    "openai": (
        "OpenAI is an AI company that develops the GPT family of language "
        "models, such as gpt-4o and gpt-4o-mini."
    ),
}


@tool
def web_search(query: str) -> str:
    """Verilen konu hakkında arama yapıp özet bilgi döndürür."""
    # Lowercase the query and look for a keyword in the knowledge base.
    query_lower = query.lower()
    for key, info in _FAKE_KNOWLEDGE_BASE.items():
        if key in query_lower:
            return f"Search result ({key}): {info}"

    # No match: tell the agent to answer from its own knowledge.
    return (
        f"No record found for '{query}'. "
        "Answer with your best guess using your own general knowledge."
    )


# Tool sets given to each specialist agent.
math_tools = [calculate]
research_tools = [web_search]
