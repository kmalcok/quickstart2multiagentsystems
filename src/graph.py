"""
graph.py
========
Projenin kalbi. Burada şunlar tanımlanır:
  1) Ortak durum (state) yapısı,
  2) Uzman ajanlar (researcher, math),
  3) Yönetici (supervisor) ajan,
  4) Bunları birbirine bağlayan LangGraph graph'ı.

Mimari: "Supervisor (Yönetici)" deseni. Kullanıcı soru sorar -> supervisor
hangi uzmanın çalışacağına karar verir -> uzman çalışır -> sonuç supervisor'a
döner -> supervisor iş bittiyse "FINISH" der, bitmediyse başka uzmana yönlendirir.

        START
          |
          v
     +------------+   "researcher"
     | SUPERVISOR | ----------------> [ RESEARCHER ] --+
     |            | ----------------> [   MATH     ] --+
     +------------+   "math"                           |
          ^   |                                        |
          |   | "FINISH"                               |
          |   v                                        |
          |  END                                       |
          +--------------------------------------------+
            (each specialist returns to the supervisor when done)
"""

import os
from typing import Annotated, Literal, TypedDict

from dotenv import load_dotenv
from langchain_core.messages import AIMessage
from langchain_openai import ChatOpenAI
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import create_react_agent

from tools import math_tools, research_tools

# Load OPENAI_API_KEY and OPENAI_MODEL from the .env file into the environment.
load_dotenv()


# ===========================================================================
# 1) MODEL (LLM)
# ===========================================================================
# All agents share the same model. temperature=0 -> more consistent, less
# "creative" answers (preferred for math and routing decisions).
MODEL_NAME = os.getenv("OPENAI_MODEL", "gpt-5.5")
llm = ChatOpenAI(model=MODEL_NAME, temperature=0)


# ===========================================================================
# 2) STATE
# ===========================================================================
class AgentState(TypedDict):
    """Tüm düğümler arasında gezen ortak hafıza (konuşma + yönlendirme kararı)."""
    # messages: conversation history. "add_messages" is a REDUCER; it APPENDS
    # new messages instead of overwriting, so the full history accumulates.
    messages: Annotated[list, add_messages]

    # next: the supervisor's decision for the next step
    # ("researcher", "math" or "FINISH").
    next: str


# ===========================================================================
# 3) SPECIALIST (WORKER) AGENTS
# ===========================================================================
# create_react_agent: LangGraph helper. Takes an LLM + tool list and returns a
# ReAct agent (the model reasons, optionally calls a tool, then answers).

# Researcher agent: uses the web_search tool.
researcher_agent = create_react_agent(
    llm,
    tools=research_tools,
    prompt=(
        "You are a researcher agent. Your job is to gather information on the "
        "given topic. Use the 'web_search' tool when you need information. "
        "Answer in Turkish, short and clear."
    ),
)

# Math agent: uses the calculate tool.
math_agent = create_react_agent(
    llm,
    tools=math_tools,
    prompt=(
        "You are a math agent. Whenever a calculation is needed, use the "
        "'calculate' tool instead of computing in your head. "
        "Answer in Turkish and state the result clearly."
    ),
)


# ===========================================================================
# 4) WORKER NODES
# ===========================================================================
# Each node is a function that takes the state and returns the part to update.

def researcher_node(state: AgentState) -> dict:
    """Researcher ajanını çalıştırıp cevabını konuşmaya ekler."""
    # Run the agent with the current conversation history.
    result = researcher_agent.invoke(state)
    # Take the agent's last message.
    last_message = result["messages"][-1].content
    # Tag the message with the "researcher" name and add it to the state.
    return {"messages": [AIMessage(content=last_message, name="researcher")]}


def math_node(state: AgentState) -> dict:
    """Math ajanını çalıştırıp cevabını konuşmaya ekler."""
    result = math_agent.invoke(state)
    last_message = result["messages"][-1].content
    return {"messages": [AIMessage(content=last_message, name="math")]}


# ===========================================================================
# 5) SUPERVISOR NODE
# ===========================================================================
# The supervisor decides which worker runs next. Instead of free text, we force
# the model to produce STRUCTURED OUTPUT so the answer is always a valid option.

# List of managed specialists:
MEMBERS = ["researcher", "math"]
# All decisions the supervisor can make (members + finish):
OPTIONS = MEMBERS + ["FINISH"]


class Router(TypedDict):
    """Supervisor çıktısı: 'next' yalnızca izin verilen değerlerden biri olabilir."""
    next: Literal["researcher", "math", "FINISH"]


# System prompt describing the supervisor's role.
SUPERVISOR_PROMPT = (
    "You are a team manager. You manage the following specialists: "
    f"{MEMBERS}.\n"
    "Look at the user's request and decide which specialist should act NEXT.\n"
    "- For information, definitions or research: 'researcher'\n"
    "- For calculations or numeric work: 'math'\n"
    "After a specialist has answered, choose 'FINISH' if the user's request is "
    "fully satisfied. If a step is still missing, pick the relevant specialist "
    "again. Do not call the same specialist again unnecessarily."
)


def supervisor_node(state: AgentState) -> dict:
    """Konuşmayı değerlendirip sıradaki düğümü seçer."""
    # Send the system prompt + the full conversation history to the model.
    messages = [{"role": "system", "content": SUPERVISOR_PROMPT}] + state["messages"]

    # with_structured_output: forces the model to answer as {"next": "..."}.
    decision = llm.with_structured_output(Router).invoke(messages)

    # Update only the "next" field; the conditional edge will read it shortly.
    return {"next": decision["next"]}


# ===========================================================================
# 6) ROUTING FUNCTION (CONDITIONAL EDGE)
# ===========================================================================
def next_step(state: AgentState) -> str:
    """state['next'] değerine göre akışı bitirir (END) ya da uzmana yönlendirir."""
    if state["next"] == "FINISH":
        return END
    return state["next"]


# ===========================================================================
# 7) BUILD THE GRAPH (WIRE NODES AND EDGES)
# ===========================================================================
def build_graph():
    """Tüm düğüm ve kenarları birleştirip çalıştırılabilir bir graph döndürür."""
    # Start an empty graph with the state schema.
    builder = StateGraph(AgentState)

    # Add nodes.
    builder.add_node("supervisor", supervisor_node)
    builder.add_node("researcher", researcher_node)
    builder.add_node("math", math_node)

    # The flow always starts with the supervisor.
    builder.add_edge(START, "supervisor")

    # Conditional edge after the supervisor: go to the node returned by
    # next_step (or END). The mapping validates and documents the targets.
    builder.add_conditional_edges(
        "supervisor",
        next_step,
        {
            "researcher": "researcher",
            "math": "math",
            END: END,
        },
    )

    # Each specialist hands the decision back to the supervisor when done.
    builder.add_edge("researcher", "supervisor")
    builder.add_edge("math", "supervisor")

    # compile(): make the graph runnable.
    return builder.compile()
