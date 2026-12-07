
import os
from typing import TypedDict
from dotenv import load_dotenv

from langchain_groq import ChatGroq
from langchain_core.messages import SystemMessage, HumanMessage

from langgraph.graph import StateGraph, START, END

load_dotenv()

GROQ_API_KEY = os.getenv("GROQ_API_KEY")
MODEL_NAME = os.getenv("GROQ_MODEL_NAME")

if not GROQ_API_KEY:
    raise ValueError("GROQ_API_KEY is missing")

if not MODEL_NAME:
    raise ValueError("GROQ_MODEL_NAME is missing")

llm = ChatGroq(
    model=MODEL_NAME,
    groq_api_key=GROQ_API_KEY,
    temperature=0,
    max_tokens=150
)

class GraphState(TypedDict):
    question: str
    category: str
    answer: str

# router node
def router(state: GraphState):

    system_prompt = """
    You are an expert question classifier.

    Classify the question into exactly one category:

    - math: Mathematics, calculations, algebra,
      geometry and statistics.
    - IT: Programming, Python, databases,
      networking, AI and technology.
    - general: Everything else.

    Return ONLY one category:
    math, IT, or general.

    Do not provide explanations.
    """

    user_prompt = f"""
    Classify this question:

    {state['question']}
    """

    response = llm.invoke([
        SystemMessage(content=system_prompt),
        HumanMessage(content=user_prompt)
    ])

    category = response.content.strip().lower()

    if category not in ["math", "it", "general"]:
        category = "general"

    print("\n--- ROUTER NODE ---")
    print("Category:", category)

    return {
        "category": category
    }

# math node
def math_node(state: GraphState):

    response = llm.invoke([
        SystemMessage(
            content="You are a Mathematics expert. Solve problems step by step."
        ),
        HumanMessage(
            content=state["question"]
        )
    ])

    print("\n--- MATH NODE ---")

    return {
        "answer": response.content
    }

# IT node
def it_node(state: GraphState):

    response = llm.invoke([
        SystemMessage(
            content="You are an IT and programming expert. Explain clearly with examples."
        ),
        HumanMessage(
            content=state["question"]
        )
    ])

    print("\n--- IT NODE ---")

    return {
        "answer": response.content
    }

# General Node
def general_node(state: GraphState):

    response = llm.invoke([
        SystemMessage(
            content="You are a helpful general-purpose AI assistant."
        ),
        HumanMessage(
            content=state["question"]
        )
    ])

    print("\n--- GENERAL NODE ---")

    return {
        "answer": response.content
    }


def route_decision(state: GraphState):

    category = state["category"]

    if category == "math":
        return "math"

    elif category == "it":
        return "it"

    else:
        return "general"


builder = StateGraph(GraphState)

builder.add_node("router", router)
builder.add_node("math", math_node)
builder.add_node("it", it_node)
builder.add_node("general", general_node)

builder.add_edge(START, "router")

builder.add_conditional_edges(
    "router",
    route_decision,
    {
        "math": "math",
        "it": "it",
        "general": "general"
    }
)

builder.add_edge("math", END)
builder.add_edge("it", END)
builder.add_edge("general", END)

graph = builder.compile()

png_bytes = graph.get_graph().draw_mermaid_png(
    output_file_path="router_graph.png"
)

print("Graph saved successfully!")

if __name__ == "__main__":

    print("\n===== AI ROUTER ASSISTANT =====")

    question = input("\nAsk me anything: ")

    result = graph.invoke({
        "question": question
    })

    print("\nCategory:", result["category"])

    print("\nAnswer:")
    print(result["answer"])
