
import re
from typing import TypedDict

from config.llm_config import get_llm
# from IPython.display import Image, display

from langgraph.graph import StateGraph, START, END

llm = get_llm(temperature=0.2, max_tokens=150)

class LLMState(TypedDict):
    question: str
    cleaned_question: str
    answer: str

def clean_question(state: LLMState):

    question = state["question"]
    cleaned = re.sub(r"\s+", " ", question).strip()

    print("\n--- Node 1: Clean Question ---")
    print("Original:", question)
    print("Cleaned:", cleaned)

    return {
        "cleaned_question": cleaned
    }

def ask_llm(state: LLMState):
    question = state["cleaned_question"]

    print("\n--- Node 2: Ask LLM ---")
    print("Sending question to the configured LLM...")

    response = llm.invoke(question)

    return {
        "answer": response.content
    }

#build graph
graph_builder = StateGraph(LLMState)

graph_builder.add_node("clean_question", clean_question)
graph_builder.add_node("ask_llm", ask_llm)

graph_builder.add_edge(START, "clean_question")
graph_builder.add_edge("clean_question", "ask_llm")
graph_builder.add_edge("ask_llm", END)

graph = graph_builder.compile()

def save_graph():

    # display(Image(graph.get_graph().draw_mermaid_png()))
    png_bytes = graph.get_graph().draw_mermaid_png(
        output_file_path="first_graph.png"
    )
    print("Graph image generated successfully!")


if __name__ == "__main__":

    save_graph()

    user_input = input(
        "\nHey! I am your AI Assistant. "
        "How can I help you?\n"
    )

    result = graph.invoke({
        "question": user_input
    })

    print("\n===== LLM Response =====")
    print(result["answer"])
