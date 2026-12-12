from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition

from config.llm_config import get_groq_llm
from tools import TOOLS

SYSTEM_PROMPT = (
    "You are a helpful assistant. Use calculator for arithmetic, including "
    "supported math functions such as sqrt(), and get_time when asked for the "
    "current time. Use the tools when they are relevant."
)

model_with_tools = get_groq_llm(temperature=0, max_tokens=512).bind_tools(TOOLS)


def call_model(state: MessagesState) -> dict[str, list[AIMessage]]:
    messages = [SystemMessage(content=SYSTEM_PROMPT), *state["messages"]]
    return {"messages": [model_with_tools.invoke(messages)]}


builder = StateGraph(MessagesState)
builder.add_node("assistant", call_model)
builder.add_node("tools", ToolNode(TOOLS))
builder.add_edge(START, "assistant")
builder.add_conditional_edges("assistant", tools_condition)
builder.add_edge("tools", "assistant")
agent = builder.compile()

def save_graph():

    png_bytes = agent.get_graph().draw_mermaid_png(
        output_file_path="tool_agent_manual_graph.png"
    )
    print("Graph image generated successfully!")


def run_agent(question: str) -> str:
    result = agent.invoke({"messages": [HumanMessage(content=question)]})
    messages = result["messages"]
    if not any(isinstance(message, ToolMessage) for message in messages):
        print("***************No tools called.***************")
    return str(messages[-1].content)


def main() -> None:
    save_graph()
    print("Hand-built LangGraph tool agent. Type 'exit' to quit.")
    while True:
        question = input("\nYou: ").strip()
        if question.lower() in {"exit", "quit"}:
            print("Goodbye!")
            return
        if question:
            print(f"Agent: {run_agent(question)}")


if __name__ == "__main__":
    main()
