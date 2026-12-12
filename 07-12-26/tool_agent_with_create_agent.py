from langchain.agents import create_agent
from langchain_core.messages import HumanMessage, ToolMessage

from config.llm_config import get_groq_llm
from tools import TOOLS

SYSTEM_PROMPT = (
    "You are a helpful assistant. Use calculator for arithmetic, including "
    "supported math functions such as sqrt(), and get_time when asked for the "
    "current time. Use the tools when they are relevant."
)

agent = create_agent(
    model=get_groq_llm(temperature=0, max_tokens=512),
    tools=TOOLS,
    system_prompt=SYSTEM_PROMPT,
    name="tool_agent",
)

def save_graph():

    png_bytes = agent.get_graph().draw_mermaid_png(
        output_file_path="create_tool_agent_graph.png"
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
    print("create_agent tool agent. Type 'exit' to quit.")
    while True:
        question = input("\nYou: ").strip()
        if question.lower() in {"exit", "quit"}:
            print("Goodbye!")
            return
        if question:
            print(f"Agent: {run_agent(question)}")


if __name__ == "__main__":
    main()
