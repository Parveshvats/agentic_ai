from datetime import datetime

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, MessagesState, StateGraph

from config.llm_config import get_groq_llm

SYSTEM_PROMPT = (
    "You are a thoughtful conversational assistant. Answer clearly and use "
    "relevant details the user shared earlier in this conversation."
)
THREAD_ID = datetime.now().astimezone().strftime(
    "chat-%Y%m%dT%H%M%S%f%z"
)

model = get_groq_llm(temperature=0, max_tokens=512)


def respond(state: MessagesState) -> dict[str, list[AIMessage]]:
    messages = [SystemMessage(content=SYSTEM_PROMPT), *state["messages"]]
    return {"messages": [model.invoke(messages)]}


builder = StateGraph(MessagesState)
builder.add_node("memory_assistant", respond)
builder.add_edge(START, "memory_assistant")
builder.add_edge("memory_assistant", END)

agent = builder.compile(checkpointer=InMemorySaver())

png_bytes = agent.get_graph().draw_mermaid_png(
    output_file_path="memory_agent_graph.png"
)

def run_agent(question: str, thread_id: str = THREAD_ID) -> str:
    result = agent.invoke(
        {"messages": [HumanMessage(content=question)]},
        config={"configurable": {"thread_id": thread_id}},
    )
    return str(result["messages"][-1].content)


def main() -> None:
    print("Memory-enabled conversational agent. Type 'exit' to quit.")
    print(f"Conversation thread: {THREAD_ID}")
    while True:
        question = input("\nYou: ").strip()
        if question.lower() in {"exit", "quit"}:
            print("Goodbye!")
            return
        if question:
            print(f"Agent: {run_agent(question)}")


if __name__ == "__main__":
    main()
