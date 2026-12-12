
from config.llm_config import get_groq_llm
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage

llm = get_groq_llm(temperature=0)

# Store conversation history
messages: list[BaseMessage] = [
    SystemMessage(content="You are a helpful AI assistant.")
]

print("\n===== Welcome to Hello LLM Chatbot =====")
print("Type 'exit' to quit.\n")

# Interactive chat loop
while True:
    # Accept user input
    user_input = input("You: ").strip()

    # Exit condition
    if user_input.lower() in ["exit", "quit"]:
        print("LLM: Goodbye! Have a great day!")
        break

    if not user_input:
        continue

    # Add user message to conversation
    messages.append(HumanMessage(content=user_input))

    try:
        # Get response from Groq LLM
        response = llm.invoke(messages)

        # Extract LLM response
        assistant_reply = response.content

        # Print response
        print(f"\nLLM: {assistant_reply}\n")

        # Save assistant response to conversation history
        messages.append(AIMessage(content=assistant_reply))

    except Exception as error:
        print(f"\nError: {error}\n")
        # Remove failed user message from history
        messages.pop()
