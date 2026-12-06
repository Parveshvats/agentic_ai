
import os
from dotenv import load_dotenv
from groq import Groq

# Load environment variables
load_dotenv()

# Get Groq configuration
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
MODEL_NAME = os.getenv("GROQ_MODEL_NAME")

# Validate configuration
if not GROQ_API_KEY:
    raise ValueError("GROQ_API_KEY not found in .env file")

if not MODEL_NAME:
    raise ValueError("GROQ_MODEL_NAME not found in .env file")

# Initialize Groq client
client = Groq(api_key=GROQ_API_KEY)

# Store conversation history
messages = [
    {
        "role": "system",
        "content": "You are a helpful AI assistant."
    }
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
    messages.append({
        "role": "user",
        "content": user_input
    })

    try:
        # Get response from Groq LLM
        response = client.chat.completions.create(
            model=MODEL_NAME,
            messages=messages,
            temperature=0
        )

        # Extract LLM response
        assistant_reply = response.choices[0].message.content

        # Print response
        print(f"\nLLM: {assistant_reply}\n")

        # Save assistant response to conversation history
        messages.append({
            "role": "assistant",
            "content": assistant_reply
        })

    except Exception as e:
        print(f"\nError: {e}\n")
        # Remove failed user message from history
        messages.pop()
