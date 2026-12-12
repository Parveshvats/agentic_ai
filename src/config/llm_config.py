import os

from dotenv import load_dotenv
from langchain_groq import ChatGroq

load_dotenv()


def get_groq_llm(
    model: str | None = None,
    temperature: float = 0.0,
    max_tokens: int | None = None,
) -> ChatGroq:
    api_key = os.getenv("GROQ_API_KEY")
    model_name = model or os.getenv("GROQ_MODEL_NAME") or "openai/gpt-oss-120b"
    if not api_key:
        raise ValueError("GROQ_API_KEY is missing. Add it to your .env file.")
    return ChatGroq(
        model=model_name,
        api_key=api_key,
        temperature=temperature,
        max_tokens=max_tokens,
    )
