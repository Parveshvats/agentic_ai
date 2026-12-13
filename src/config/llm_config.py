import os

from dotenv import load_dotenv
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_groq import ChatGroq
from langchain_ollama import ChatOllama

load_dotenv()


def get_llm(
    model: str | None = None,
    temperature: float = 0.0,
    max_tokens: int | None = None,
) -> BaseChatModel:
    provider = os.getenv("LLM_PROVIDER", "groq").strip().lower()

    if provider == "groq":
        api_key = os.getenv("GROQ_API_KEY")
        if not api_key:
            raise ValueError("GROQ_API_KEY is missing. Add it to your .env file.")
        return ChatGroq(
            model=model or os.getenv("GROQ_MODEL_NAME") or "openai/gpt-oss-120b",
            api_key=api_key,
            temperature=temperature,
            max_tokens=max_tokens,
        )

    if provider == "ollama":
        return ChatOllama(
            model=model or os.getenv("OLLAMA_MODEL_NAME") or "llama3.1",
            base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
            temperature=temperature,
            num_predict=max_tokens,
        )

    raise ValueError(
        f"Unsupported LLM_PROVIDER '{provider}'. Choose 'groq' or 'ollama'."
    )
