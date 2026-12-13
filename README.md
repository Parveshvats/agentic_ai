# agentic_ai
List of agentic ai daily tasks

The shared LLM configuration is available to scripts in each task folder
through `from config.llm_config import get_llm`. Set `LLM_PROVIDER` in the
repository `.env` file to `groq` or `ollama`; changing that single value
switches all examples using the shared configuration.

Pass `max_tokens` when a response limit is needed; it is optional:
`get_llm(temperature=0.2, max_tokens=150)`.

Groq requires `GROQ_API_KEY`. For Ollama, start the local Ollama service and
pull the configured model (default `llama3.1`; for example,
`ollama pull llama3.1`). The model and Ollama server URL can be set with
`OLLAMA_MODEL_NAME` and `OLLAMA_BASE_URL`.
