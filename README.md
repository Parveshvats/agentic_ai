# agentic_ai
List of agentic ai daily tasks

Shared Groq configuration is available to scripts in each task folder through
`from config.llm_config import get_groq_llm`.

Pass `max_tokens` when a response limit is needed; it is optional:
`get_groq_llm(temperature=0.2, max_tokens=150)`.
