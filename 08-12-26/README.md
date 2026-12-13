# Day 5: Fresh memory-enabled agent

This folder contains a new LangGraph conversational assistant with
`InMemorySaver` checkpointing and per-thread conversation history. It does not
reuse the Day 4 agent or its tools.

Run it from the repository root:

```powershell
uv run .\08-12-26\memory_agent.py
```

The script uses the repository's shared LLM configuration. Set
`LLM_PROVIDER=groq` and `GROQ_API_KEY` to use Groq, or set
`LLM_PROVIDER=ollama` and make sure the configured Ollama model is available
locally. See the repository README for provider configuration.

See [DESIGN.md](DESIGN.md) for the graph, state, transitions, and memory
behavior.
