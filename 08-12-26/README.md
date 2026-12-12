# Day 5: Fresh memory-enabled agent

This folder contains a new LangGraph conversational assistant with
`InMemorySaver` checkpointing and per-thread conversation history. It does not
reuse the Day 4 agent or its tools.

Run it from the repository root:

```powershell
uv run .\08-12-26\memory_agent.py
```

The script uses the repository's shared Groq configuration. Set
`GROQ_API_KEY` in the repository `.env` file before running.

See [DESIGN.md](DESIGN.md) for the graph, state, transitions, and memory
behavior.
