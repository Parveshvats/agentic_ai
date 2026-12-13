# Day 4: Tool-calling agents

Both agents use the shared LLM configuration selected by `LLM_PROVIDER` in the
repository `.env` file, along with the same calculator and time tools.

- `tool_agent_manual.py` explicitly builds the LangGraph model/tool loop with
  `StateGraph`, `ToolNode`, and `tools_condition`.
- `tool_agent_with_create_agent.py` delegates that orchestration to LangChain's
  `create_agent`.

Run either from the repository root:

```powershell
uv run .\07-12-26\tool_agent_manual.py
uv run .\07-12-26\tool_agent_with_create_agent.py
```

Try asking for an arithmetic result, the current time, or both. The hand-built
version makes each graph step visible in the source; `create_agent` provides the
same tool-calling behavior with less orchestration code. Both scripts save their
graph image beside the source file. Each tool prints a message when called.
