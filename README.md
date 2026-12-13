# Agentic AI Daily Tasks

A collection of small Python projects exploring LangChain, LangGraph, LLM
providers, tool calling, conversational memory, and retrieval with PostgreSQL
and pgvector. Each dated folder is a standalone learning task; the shared LLM
configuration lives in `src/config/llm_config.py`.

## Tasks

| Folder | Project | What it demonstrates |
| --- | --- | --- |
| [`02-12-26/`](./02-12-26/) | Hello LLM | A command-line chat loop with message history, plus a notebook version. |
| [`03-12-26/`](./03-12-26/) | Basic LangGraph | A graph that cleans a question and sends it to an LLM; includes a Python and notebook version. |
| [`04-12-26/`](./04-12-26/) | Router graph | Classifies questions as math, IT, or general, then routes them to a response node. |
| [`07-12-26/`](./07-12-26/) | Tool-calling agents | Calculator and local-time tools, using both a hand-built LangGraph loop and LangChain `create_agent`. See the [task README](./07-12-26/README.md). |
| [`08-12-26/`](./08-12-26/) | Memory agent | A LangGraph assistant with per-thread conversation history using `InMemorySaver`. See the [task README](./08-12-26/README.md) and [design notes](./08-12-26/DESIGN.md). |
| [`09-12-26/`](./09-12-26/) | PDF RAG search | Extracts and chunks local PDFs, embeds them locally, and searches a PostgreSQL pgvector collection. See the [task README](./09-12-26/README.md). |

Graph scripts render PNG diagrams; unless a script specifies another path,
the image is written relative to the current working directory. The notebooks
provide interactive versions of selected examples.

## Requirements

- Python 3.14 or newer
- [uv](https://docs.astral.sh/uv/) for environment and dependency management
- One LLM provider for the chat and agent examples:
  - Groq account and API key, or
  - Ollama installed locally with a model pulled
- PostgreSQL with the pgvector extension for the PDF RAG task only

The project dependencies are declared in `pyproject.toml` and pinned by
`uv.lock`. `requirements.txt` is also provided for pip-based installations.

## Setup

Run these commands from the repository root in PowerShell:

```powershell
uv sync
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
```

If `.env` already exists, keep it and edit the relevant settings rather than
overwriting it. Do not commit `.env` or put credentials in source files.

## Choose the LLM provider

All chat, graph, memory, and tool-agent examples use
`from config.llm_config import get_llm`. Select the provider in the repository
`.env` file by changing one setting:

```dotenv
LLM_PROVIDER="groq"
```

Use `groq` or `ollama` as the value. The setting defaults to `groq` if it is
omitted.

### Groq

Set the key in `.env`; the model name is optional:

```dotenv
LLM_PROVIDER="groq"
GROQ_API_KEY="your-groq-api-key"
# Optional; default: openai/gpt-oss-120b
GROQ_MODEL_NAME="openai/gpt-oss-120b"
```

### Local Ollama

Install and start Ollama, then download a model. The default configured model
is `llama3.1`:

```powershell
ollama pull llama3.1
```

Change the provider setting in `.env`; the server URL and model can be
overridden if needed:

```dotenv
LLM_PROVIDER="ollama"
OLLAMA_MODEL_NAME="llama3.1"
OLLAMA_BASE_URL="http://localhost:11434"
```

The Ollama service must be running and the selected model must be available
locally. For tool-agent examples, use an Ollama model that supports tool
calling. Shared helper calls accept `temperature` and optional `max_tokens`;
the latter is mapped to Ollama's `num_predict` setting.

## Run the examples

Run scripts from the repository root so `.env` and shared modules resolve:

```powershell
uv run .\02-12-26\hello_llm.py
uv run .\03-12-26\first_graph.py
uv run .\04-12-26\router_graph.py
uv run .\07-12-26\tool_agent_manual.py
uv run .\07-12-26\tool_agent_with_create_agent.py
uv run .\08-12-26\memory_agent.py
```

Scripts prompt for input as needed; chat loops accept `exit` or `quit` when
available. Open the `.ipynb` files in VS Code or Jupyter to run the notebook
examples.

The memory agent keeps history only in process memory. Its conversation is
lost when the process exits.

## PDF RAG search with pgvector

The RAG task is a retrieval-only search over PDFs, not a generative chat
assistant. It reads PDFs from `09-12-26/documents/`, creates page-local chunks
(target 450 characters with 60 characters of overlap), embeds them locally
using `sentence-transformers/all-MiniLM-L6-v2`, and stores the passages and
vectors in PostgreSQL.

Configure PostgreSQL in `.env`:

```dotenv
PGVECTOR_CONNECTION_STRING="postgresql+psycopg://user:password@localhost:5432/your_database"
```

The database must have the `vector` extension available. The script attempts
to enable it automatically; if the database user cannot create extensions,
enable pgvector through the database provider first. URL-encode special
characters in usernames and passwords, and include provider-required TLS
options for managed databases.

Build or refresh the index, then start interactive search:

```powershell
uv run .\09-12-26\rag_search.py --reindex
uv run .\09-12-26\rag_search.py
```

Run one search and exit:

```powershell
uv run .\09-12-26\rag_search.py --query "wellbeing support" --top-k 3
```

The default minimum relevance score is `0.45`. Results below it are hidden,
so unrelated queries can return no matching passages instead of always
showing the nearest results. Raise or lower the cutoff with
`--min-relevance`, between `0` and `1`:

```powershell
uv run .\09-12-26\rag_search.py --query "wellbeing support" --min-relevance 0.55
```

`--reindex` replaces the contents of the `day6_pdf_documents` collection. Run
it after adding or changing PDFs or chunking settings; otherwise older indexed
chunks can remain. Do not keep unrelated vectors in this collection. The first
run downloads the embedding model. Image-only PDFs need OCR before indexing.

See the [RAG task README](./09-12-26/README.md) for collection details and
Windows-specific troubleshooting.

## Tests

Run the shared provider configuration tests:

```powershell
uv run python -m unittest discover -s tests
```

Run the focused chunking and search tests:

```powershell
uv run python .\09-12-26\test_rag_search.py
```

## Repository layout

```text
.
├── 02-12-26/                 # Basic LLM chat and notebook
├── 03-12-26/                 # LangGraph question flow and notebook
├── 04-12-26/                 # Question router graph
├── 07-12-26/                 # Tool-calling agents and tools
├── 08-12-26/                 # Memory-enabled LangGraph agent
├── 09-12-26/                 # PDF RAG search, tests, and source documents
├── src/
│   ├── config/llm_config.py  # Shared Groq/Ollama provider selection
│   ├── agentic_daily_tasks/
│   └── agentic_tasks/
├── tests/                    # Shared configuration tests
├── .env.example              # Safe configuration template
├── pyproject.toml            # Project metadata and dependencies
├── requirements.txt          # Alternative pip dependency list
└── uv.lock                   # Locked uv dependency versions
```
