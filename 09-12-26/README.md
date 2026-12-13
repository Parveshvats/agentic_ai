# Day 6: PDF RAG search with PostgreSQL and pgvector

The script extracts text from every PDF under `documents/`, creates overlapping
page-local chunks, embeds them locally with
`sentence-transformers/all-MiniLM-L6-v2`, and stores the chunks and vectors in
a PostgreSQL database using the pgvector extension.

Chunks are approximately 900 characters with 120 characters of overlap. The
splitter prefers paragraph and sentence boundaries and never crosses PDF page
boundaries. Each vector stores its PDF filename, page number, and chunk number
as metadata for source attribution.

Embeddings are generated locally. The extracted text and vectors are stored
in the PostgreSQL database configured in `.env`.

## Configure and run

Set `PGVECTOR_CONNECTION_STRING` in the repository `.env` file:

```dotenv
PGVECTOR_CONNECTION_STRING="postgresql+psycopg://user:password@localhost:5432/your_database"
```

For managed PostgreSQL, use the provider's connection string and include any
required TLS options, such as `?sslmode=require`. URL-encode special characters
in the username or password. `.env.example` contains a placeholder only; keep
your real connection string and password out of source control.

The database must have the `vector` extension available. The script asks
pgvector to enable it automatically; if your database user cannot create
extensions, enable `vector` through your database provider first.

From the repository root, install dependencies and start the search:

```powershell
uv sync
uv run .\09-12-26\rag_search.py
```

The first run downloads the embedding model from Hugging Face, reads the PDFs,
creates the `day6_pdf_documents` collection if needed, and inserts the vectors.
Later runs reuse matching chunks. Enter searches such as:

```text
employee benefits
wellbeing support
resume project experience
```

Each result displays the source file, page number, relevance score, and
retrieved passage. Type `exit` to quit.

Run one search and exit:

```powershell
uv run .\09-12-26\rag_search.py --query "wellbeing support" --top-k 3
```

Rebuild the index after adding or changing PDFs:

```powershell
uv run .\09-12-26\rag_search.py --reindex
```

`--reindex` replaces the `day6_pdf_documents` collection's contents with the
current PDFs. Do not store unrelated vectors in this collection.

Scanned/image-only PDFs need OCR before they can be indexed. The script reports
an error if no extractable text is found.

## Windows Application Control error

If model initialization reports that Application Control blocked
`sklearn.utils._isfinite`, the OS policy is blocking a native dependency used
by `sentence-transformers`; it is not a PostgreSQL connection or missing-package
error. `uv sync` installs the declared dependencies but cannot change that policy.
Ask your IT administrator to review the Application Control event and approve
the trusted dependency or provide an approved Python environment. Do not
disable or bypass the policy.
