import argparse
import os
import re
from pathlib import Path
from uuid import NAMESPACE_URL, uuid5

from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_postgres import PGVector
from pypdf import PdfReader

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent
DOCUMENTS_DIR = BASE_DIR / "documents"
COLLECTION_NAME = "day6_pdf_documents"
CONNECTION_ENV_VAR = "PGVECTOR_CONNECTION_STRING"
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
CHUNK_SIZE = 450
CHUNK_OVERLAP = 60
DEFAULT_TOP_K = 5
DEFAULT_MIN_RELEVANCE = 0.45


def split_page_text(text: str) -> list[str]:
    paragraphs = [
        re.sub(r"\s+", " ", paragraph).strip()
        for paragraph in re.split(r"\n\s*\n+", text)
    ]
    page_text = "\n\n".join(paragraph for paragraph in paragraphs if paragraph)
    chunks: list[str] = []
    start = 0

    while start < len(page_text):
        end = min(start + CHUNK_SIZE, len(page_text))
        if end < len(page_text):
            minimum_boundary = start + CHUNK_SIZE // 2
            paragraph_boundary = page_text.rfind("\n\n", minimum_boundary, end)
            sentence_boundaries = [
                page_text.rfind(separator, minimum_boundary, end)
                for separator in (". ", "? ", "! ")
            ]
            sentence_boundary = max(sentence_boundaries)
            word_boundary = page_text.rfind(" ", minimum_boundary, end)

            if paragraph_boundary >= minimum_boundary:
                end = paragraph_boundary
            elif sentence_boundary >= minimum_boundary:
                end = sentence_boundary + 1
            elif word_boundary >= minimum_boundary:
                end = word_boundary

        chunk = page_text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end == len(page_text):
            break
        next_start = max(start + 1, end - CHUNK_OVERLAP)
        if not page_text[next_start - 1].isspace():
            word_boundary = page_text.find(" ", next_start, end)
            if word_boundary >= 0:
                next_start = word_boundary + 1
        start = next_start

    return chunks


def load_pdf_chunks(documents_dir: Path = DOCUMENTS_DIR) -> list[Document]:
    pdf_paths = sorted(documents_dir.glob("*.pdf"))
    if not pdf_paths:
        raise FileNotFoundError(f"No PDF documents found in {documents_dir}")

    documents: list[Document] = []
    for pdf_path in pdf_paths:
        reader = PdfReader(str(pdf_path))
        if reader.is_encrypted:
            raise ValueError(f"Encrypted PDF cannot be indexed: {pdf_path.name}")

        for page_number, page in enumerate(reader.pages, start=1):
            page_text = page.extract_text() or ""
            for chunk_number, chunk in enumerate(
                split_page_text(page_text), start=1
            ):
                documents.append(
                    Document(
                        page_content=chunk,
                        metadata={
                            "source": pdf_path.name,
                            "page": page_number,
                            "chunk": chunk_number,
                        },
                    )
                )

    if not documents:
        raise ValueError(
            "No extractable text was found in the PDFs. "
            "Scanned PDFs may need OCR before indexing."
        )
    return documents


def create_embeddings() -> HuggingFaceEmbeddings:
    return HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
        show_progress=False,
    )


def get_connection_string() -> str:
    connection_string = os.getenv(CONNECTION_ENV_VAR)
    if not connection_string:
        raise ValueError(
            f"{CONNECTION_ENV_VAR} is missing. Set it in the repository .env file."
        )
    return connection_string


def create_vector_store(
    embeddings: Embeddings,
    *,
    pre_delete_collection: bool = False,
) -> PGVector:
    return PGVector(
        embeddings=embeddings,
        connection=get_connection_string(),
        collection_name=COLLECTION_NAME,
        pre_delete_collection=pre_delete_collection,
        create_extension=True,
    )


def document_ids(documents: list[Document]) -> list[str]:
    return [
        str(
            uuid5(
                NAMESPACE_URL,
                (
                    f"{document.metadata['source']}:"
                    f"{document.metadata['page']}:"
                    f"{document.metadata['chunk']}:"
                    f"{document.page_content}"
                ),
            )
        )
        for document in documents
    ]


def build_vector_store(
    *,
    reindex: bool = False,
    documents_dir: Path = DOCUMENTS_DIR,
    embeddings: Embeddings | None = None,
) -> tuple[PGVector, int, bool]:
    get_connection_string()
    documents = load_pdf_chunks(documents_dir)
    ids = document_ids(documents)
    embedder = embeddings or create_embeddings()
    vector_store = create_vector_store(
        embedder,
        pre_delete_collection=reindex,
    )
    existing_ids = (
        set()
        if reindex
        else {
            document.id
            for document in vector_store.get_by_ids(ids)
            if document.id is not None
        }
    )
    missing = [
        (document, doc_id)
        for document, doc_id in zip(documents, ids, strict=True)
        if doc_id not in existing_ids
    ]
    if missing:
        vector_store.add_documents(
            [document for document, _ in missing],
            ids=[doc_id for _, doc_id in missing],
        )
    return vector_store, len(ids), bool(missing)


def print_results(results: list[tuple[Document, float]]) -> None:
    if not results:
        print("No matching passages found.")
        return

    for index, (document, score) in enumerate(results, start=1):
        source = document.metadata["source"]
        page = document.metadata["page"]
        print(f"\n[{index}] {source} | page {page} | relevance {score:.3f}")
        print(document.page_content)


def search_documents(
    vector_store: PGVector,
    query: str,
    *,
    top_k: int,
    min_relevance: float,
) -> list[tuple[Document, float]]:
    return vector_store.similarity_search_with_relevance_scores(
        query,
        k=top_k,
        score_threshold=min_relevance,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Search local PDF documents using embeddings and PostgreSQL pgvector."
    )
    parser.add_argument(
        "--reindex",
        action="store_true",
        help="Replace the stored collection using the current PDFs.",
    )
    parser.add_argument(
        "--query",
        help="Run one search query and exit instead of opening the interactive prompt.",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=DEFAULT_TOP_K,
        help=f"Number of results to show (default: {DEFAULT_TOP_K}).",
    )
    parser.add_argument(
        "--min-relevance",
        type=float,
        default=DEFAULT_MIN_RELEVANCE,
        help=(
            "Hide results below this relevance score from 0 to 1 "
            f"(default: {DEFAULT_MIN_RELEVANCE})."
        ),
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.top_k < 1:
        raise ValueError("--top-k must be at least 1.")
    if not 0 <= args.min_relevance <= 1:
        raise ValueError("--min-relevance must be between 0 and 1.")

    get_connection_string()
    print("Loading the local embedding model...")
    embeddings = create_embeddings()
    print("Connecting to PostgreSQL...")
    vector_store, point_count, indexed_now = build_vector_store(
        reindex=args.reindex,
        embeddings=embeddings,
    )
    print(
        f"{'Indexed' if indexed_now else 'Loaded'} {point_count} PDF chunks "
        f"from {DOCUMENTS_DIR}."
    )
    print(f"pgvector collection: {COLLECTION_NAME}")
    print("PDF chunks and locally generated embeddings are stored in PostgreSQL.")

    if args.query:
        print_results(
            search_documents(
                vector_store,
                args.query,
                top_k=args.top_k,
                min_relevance=args.min_relevance,
            )
        )
        return

    print("Enter a search query. Type 'exit' to quit.")
    while True:
        query = input("\nSearch: ").strip()
        if query.casefold() in {"exit", "quit"}:
            print("Goodbye!")
            return
        if not query:
            continue
        results = search_documents(
            vector_store,
            query,
            top_k=args.top_k,
            min_relevance=args.min_relevance,
        )
        print_results(results)


if __name__ == "__main__":
    main()
