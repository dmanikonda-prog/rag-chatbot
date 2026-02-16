"""
RAG Engine - Core logic for PDF ingestion and question answering.

Flow:
  1. INGEST: PDF → Extract text → Chunk → Embed → Store in ChromaDB
  2. QUERY:  Question → Embed → Similarity search → Top-K chunks → LLM → Answer

Supports multiple LLM providers: Google Gemini (default), Anthropic Claude, Sarvam AI.
"""

import os
import csv
import io
import fitz  # PyMuPDF
import chromadb
from chromadb.config import Settings
from sentence_transformers import SentenceTransformer
from langchain_text_splitters import RecursiveCharacterTextSplitter


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
CHROMA_DIR = os.path.join(os.path.dirname(__file__), "chroma_db")
COLLECTION_NAME = "pdf_documents"
EMBEDDING_MODEL = "all-MiniLM-L6-v2"  # Small, fast, runs locally
CHUNK_SIZE = 1000      # characters per chunk
CHUNK_OVERLAP = 100    # overlap between consecutive chunks
TOP_K = 50             # number of chunks to retrieve per query (set high for small datasets)

# Model configurations per provider
MODEL_CONFIG = {
    "Google Gemini": {
        "model": "gemini-2.0-flash",
        "env_key": "GOOGLE_API_KEY",
    },
    "Anthropic Claude": {
        "model": "claude-sonnet-4-5-20250929",
        "env_key": "ANTHROPIC_API_KEY",
    },
    "Sarvam AI": {
        "model": "sarvam-m",
        "env_key": "SARVAM_API_KEY",
    },
}


# ---------------------------------------------------------------------------
# Lazy-loaded singletons
# ---------------------------------------------------------------------------
_embedding_model = None
_chroma_client = None


def _get_embedding_model() -> SentenceTransformer:
    """Load the sentence-transformer model (cached after first call)."""
    global _embedding_model
    if _embedding_model is None:
        _embedding_model = SentenceTransformer(EMBEDDING_MODEL)
    return _embedding_model


def _get_chroma_client() -> chromadb.PersistentClient:
    """Get or create the ChromaDB persistent client."""
    global _chroma_client
    if _chroma_client is None:
        _chroma_client = chromadb.PersistentClient(path=CHROMA_DIR)
    return _chroma_client


def _get_collection():
    """Get or create the ChromaDB collection."""
    client = _get_chroma_client()
    return client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},  # cosine similarity
    )


# ---------------------------------------------------------------------------
# Step 1: Text Extraction (PDF, CSV, TXT)
# ---------------------------------------------------------------------------
def extract_text_from_pdf(pdf_path: str) -> str:
    """Extract all text from a PDF file using PyMuPDF."""
    doc = fitz.open(pdf_path)
    text = ""
    for page in doc:
        text += page.get_text()
    doc.close()
    return text


def extract_text_from_csv(csv_path: str) -> str:
    """Extract text from a CSV file by converting each row to a readable string."""
    with open(csv_path, "r", encoding="utf-8", errors="replace") as f:
        reader = csv.DictReader(f)
        rows = []
        for row in reader:
            # Convert each row to "key: value" format for better context
            row_text = ", ".join(f"{k}: {v}" for k, v in row.items() if v)
            rows.append(row_text)
        return "\n".join(rows)


def extract_text_from_txt(txt_path: str) -> str:
    """Extract text from a plain text file."""
    with open(txt_path, "r", encoding="utf-8", errors="replace") as f:
        return f.read()


def extract_text(file_path: str) -> str:
    """Extract text from a file based on its extension."""
    ext = os.path.splitext(file_path)[1].lower()
    if ext == ".pdf":
        return extract_text_from_pdf(file_path)
    elif ext == ".csv":
        return extract_text_from_csv(file_path)
    elif ext == ".txt":
        return extract_text_from_txt(file_path)
    else:
        raise ValueError(f"Unsupported file type: {ext}")


def _extract_by_name(file_path: str, original_name: str) -> str:
    """Extract text using the original filename's extension to detect type."""
    ext = os.path.splitext(original_name)[1].lower()
    if ext == ".pdf":
        return extract_text_from_pdf(file_path)
    elif ext == ".csv":
        return extract_text_from_csv(file_path)
    elif ext == ".txt":
        return extract_text_from_txt(file_path)
    else:
        raise ValueError(f"Unsupported file type: {ext}")


# ---------------------------------------------------------------------------
# Step 2: Text Chunking
# ---------------------------------------------------------------------------
def chunk_text(text: str, source: str) -> list:
    """
    Split text into overlapping chunks.

    Returns a list of dicts: [{"text": "...", "source": "file.pdf", "chunk_id": 0}, ...]
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        length_function=len,
    )
    chunks = splitter.split_text(text)
    return [
        {"text": chunk, "source": source, "chunk_id": i}
        for i, chunk in enumerate(chunks)
    ]


# ---------------------------------------------------------------------------
# Step 3: Generate Embeddings
# ---------------------------------------------------------------------------
def embed_texts(texts: list) -> list:
    """Generate embeddings for a list of text strings."""
    model = _get_embedding_model()
    embeddings = model.encode(texts, show_progress_bar=True)
    return embeddings.tolist()


# ---------------------------------------------------------------------------
# Step 4: Store in ChromaDB
# ---------------------------------------------------------------------------
def store_chunks(chunks: list) -> int:
    """
    Embed and store chunks in ChromaDB.
    Returns the number of chunks stored.
    """
    if not chunks:
        return 0

    collection = _get_collection()
    texts = [c["text"] for c in chunks]
    embeddings = embed_texts(texts)

    # ChromaDB requires unique string IDs
    existing_count = collection.count()
    ids = [f"chunk_{existing_count + i}" for i in range(len(chunks))]

    metadatas = [
        {"source": c["source"], "chunk_id": c["chunk_id"]}
        for c in chunks
    ]

    collection.add(
        ids=ids,
        documents=texts,
        embeddings=embeddings,
        metadatas=metadatas,
    )
    return len(chunks)


# ---------------------------------------------------------------------------
# Public API: Ingest
# ---------------------------------------------------------------------------
def ingest_files(file_paths: list, original_names: list = None) -> dict:
    """
    Full ingestion pipeline: extract → chunk → embed → store.
    Supports PDF, CSV, and TXT files.

    Args:
        file_paths: List of file paths to ingest.
        original_names: Optional list of original filenames (preserves upload names).

    Returns:
        dict with stats: {"files_processed": N, "chunks_stored": M}
    """
    total_chunks = 0
    for i, path in enumerate(file_paths):
        filename = original_names[i] if original_names else os.path.basename(path)
        # Use original name's extension for type detection when available
        detect_path = filename if original_names else path
        print(f"Processing: {filename}")

        # Extract based on file type
        try:
            text = extract_text(detect_path) if not original_names else _extract_by_name(path, filename)
        except ValueError as e:
            print(f"  Skipping {filename}: {e}")
            continue

        if not text.strip():
            print(f"  No text found in {filename}, skipping.")
            continue

        # Chunk
        chunks = chunk_text(text, source=filename)
        print(f"  -> {len(chunks)} chunks created")

        # Embed + Store
        stored = store_chunks(chunks)
        total_chunks += stored
        print(f"  -> {stored} chunks stored in ChromaDB")

    return {"files_processed": len(file_paths), "chunks_stored": total_chunks}


# ---------------------------------------------------------------------------
# LLM Providers
# ---------------------------------------------------------------------------
def _call_gemini(system_prompt: str, user_prompt: str) -> str:
    """Call Google Gemini API."""
    from google import genai

    client = genai.Client(api_key=os.environ["GOOGLE_API_KEY"])
    response = client.models.generate_content(
        model=MODEL_CONFIG["Google Gemini"]["model"],
        contents=user_prompt,
        config=genai.types.GenerateContentConfig(
            system_instruction=system_prompt,
        ),
    )
    return response.text


def _call_claude(system_prompt: str, user_prompt: str) -> str:
    """Call Anthropic Claude API."""
    import anthropic

    client = anthropic.Anthropic()  # uses ANTHROPIC_API_KEY env var
    response = client.messages.create(
        model=MODEL_CONFIG["Anthropic Claude"]["model"],
        max_tokens=1024,
        system=system_prompt,
        messages=[{"role": "user", "content": user_prompt}],
    )
    return response.content[0].text


def _call_sarvam(system_prompt: str, user_prompt: str) -> str:
    """Call Sarvam AI API."""
    from sarvamai import SarvamAI

    client = SarvamAI(api_subscription_key=os.environ["SARVAM_API_KEY"])
    response = client.chat.completions(
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
    )
    return response.choices[0].message.content


# Provider dispatch map
_LLM_PROVIDERS = {
    "Google Gemini": _call_gemini,
    "Anthropic Claude": _call_claude,
    "Sarvam AI": _call_sarvam,
}


# ---------------------------------------------------------------------------
# Public API: Query
# ---------------------------------------------------------------------------
def query(question: str, provider: str = "Google Gemini", n_results: int = TOP_K) -> dict:
    """
    RAG query pipeline: embed question → search → build prompt → call LLM.

    Args:
        question: The user's question.
        provider: LLM provider name ("Google Gemini", "Anthropic Claude", "Sarvam AI").
        n_results: Number of chunks to retrieve.

    Returns:
        dict with: {"answer": "...", "sources": [...], "provider": "..."}
    """
    collection = _get_collection()

    if collection.count() == 0:
        return {
            "answer": "No documents have been ingested yet. Please upload and ingest PDFs first.",
            "sources": [],
            "provider": provider,
        }

    # Embed the question
    question_embedding = embed_texts([question])[0]

    # Similarity search in ChromaDB
    results = collection.query(
        query_embeddings=[question_embedding],
        n_results=min(n_results, collection.count()),
    )

    # Build context from retrieved chunks
    retrieved_docs = results["documents"][0]
    retrieved_meta = results["metadatas"][0]

    context = "\n\n---\n\n".join(
        f"[Source: {meta['source']}]\n{doc}"
        for doc, meta in zip(retrieved_docs, retrieved_meta)
    )

    # Build the prompt
    system_prompt = (
        "You are a helpful assistant that answers questions based on the provided context. "
        "Use ONLY the information from the context below to answer. "
        "If the context doesn't contain enough information to answer, say so clearly. "
        "Cite which source document(s) you used."
    )

    user_prompt = f"""Context (retrieved from documents):
{context}

---

Question: {question}

Please answer based on the context above."""

    # Call the selected LLM provider
    call_fn = _LLM_PROVIDERS[provider]
    answer = call_fn(system_prompt, user_prompt)

    # Build sources list
    sources = [
        {"text": doc[:200] + "..." if len(doc) > 200 else doc, "source": meta["source"]}
        for doc, meta in zip(retrieved_docs, retrieved_meta)
    ]

    return {"answer": answer, "sources": sources, "provider": provider}


# ---------------------------------------------------------------------------
# Public API: Reset
# ---------------------------------------------------------------------------
def reset_database():
    """Delete all documents from the vector store."""
    client = _get_chroma_client()
    client.delete_collection(COLLECTION_NAME)
    print("Database reset complete.")


def get_stats() -> dict:
    """Get current database statistics."""
    collection = _get_collection()
    return {"total_chunks": collection.count()}
