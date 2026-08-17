"""
embed_store.py
Local embeddings (sentence-transformers) + persistent ChromaDB vector store.

Uses all-MiniLM-L6-v2 (384-dim, fast on Apple Silicon CPU/MPS). ChromaDB gives
metadata filtering (company, fiscal_year, section) without a separate index layer.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import chromadb
from chromadb.api.models.Collection import Collection
from sentence_transformers import SentenceTransformer

from src.rag.chunker import DocumentChunk

DEFAULT_MODEL = "all-MiniLM-L6-v2"
DEFAULT_PERSIST_DIR = "chroma_db"
DEFAULT_COLLECTION = "filings"
EMBED_BATCH_SIZE = 64


def _section_slug(section: str) -> str:
    """Short metadata-safe slug, e.g. 'Item 1A. Risk Factors' -> 'item_1a'."""
    match = re.match(r"Item\s+(\d+[A-Za-z]?)", section, re.IGNORECASE)
    if match:
        return f"item_{match.group(1).lower()}"
    slug = re.sub(r"[^a-z0-9]+", "_", section.lower()).strip("_")
    return slug[:64] or "section"


def _chunk_id(chunk: DocumentChunk) -> str:
    slug = _section_slug(chunk.section)
    return f"{chunk.company.lower()}_{chunk.fiscal_year}_{slug}_{chunk.chunk_index:04d}"


class FilingEmbedStore:
    """Embed filing chunks and persist/query them in ChromaDB."""

    def __init__(
        self,
        persist_dir: str | Path = DEFAULT_PERSIST_DIR,
        model_name: str = DEFAULT_MODEL,
    ) -> None:
        self.persist_dir = Path(persist_dir)
        self.persist_dir.mkdir(parents=True, exist_ok=True)
        self.model_name = model_name
        self._model: SentenceTransformer | None = None
        self.client = chromadb.PersistentClient(path=str(self.persist_dir))

    @property
    def model(self) -> SentenceTransformer:
        if self._model is None:
            print(f"Loading embedding model '{self.model_name}' (first run may download ~90MB)...")
            self._model = SentenceTransformer(self.model_name)
        return self._model

    def get_collection(self, name: str = DEFAULT_COLLECTION) -> Collection:
        return self.client.get_or_create_collection(
            name=name,
            metadata={"hnsw:space": "cosine"},
        )

    def _chunk_metadata(self, chunk: DocumentChunk) -> dict[str, str | int]:
        return {
            "company": chunk.company.upper(),
            "fiscal_year": chunk.fiscal_year,
            "section": chunk.section,
            "section_slug": _section_slug(chunk.section),
            "chunk_index": chunk.chunk_index,
            "token_estimate": chunk.token_estimate,
        }

    def upsert_chunks(
        self,
        chunks: list[DocumentChunk],
        collection_name: str = DEFAULT_COLLECTION,
        batch_size: int = EMBED_BATCH_SIZE,
    ) -> int:
        """Embed and upsert chunks. Returns number of chunks stored."""
        if not chunks:
            return 0

        collection = self.get_collection(collection_name)
        stored = 0

        for start in range(0, len(chunks), batch_size):
            batch = chunks[start : start + batch_size]
            texts = [c.text for c in batch]
            embeddings = self.model.encode(
                texts,
                show_progress_bar=False,
                convert_to_numpy=True,
            ).tolist()

            collection.upsert(
                ids=[_chunk_id(c) for c in batch],
                documents=texts,
                embeddings=embeddings,
                metadatas=[self._chunk_metadata(c) for c in batch],
            )
            stored += len(batch)

        return stored

    def delete_filing(
        self,
        company: str,
        fiscal_year: str,
        collection_name: str = DEFAULT_COLLECTION,
    ) -> None:
        """Remove all chunks for a company/year before re-indexing."""
        collection = self.get_collection(collection_name)
        collection.delete(
            where={
                "$and": [
                    {"company": {"$eq": company.upper()}},
                    {"fiscal_year": {"$eq": str(fiscal_year)}},
                ]
            }
        )

    def query(
        self,
        query_text: str,
        n_results: int = 5,
        *,
        company: str | None = None,
        fiscal_year: str | None = None,
        section_slug: str | None = None,
        collection_name: str = DEFAULT_COLLECTION,
    ) -> list[dict[str, Any]]:
        """Semantic search over stored chunks."""
        collection = self.get_collection(collection_name)
        where = _build_where_filter(company, fiscal_year, section_slug)

        query_kwargs: dict[str, Any] = {
            "query_embeddings": self.model.encode([query_text], show_progress_bar=False).tolist(),
            "n_results": n_results,
            "include": ["documents", "metadatas", "distances"],
        }
        if where:
            query_kwargs["where"] = where

        result = collection.query(**query_kwargs)

        hits: list[dict[str, Any]] = []
        if not result["ids"] or not result["ids"][0]:
            return hits

        for doc_id, document, metadata, distance in zip(
            result["ids"][0],
            result["documents"][0],
            result["metadatas"][0],
            result["distances"][0],
        ):
            hits.append(
                {
                    "id": doc_id,
                    "text": document,
                    "metadata": metadata,
                    "distance": distance,
                }
            )
        return hits

    def count(
        self,
        company: str | None = None,
        fiscal_year: str | None = None,
        collection_name: str = DEFAULT_COLLECTION,
    ) -> int:
        collection = self.get_collection(collection_name)
        where = _build_where_filter(company, fiscal_year, None)
        if where:
            # ChromaDB's count() has no where= filter; use get() for filtered counts.
            result = collection.get(where=where, include=[])
            return len(result["ids"])
        return collection.count()


def _build_where_filter(
    company: str | None,
    fiscal_year: str | None,
    section_slug: str | None,
) -> dict[str, Any] | None:
    clauses: list[dict[str, Any]] = []
    if company:
        clauses.append({"company": {"$eq": company.upper()}})
    if fiscal_year:
        clauses.append({"fiscal_year": {"$eq": str(fiscal_year)}})
    if section_slug:
        clauses.append({"section_slug": {"$eq": section_slug.lower()}})

    if not clauses:
        return None
    if len(clauses) == 1:
        return clauses[0]
    return {"$and": clauses}


if __name__ == "__main__":
    import sys

    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

    from src.data.parser import parse_10k_sections
    from src.rag.chunker import chunk_filing

    html_path = sys.argv[1] if len(sys.argv) > 1 else "data/raw/aapl_10k_2025.html"
    company = sys.argv[2] if len(sys.argv) > 2 else "AAPL"
    fiscal_year = sys.argv[3] if len(sys.argv) > 3 else "2025"

    sections = parse_10k_sections(html_path)
    chunks = chunk_filing(sections, company=company, fiscal_year=fiscal_year)

    store = FilingEmbedStore()
    store.delete_filing(company, fiscal_year)
    n = store.upsert_chunks(chunks)
    print(f"Stored {n} chunks in '{DEFAULT_PERSIST_DIR}' collection '{DEFAULT_COLLECTION}'.")

    hits = store.query(
        "What are the main supply chain and manufacturing risks?",
        n_results=3,
        company=company,
        fiscal_year=fiscal_year,
        section_slug="item_1a",
    )
    print("\n--- Sample retrieval (Item 1A filter) ---")
    for i, hit in enumerate(hits, 1):
        meta = hit["metadata"]
        print(f"\n[{i}] {meta['section']} (chunk {meta['chunk_index']}, distance={hit['distance']:.4f})")
        print(hit["text"][:300])
        print("...")
