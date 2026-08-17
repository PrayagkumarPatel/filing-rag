#!/usr/bin/env python3
"""
02_index.py
Parse a 10-K HTML filing, chunk sections, embed locally, and persist to ChromaDB.

Usage:
    python scripts/02_index.py data/raw/aapl_10k_2025.html --company AAPL --fiscal-year 2025
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.parser import parse_10k_sections, summarize_sections  # noqa: E402
from src.rag.chunker import chunk_filing, summarize_chunks  # noqa: E402
from src.rag.embed_store import DEFAULT_COLLECTION, FilingEmbedStore  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Index a 10-K filing into ChromaDB.")
    parser.add_argument("html_path", help="Path to 10-K HTML file")
    parser.add_argument("--company", default="AAPL", help="Ticker / company code (default: AAPL)")
    parser.add_argument("--fiscal-year", default="2025", help="Fiscal year label (default: 2025)")
    parser.add_argument(
        "--persist-dir",
        default="chroma_db",
        help="ChromaDB persistence directory (default: chroma_db)",
    )
    parser.add_argument(
        "--collection",
        default=DEFAULT_COLLECTION,
        help=f"Chroma collection name (default: {DEFAULT_COLLECTION})",
    )
    parser.add_argument(
        "--reindex",
        action="store_true",
        help="Delete existing chunks for this company/year before upserting",
    )
    args = parser.parse_args()

    html_path = Path(args.html_path)
    if not html_path.exists():
        print(f"Error: file not found: {html_path}", file=sys.stderr)
        sys.exit(1)

    company = args.company.upper()
    fiscal_year = str(args.fiscal_year)

    print(f"Parsing {html_path} ...")
    sections = parse_10k_sections(html_path)
    summarize_sections(sections)

    print("\nChunking ...")
    chunks = chunk_filing(sections, company=company, fiscal_year=fiscal_year)
    summarize_chunks(chunks)

    print(f"\nEmbedding + storing in {args.persist_dir} (collection: {args.collection}) ...")
    store = FilingEmbedStore(persist_dir=args.persist_dir)
    if args.reindex:
        store.delete_filing(company, fiscal_year, collection_name=args.collection)
    stored = store.upsert_chunks(chunks, collection_name=args.collection)

    total = store.count(company=company, fiscal_year=fiscal_year, collection_name=args.collection)
    print(f"\nDone. Upserted {stored} chunks. Collection now has {total} chunks for {company} {fiscal_year}.")

    print("\n--- Smoke-test retrieval ---")
    hits = store.query(
        "What is management's discussion of gross margin trends?",
        n_results=3,
        company=company,
        fiscal_year=fiscal_year,
    )
    for i, hit in enumerate(hits, 1):
        meta = hit["metadata"]
        print(
            f"[{i}] {meta['section']} | chunk {meta['chunk_index']} | "
            f"~{meta['token_estimate']} tokens | distance={hit['distance']:.4f}"
        )
        print(hit["text"][:220].replace("\n", " "))
        print("...")


if __name__ == "__main__":
    main()
