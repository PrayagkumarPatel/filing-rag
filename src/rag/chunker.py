"""
chunker.py
Section-aware text chunking for 10-K filings.

Target ~500-800 tokens for narrative sections (Item 1, 1A, 7) with overlap so
retrieval doesn't miss facts that span paragraph boundaries. Item 8 (financial
statements) uses larger chunks and line-aware splits because table rows don't
pack cleanly into sentence/paragraph units.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Iterable

# Rough English token estimate — good enough for chunk sizing without tiktoken.
CHARS_PER_TOKEN = 4

DEFAULT_TARGET_TOKENS = 650
DEFAULT_OVERLAP_TOKENS = 150
DEFAULT_MIN_CHUNK_CHARS = 80

# Item 8 is dense numeric tables; keep more context per chunk.
ITEM8_TARGET_TOKENS = 1000
ITEM8_OVERLAP_TOKENS = 100


@dataclass(frozen=True)
class ChunkConfig:
    target_tokens: int = DEFAULT_TARGET_TOKENS
    overlap_tokens: int = DEFAULT_OVERLAP_TOKENS
    min_chunk_chars: int = DEFAULT_MIN_CHUNK_CHARS


@dataclass
class DocumentChunk:
    text: str
    section: str
    chunk_index: int
    company: str
    fiscal_year: str
    token_estimate: int = field(default=0)

    def __post_init__(self) -> None:
        if self.token_estimate == 0:
            self.token_estimate = estimate_tokens(self.text)


def estimate_tokens(text: str) -> int:
    return max(1, len(text) // CHARS_PER_TOKEN)


def _target_chars(config: ChunkConfig) -> int:
    return config.target_tokens * CHARS_PER_TOKEN


def _overlap_chars(config: ChunkConfig) -> int:
    return config.overlap_tokens * CHARS_PER_TOKEN


def _section_config(section_name: str) -> ChunkConfig:
    if section_name.startswith("Item 8"):
        return ChunkConfig(
            target_tokens=ITEM8_TARGET_TOKENS,
            overlap_tokens=ITEM8_OVERLAP_TOKENS,
        )
    return ChunkConfig()


def _split_paragraphs(text: str, section_name: str) -> list[str]:
    """Split section body into chunkable units."""
    text = text.strip()
    if not text:
        return []

    if section_name.startswith("Item 8"):
        # Tables often use single newlines between rows; keep row groups together.
        parts = re.split(r"\n{2,}", text)
        units: list[str] = []
        for part in parts:
            part = part.strip()
            if not part:
                continue
            if len(part) <= _target_chars(_section_config(section_name)) * 1.5:
                units.append(part)
            else:
                units.extend(line.strip() for line in part.split("\n") if line.strip())
        return units

    parts = re.split(r"\n{2,}", text)
    return [p.strip() for p in parts if p.strip()]


def _split_long_unit(unit: str, max_chars: int) -> list[str]:
    """Break an oversized paragraph on sentence boundaries when possible."""
    if len(unit) <= max_chars:
        return [unit]

    sentences = re.split(r"(?<=[.!?])\s+", unit)
    if len(sentences) <= 1:
        # Hard split as last resort (e.g. table rows with no punctuation).
        return [unit[i : i + max_chars] for i in range(0, len(unit), max_chars)]

    pieces: list[str] = []
    current = ""
    for sentence in sentences:
        candidate = f"{current} {sentence}".strip() if current else sentence
        if len(candidate) <= max_chars:
            current = candidate
        else:
            if current:
                pieces.append(current)
            current = sentence if len(sentence) <= max_chars else sentence[:max_chars]
    if current:
        pieces.append(current)
    return pieces


def _overlap_tail(text: str, overlap_chars: int) -> str:
    if overlap_chars <= 0 or len(text) <= overlap_chars:
        return text
    tail = text[-overlap_chars:]
    # Prefer starting overlap at a word/line boundary.
    boundary = tail.find("\n")
    if boundary != -1 and boundary < len(tail) - 20:
        return tail[boundary + 1 :].lstrip()
    space = tail.find(" ")
    if space != -1 and space < len(tail) - 20:
        return tail[space + 1 :].lstrip()
    return tail


def chunk_section_text(
    text: str,
    section_name: str,
    company: str,
    fiscal_year: str,
    start_index: int = 0,
) -> list[DocumentChunk]:
    """Chunk one section's body text into retrieval-ready pieces."""
    config = _section_config(section_name)
    target_chars = _target_chars(config)
    overlap_chars = _overlap_chars(config)

    units: list[str] = []
    for paragraph in _split_paragraphs(text, section_name):
        units.extend(_split_long_unit(paragraph, target_chars))

    if not units:
        return []

    chunks: list[DocumentChunk] = []
    current_parts: list[str] = []
    current_len = 0
    chunk_index = start_index

    def flush_chunk() -> None:
        nonlocal chunk_index, current_parts, current_len
        if not current_parts:
            return
        chunk_text = "\n\n".join(current_parts).strip()
        if len(chunk_text) >= config.min_chunk_chars:
            chunks.append(
                DocumentChunk(
                    text=chunk_text,
                    section=section_name,
                    chunk_index=chunk_index,
                    company=company.upper(),
                    fiscal_year=str(fiscal_year),
                )
            )
            chunk_index += 1
        current_parts = []
        current_len = 0

    for unit in units:
        unit_len = len(unit)
        separator_len = 2 if current_parts else 0
        if current_parts and current_len + separator_len + unit_len > target_chars:
            flush_chunk()
            if chunks and overlap_chars > 0:
                overlap = _overlap_tail(chunks[-1].text, overlap_chars)
                if overlap:
                    current_parts = [overlap]
                    current_len = len(overlap)

        if current_parts:
            current_len += 2 + unit_len
        else:
            current_len = unit_len
        current_parts.append(unit)

    flush_chunk()
    return chunks


def chunk_filing(
    sections: dict[str, str],
    company: str,
    fiscal_year: str,
    *,
    skip_empty: bool = True,
    min_section_chars: int = 50,
) -> list[DocumentChunk]:
    """Chunk all parsed sections from a filing."""
    all_chunks: list[DocumentChunk] = []
    for section_name, body in sections.items():
        if skip_empty and len(body.strip()) < min_section_chars:
            continue
        section_chunks = chunk_section_text(
            body,
            section_name,
            company=company,
            fiscal_year=fiscal_year,
            start_index=0,
        )
        all_chunks.extend(section_chunks)
    return all_chunks


def summarize_chunks(chunks: Iterable[DocumentChunk]) -> None:
    """Print chunk counts and token stats grouped by section."""
    by_section: dict[str, list[DocumentChunk]] = {}
    for chunk in chunks:
        by_section.setdefault(chunk.section, []).append(chunk)

    print(f"{'Section':<90} {'Chunks':>8} {'Avg tokens':>12} {'Max tokens':>12}")
    print("-" * 126)
    total = 0
    for section, section_chunks in by_section.items():
        tokens = [c.token_estimate for c in section_chunks]
        avg_t = sum(tokens) // len(tokens)
        max_t = max(tokens)
        print(f"{section[:88]:<90} {len(section_chunks):>8} {avg_t:>12} {max_t:>12}")
        total += len(section_chunks)
    print("-" * 126)
    print(f"Total chunks: {total}")


if __name__ == "__main__":
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

    from src.data.parser import parse_10k_sections

    html_path = sys.argv[1] if len(sys.argv) > 1 else "data/raw/aapl_10k_2025.html"
    company = sys.argv[2] if len(sys.argv) > 2 else "AAPL"
    fiscal_year = sys.argv[3] if len(sys.argv) > 3 else "2025"

    sections = parse_10k_sections(html_path)
    chunks = chunk_filing(sections, company=company, fiscal_year=fiscal_year)
    summarize_chunks(chunks)

    sample = next((c for c in chunks if c.section.startswith("Item 1A")), chunks[0])
    print(f"\n--- Sample chunk from '{sample.section}' (chunk {sample.chunk_index}) ---")
    print(f"Tokens (~): {sample.token_estimate}")
    print(sample.text[:400])
    print("...")
