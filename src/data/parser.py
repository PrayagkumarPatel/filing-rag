"""
parser.py
Parses a SEC EDGAR 10-K HTML filing into labeled sections (Item 1, Item 1A, etc.)

Strategy (reverse-engineered from actual EDGAR HTML structure):
- EDGAR 10-Ks render each top-level "Item N. <Title>" heading as a <span> with
  inline CSS font-weight:700 (bold), sitting inside a div with a hanging indent
  (margin-top / padding-left / text-indent pattern typical of EDGAR's XBRL viewer output).
- The filing's Table of Contents ALSO contains the string "Item 1A." etc., but as
  a plain (font-weight:400) blue underlined hyperlink <a> tag -- NOT bold.
- So: "is this text a real section heading" == "is it inside a bold (font-weight:700)
  span AND does it match the Item-number pattern". This reliably separates the 23
  real Item headings from the 23 near-identical TOC entries (verified against this filing).
"""

from __future__ import annotations

import re
from collections import OrderedDict
from pathlib import Path

from bs4 import BeautifulSoup, NavigableString, Tag

ITEM_HEADING_RE = re.compile(r"^Item\s+\d+[A-Za-z]?\.?", re.IGNORECASE)


def _clean_whitespace(text: str) -> str:
    """Collapse EDGAR's nbsp / repeated-space soup into normal readable text."""
    text = text.replace("\xa0", " ")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n\s*\n\s*\n+", "\n\n", text)
    return text.strip()


def _is_bold_item_heading(tag: Tag) -> str | None:
    """Return the cleaned heading text if this tag is a bold Item-N heading span, else None."""
    if tag.name != "span":
        return None
    style = tag.get("style", "") or ""
    if "font-weight:700" not in style:
        return None
    txt = _clean_whitespace(tag.get_text())
    if ITEM_HEADING_RE.match(txt):
        return txt
    return None


def parse_10k_sections(html_path: str | Path) -> OrderedDict[str, str]:
    """
    Parse a 10-K HTML file into an OrderedDict mapping
    heading text (e.g. "Item 1A. Risk Factors") -> section body text,
    in document order.
    """
    html_path = Path(html_path)
    html = html_path.read_text(encoding="utf-8", errors="ignore")
    soup = BeautifulSoup(html, "lxml")

    sections: OrderedDict[str, str] = OrderedDict()
    current_section = None
    current_heading_span = None
    buffer: list[str] = []

    def flush() -> None:
        nonlocal buffer
        if current_section is not None:
            text = _clean_whitespace("\n".join(buffer))
            if current_section in sections:
                sections[current_section] += "\n\n" + text
            else:
                sections[current_section] = text
        buffer = []

    for el in soup.descendants:
        if isinstance(el, Tag):
            heading_txt = _is_bold_item_heading(el)
            if heading_txt:
                flush()
                current_section = heading_txt
                current_heading_span = el
                continue
        elif isinstance(el, NavigableString):
            if el.parent.name in ("script", "style"):
                continue
            if current_heading_span is not None and el.parent is current_heading_span:
                continue
            if current_section is None:
                continue
            txt = str(el)
            if txt.strip():
                buffer.append(txt)

    flush()
    return sections


def summarize_sections(sections: OrderedDict[str, str]) -> None:
    """Print a quick sanity-check table: section name + character count."""
    print(f"{'Section':<90} {'Chars':>10}")
    print("-" * 102)
    for name, body in sections.items():
        print(f"{name[:88]:<90} {len(body):>10,}")
    print("-" * 102)
    print(
        f"Total sections: {len(sections)}   "
        f"Total chars: {sum(len(b) for b in sections.values()):,}"
    )


if __name__ == "__main__":
    import sys

    path = sys.argv[1] if len(sys.argv) > 1 else "data/raw/aapl_10k_2025.html"
    secs = parse_10k_sections(path)
    summarize_sections(secs)

    risk_key = next((k for k in secs if k.startswith("Item 1A")), None)
    if risk_key:
        print(f"\n--- Preview of '{risk_key}' ---\n")
        print(secs[risk_key][:500])
        print("...")
