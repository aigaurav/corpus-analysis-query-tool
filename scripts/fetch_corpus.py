#!/usr/bin/env python3
"""Download public-domain books from Project Gutenberg into data/corpus/.

Each book is saved as one UTF-8 text file with a small header that the
indexer understands:

    Title: Indian Home Rule
    Author: Mahatma Gandhi
    Source: https://www.gutenberg.org/ebooks/40461

    <body text, Project Gutenberg licence boilerplate removed>

Usage:
    python3 scripts/fetch_corpus.py                 # the default Gandhi corpus
    python3 scripts/fetch_corpus.py 1342 84 2701    # any Gutenberg ebook ids
    python3 scripts/fetch_corpus.py --out my_corpus 1342

Only the Python standard library is used.
"""
from __future__ import annotations

import argparse
import re
import sys
import time
import urllib.request
from pathlib import Path

# The default corpus mirrors the one the tool was first written for: the
# writings of M. K. Gandhi, plus two contemporary books about him.
DEFAULT_BOOKS = [40461, 10366, 24461, 40373, 41954, 61575, 52903]

USER_AGENT = "corpus-analysis-query-tool/1.0 (corpus fetch script)"
START_RE = re.compile(r"^\*\*\* ?START OF (THE|THIS) PROJECT GUTENBERG EBOOK.*$", re.M)
END_RE = re.compile(r"^\*\*\* ?END OF (THE|THIS) PROJECT GUTENBERG EBOOK.*$", re.M)


# Project Gutenberg asks automated downloads to use its mirror rather than the
# main site, which also answers 503 when busy. Try the mirror first.
SOURCES = [
    "https://gutenberg.pglaf.org/cache/epub/{id}/pg{id}.txt",
    "https://www.gutenberg.org/cache/epub/{id}/pg{id}.txt",
]


def fetch(book_id: int) -> str:
    last_error: Exception | None = None
    for attempt in range(3):
        for template in SOURCES:
            req = urllib.request.Request(template.format(id=book_id), headers={"User-Agent": USER_AGENT})
            try:
                with urllib.request.urlopen(req, timeout=60) as resp:
                    return resp.read().decode("utf-8-sig", errors="replace")
            except Exception as exc:  # network errors, 404s, 503s
                last_error = exc
        time.sleep(2 * (attempt + 1))
    raise RuntimeError(last_error)


def header_field(raw: str, name: str) -> str:
    m = re.search(rf"^{name}:[ \t]*(.+)$", raw, re.M)
    return m.group(1).strip() if m else ""


def strip_boilerplate(raw: str) -> str:
    start = START_RE.search(raw)
    end = END_RE.search(raw)
    body = raw[start.end() if start else 0 : end.start() if end else len(raw)]
    body = body.replace("\r\n", "\n").replace("\r", "\n")
    # Drop the transcriber credit line that often follows the start marker.
    body = re.sub(r"\A\s*(Produced by|E-text prepared by)[^\n]*(\n[^\n]+)*\n", "\n", body)
    # Older ebooks repeat "End of Project Gutenberg's ..." just above the end marker.
    body = body.rstrip()
    tail = re.search(r"^End of (the )?Project Gutenberg.*\Z", body[-600:], re.M | re.S | re.I)
    if tail:
        body = body[: len(body) - 600 + tail.start()] if len(body) > 600 else body[: tail.start()]
    return body.strip() + "\n"


def slugify(title: str, author: str) -> str:
    def slug(text: str) -> str:
        return re.sub(r"[^a-z0-9]+", "-", text.lower().replace("'", "")).strip("-")

    # "Mahatma Gandhi: The Man Who ..." -> "mahatma-gandhi"; add the author's
    # surname so two books with the same short title cannot collide.
    name = slug(title.split(":")[0])[:50] or "book"
    surname = slug(author.split(",")[0].split()[-1]) if author.strip() else ""
    return f"{name}--{surname}" if surname else name


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("ids", nargs="*", type=int, help="Project Gutenberg ebook ids")
    ap.add_argument("--out", default="data/corpus", help="output directory (default: data/corpus)")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    ids = args.ids or DEFAULT_BOOKS

    failures = 0
    for i, book_id in enumerate(ids):
        try:
            raw = fetch(book_id)
        except Exception as exc:
            print(f"  [fail] {book_id}: {exc}", file=sys.stderr)
            failures += 1
            continue
        title = header_field(raw, "Title") or f"Gutenberg {book_id}"
        author = header_field(raw, "Author") or "Unknown"
        language = header_field(raw, "Language")
        body = strip_boilerplate(raw)
        path = out / f"{slugify(title, author)}.txt"
        path.write_text(
            f"Title: {title}\nAuthor: {author}\n"
            f"Source: https://www.gutenberg.org/ebooks/{book_id}\n\n{body}",
            encoding="utf-8",
        )
        print(f"  [ok]   {book_id}: {title} ({author}, {language}) -> {path} [{len(body) // 1024} KB]")
        if i + 1 < len(ids):
            time.sleep(1)  # be polite to gutenberg.org
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
