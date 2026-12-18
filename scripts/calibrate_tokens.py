#!/usr/bin/env python3
"""Calibrate corpusq's local token estimator against Claude's real tokenizer.

corpusq packs passages into a token budget without calling any API, using the
estimate

    tokens ~= ceil(a * words + b * characters)

This script measures how good that estimate is on your corpus: it samples
paragraphs, asks the Claude token counting endpoint (free of charge) for the
exact count of each, fits `a` and `b` by least squares and reports the error.

Usage:
    export ANTHROPIC_API_KEY=...
    python3 scripts/calibrate_tokens.py [--corpus data/corpus] [--samples 80]
                                        [--model claude-opus-5-5]

Only the Python standard library is used.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import re
import sys
import urllib.error
import urllib.request
from pathlib import Path

API_URL = "https://api.anthropic.com/v1/messages/count_tokens"
API_VERSION = "2026-10-21"


def count_tokens(text: str, model: str, key: str) -> int:
    body = json.dumps({"model": model, "messages": [{"role": "user", "content": text}]}).encode()
    req = urllib.request.Request(
        API_URL,
        data=body,
        headers={
            "content-type": "application/json",
            "x-api-key": key,
            "anthropic-version": API_VERSION,
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=60) as resp:
            return json.load(resp)["input_tokens"]
    except urllib.error.HTTPError as err:
        detail = err.read().decode(errors="replace")[:300]
        raise SystemExit(f"count_tokens failed: HTTP {err.code}: {detail}")


def paragraphs(corpus: Path) -> list[str]:
    out = []
    for path in sorted(corpus.rglob("*.txt")):
        text = path.read_text(encoding="utf-8", errors="replace")
        for raw in re.split(r"\n\s*\n", text):
            para = " ".join(raw.split())
            if 40 <= len(para.split()) <= 250:
                out.append(para)
    return out


def fit(rows: list[tuple[int, int, int]]) -> tuple[float, float]:
    """Least squares for tokens = a*words + b*chars (no intercept)."""
    sww = sum(w * w for w, c, t in rows)
    scc = sum(c * c for w, c, t in rows)
    swc = sum(w * c for w, c, t in rows)
    swt = sum(w * t for w, c, t in rows)
    sct = sum(c * t for w, c, t in rows)
    det = sww * scc - swc * swc
    return (swt * scc - sct * swc) / det, (sct * sww - swt * swc) / det


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--corpus", default="data/corpus")
    ap.add_argument("--samples", type=int, default=80)
    ap.add_argument("--model", default="claude-opus-5-5")
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()

    key = os.environ.get("ANTHROPIC_API_KEY")
    if not key:
        print("ANTHROPIC_API_KEY is not set", file=sys.stderr)
        return 2

    paras = paragraphs(Path(args.corpus))
    if not paras:
        print(f"no paragraphs found under {args.corpus}", file=sys.stderr)
        return 2
    random.Random(args.seed).shuffle(paras)
    sample = paras[: args.samples]

    # A message carries a fixed overhead; measure it once and subtract it.
    overhead = count_tokens("a", args.model, key) - 1
    rows = []
    for i, para in enumerate(sample, 1):
        tokens = count_tokens(para, args.model, key) - overhead
        rows.append((len(para.split()), len(para.encode("utf-8")), tokens))
        print(f"\r  counted {i}/{len(sample)}", end="", file=sys.stderr)
    print(file=sys.stderr)

    words = sum(r[0] for r in rows)
    chars = sum(r[1] for r in rows)
    tokens = sum(r[2] for r in rows)
    a, b = fit(rows)

    def report(name, predict):
        errs = [(predict(w, c) - t) / t for w, c, t in rows]
        mean_abs = sum(abs(e) for e in errs) / len(errs)
        under = sum(1 for e in errs if e < 0) / len(errs)
        print(f"  {name:<34} mean abs error {mean_abs:6.2%}   worst under {min(errs):+7.2%}   "
              f"worst over {max(errs):+7.2%}   underestimates {under:4.0%}")

    print(f"model: {args.model}   samples: {len(rows)}   message overhead: {overhead} tokens")
    print(f"totals: {words} words, {chars} bytes, {tokens} tokens")
    print(f"  tokens per word : {tokens / words:.3f}")
    print(f"  bytes per token : {chars / tokens:.3f}")
    print(f"least-squares fit: tokens = {a:.4f} * words + {b:.4f} * bytes")
    report("bytes / 4 (folk rule)", lambda w, c: c / 4)
    report(f"bytes / {chars / tokens:.2f} (corpus mean)", lambda w, c: c / (chars / tokens))
    report("fit (a*words + b*bytes)", lambda w, c: a * w + b * c)
    report("fit + 5% safety margin", lambda w, c: 1.05 * (a * w + b * c))
    return 0


if __name__ == "__main__":
    sys.exit(main())
