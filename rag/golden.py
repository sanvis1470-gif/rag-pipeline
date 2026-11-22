"""The golden Q&A dataset: loading and validation against the real corpus.

Each case is tied to specific sections: `gold_sources` ("file#heading") and `gold_evidence` (exact phrases that a
retrieved chunk must contain). Validation checks every phrase really exists in the corpus, so a typo in the
dataset can never silently lower a retrieval score."""
from __future__ import annotations

import json
import re
from pathlib import Path

from .models import Document

CATEGORIES = ("lookup", "multi_hop", "unanswerable", "ambiguous")
ANSWERABLE = ("lookup", "multi_hop")
MIN_CASES = 50


def norm(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().lower()


def load_golden(path: str | Path) -> list[dict]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def validate_golden(cases: list[dict], docs: list[Document]) -> list[str]:
    """Return a list of problems (empty = dataset is valid)."""
    problems: list[str] = []
    by_name = {d.source: d for d in docs}
    texts = {d.source: norm(d.text) for d in docs}
    seen: set[str] = set()
    if len(cases) < MIN_CASES:
        problems.append(f"only {len(cases)} cases; the spec asks for {MIN_CASES}+")
    present = {c.get("category") for c in cases}
    for cat in CATEGORIES:
        if cat not in present:
            problems.append(f"no cases in category '{cat}'")
    for c in cases:
        cid = c.get("id", "?")
        if cid in seen:
            problems.append(f"{cid}: duplicate id")
        seen.add(cid)
        if c.get("category") not in CATEGORIES:
            problems.append(f"{cid}: unknown category {c.get('category')!r}")
            continue
        if not c.get("question", "").strip():
            problems.append(f"{cid}: empty question")
        cat = c["category"]
        if cat in ANSWERABLE:
            if not c.get("reference_answer", "").strip():
                problems.append(f"{cid}: missing reference_answer")
            if not c.get("gold_sources") or not c.get("gold_evidence"):
                problems.append(f"{cid}: needs gold_sources and gold_evidence")
            for src in c.get("gold_sources", []):
                name, _, heading = src.partition("#")
                doc = by_name.get(name)
                if doc is None:
                    problems.append(f"{cid}: source file {name!r} is not in the corpus")
                elif heading and not any(heading.lower() in s.heading.lower() for s in doc.segments):
                    problems.append(f"{cid}: no section containing {heading!r} in {name}")
            holders = set()
            for phrase in c.get("gold_evidence", []):
                found = [n for n, t in texts.items() if norm(phrase) in t]
                if not found:
                    problems.append(f"{cid}: evidence phrase not found in the corpus: {phrase!r}")
                holders.update(found)
            if cat == "multi_hop":
                if len({s.partition('#')[0] for s in c.get("gold_sources", [])}) < 2:
                    problems.append(f"{cid}: multi_hop needs sources from at least two documents")
                if len(holders) < 2:
                    problems.append(f"{cid}: multi_hop evidence must come from at least two documents")
        elif cat == "ambiguous" and len(c.get("readings", [])) < 1:
            problems.append(f"{cid}: ambiguous cases need `readings`")
    return problems
