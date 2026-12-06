"""Index the sample corpus through the API (idempotent: skips files that are already indexed).
Usage: python scripts/seed.py            (env: RAG_API_URL, SEED_DIR)"""
import os
import sys
import time
from pathlib import Path

import requests

API = os.getenv("RAG_API_URL", "http://localhost:8000").rstrip("/")
DOCS = Path(os.getenv("SEED_DIR", "docs"))
EXT = {".md", ".markdown", ".txt", ".html", ".htm", ".pdf"}


def wait_for_api(timeout: int = 900) -> None:
    end = time.time() + timeout
    while time.time() < end:
        try:
            if requests.get(f"{API}/health", timeout=5).ok:
                return
        except requests.RequestException:
            pass
        time.sleep(3)
    sys.exit(f"API at {API} did not become healthy in {timeout}s")


def main() -> None:
    wait_for_api()
    have = {d["source"] for d in requests.get(f"{API}/v1/documents", timeout=30).json()}
    files = [p for p in sorted(DOCS.rglob("*")) if p.is_file() and p.suffix.lower() in EXT]
    if not files:
        sys.exit(f"No documents found in {DOCS}")
    for p in files:
        if p.name in have:
            print(f"skip   {p.name} (already indexed)")
            continue
        with p.open("rb") as f:
            r = requests.post(f"{API}/v1/ingest", files={"file": (p.name, f)}, timeout=600)
        if r.ok:
            j = r.json()
            print(f"ingest {p.name}: {j['n_inserted']} chunks, {j['n_duplicates']} duplicates skipped")
        else:
            print(f"FAILED {p.name}: {r.status_code} {r.text[:200]}")
    print("seed done")


if __name__ == "__main__":
    main()
