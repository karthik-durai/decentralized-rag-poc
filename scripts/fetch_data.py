#!/usr/bin/env python3
"""Download Wikipedia articles and distribute them across node data directories.

Usage:
    python scripts/fetch_data.py

Each node gets a different topic domain, enabling cross-node queries.
"""

import json
import os
import time
import urllib.parse
import urllib.request
from pathlib import Path

BASE = Path(__file__).parent.parent / "data"

NODE_ARTICLES: dict[str, list[str]] = {
    "node_a": [
        "DNA", "Cell_(biology)", "Genetics", "Evolution", "Cancer",
        "Immune_system", "Neuroscience", "CRISPR", "Vaccine", "Protein",
    ],
    "node_b": [
        "World_War_II", "Renaissance", "Industrial_Revolution", "Ancient_Rome",
        "Silk_Road", "Byzantine_Empire", "French_Revolution", "Black_Death",
        "Amazon_River", "Climate_change",
    ],
    "node_c": [
        "Artificial_intelligence", "Machine_learning", "Internet",
        "Quantum_computing", "Deep_learning", "Neural_network",
        "Blockchain", "Linux", "Python_(programming_language)", "Cryptography",
    ],
}

API = "https://en.wikipedia.org/w/api.php"
PARAMS = "action=query&prop=extracts&explaintext=true&format=json&titles={}"


def fetch_article(title: str) -> str | None:
    url = f"{API}?{PARAMS.format(urllib.parse.quote(title))}"
    req = urllib.request.Request(url, headers={"User-Agent": "decentralized-rag-poc/1.0"})
    try:
        with urllib.request.urlopen(req, timeout=15) as r:
            data = json.loads(r.read())
        pages = data["query"]["pages"]
        page = next(iter(pages.values()))
        text = page.get("extract", "").strip()
        return text if len(text) > 200 else None
    except Exception as e:
        print(f"  error fetching {title}: {e}")
        return None


def main() -> None:
    for node_id, articles in NODE_ARTICLES.items():
        out_dir = BASE / node_id
        out_dir.mkdir(parents=True, exist_ok=True)
        print(f"\n[{node_id}]")
        for title in articles:
            out_path = out_dir / f"{title}.txt"
            if out_path.exists():
                print(f"  {title} — already exists, skipping")
                continue
            print(f"  fetching {title}...", end=" ", flush=True)
            text = fetch_article(title)
            if text:
                out_path.write_text(text, encoding="utf-8")
                print(f"{len(text):,} chars")
            else:
                print("skipped (empty or error)")
            time.sleep(1.5)  # polite rate limit

    print("\nDone. Run: docker compose up")


if __name__ == "__main__":
    main()
