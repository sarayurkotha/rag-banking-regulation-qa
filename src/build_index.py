"""
Embeds every chunk from chunking.py and saves the result as the "index" this
RAG system retrieves from:
  - data/chunks.csv       - one row per chunk: id, regulation, paragraph, text, citation
  - data/embeddings.npy   - one 3072-dim vector per chunk, same row order as chunks.csv

No vector database - the whole index is small enough (well under 200 chunks)
that a plain numpy array searched with cosine similarity is simpler, faster
to explain, and just as fast in practice. See retrieve.py for the search side.

Embeds in batches of BATCH_SIZE per API call rather than one call per chunk -
same free-tier-quota lesson learned in the prompt-engineering-study-finance
project: fewer, larger calls beat many small ones against a per-minute limit.
"""

import csv
import time
from pathlib import Path

import numpy as np
from dotenv import load_dotenv
from google import genai
from google.genai.errors import ClientError

from chunking import chunk_regulations, citation

load_dotenv()

EMBEDDING_MODEL = "gemini-embedding-001"
BATCH_SIZE = 20
MAX_RETRIES = 4
SOURCE_PATH = Path(__file__).resolve().parent.parent / "data" / "source_regulations.txt"
CHUNKS_PATH = Path(__file__).resolve().parent.parent / "data" / "chunks.csv"
EMBEDDINGS_PATH = Path(__file__).resolve().parent.parent / "data" / "embeddings.npy"


def embed_batch(client: genai.Client, texts: list[str]) -> list[list[float]]:
    for attempt in range(MAX_RETRIES):
        try:
            response = client.models.embed_content(model=EMBEDDING_MODEL, contents=texts)
            return [e.values for e in response.embeddings]
        except ClientError as exc:
            if "RESOURCE_EXHAUSTED" in str(exc) and attempt < MAX_RETRIES - 1:
                backoff = 20 * (attempt + 1)
                print(f"  rate limited, retrying in {backoff}s...")
                time.sleep(backoff)
                continue
            raise
    raise RuntimeError("unreachable")


def main() -> None:
    client = genai.Client()
    source_text = SOURCE_PATH.read_text(encoding="utf-8")
    chunks = chunk_regulations(source_text)
    print(f"{len(chunks)} chunks to embed")

    all_embeddings: list[list[float]] = []
    with CHUNKS_PATH.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["chunk_id", "regulation_number", "regulation_title", "paragraph_number", "citation", "text"])
        for i in range(0, len(chunks), BATCH_SIZE):
            batch = chunks[i : i + BATCH_SIZE]
            embeddings = embed_batch(client, [c.text for c in batch])
            all_embeddings.extend(embeddings)
            for c in batch:
                writer.writerow([c.chunk_id, c.regulation_number, c.regulation_title, c.paragraph_number or "", citation(c), c.text])
            print(f"  embedded {min(i + BATCH_SIZE, len(chunks))}/{len(chunks)}")
            if i + BATCH_SIZE < len(chunks):
                time.sleep(2)

    np.save(EMBEDDINGS_PATH, np.array(all_embeddings, dtype=np.float32))
    print(f"\nWrote {len(chunks)} chunks to {CHUNKS_PATH} and embeddings to {EMBEDDINGS_PATH}")


if __name__ == "__main__":
    main()
