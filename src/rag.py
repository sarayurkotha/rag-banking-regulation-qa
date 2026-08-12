"""
The actual RAG system: retrieve the most relevant regulation chunks for a
question, then ask the model to answer using ONLY those chunks - never its
general training knowledge - and cite which regulation each part of the
answer comes from.

Retrieval is plain cosine similarity over the numpy array built by
build_index.py - no vector database. For ~119 chunks this is instant and
completely transparent: embed the question, compare it against every chunk
embedding, return the closest ones.
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from dotenv import load_dotenv
from google import genai

load_dotenv()

EMBEDDING_MODEL = "gemini-embedding-001"
GENERATION_MODEL = "gemini-3.5-flash-lite"
DATA_DIR = Path(__file__).resolve().parent.parent / "data"

# Official paid-tier pricing, per 1M tokens, checked against
# https://ai.google.dev/gemini-api/docs/pricing (August 2026). This project
# runs on the free tier - these prices are shown for reference only, so you
# can see what a query would cost a business actually paying for the API.
PRICE_PER_1M_TOKENS = {
    "gemini-embedding-001": {"input": 0.15, "output": 0.0},
    "gemini-3.5-flash-lite": {"input": 0.30, "output": 2.50},
}

SYSTEM_INSTRUCTION = """\
You answer questions about UK money laundering regulations using ONLY the
regulation extracts provided below. You are not allowed to use any other
knowledge, even if you know the answer from elsewhere.

Rules:
- If the extracts answer the question, give the answer and cite the exact
  regulation(s) it came from, e.g. "(Regulation 18(2))".
- If the extracts do not contain enough information to answer, say exactly:
  "The provided regulation extracts don't cover this." Do not guess or fill
  gaps with general knowledge.
- Keep the answer to 2-4 sentences plus citations.
"""


@dataclass
class CostBreakdown:
    embedding_tokens: int
    generation_input_tokens: int
    generation_output_tokens: int

    @property
    def embedding_cost_usd(self) -> float:
        return self.embedding_tokens / 1_000_000 * PRICE_PER_1M_TOKENS[EMBEDDING_MODEL]["input"]

    @property
    def generation_cost_usd(self) -> float:
        prices = PRICE_PER_1M_TOKENS[GENERATION_MODEL]
        return (
            self.generation_input_tokens / 1_000_000 * prices["input"]
            + self.generation_output_tokens / 1_000_000 * prices["output"]
        )

    @property
    def total_cost_usd(self) -> float:
        return self.embedding_cost_usd + self.generation_cost_usd


def _cosine_similarity(query_vec: np.ndarray, chunk_vecs: np.ndarray) -> np.ndarray:
    query_norm = query_vec / np.linalg.norm(query_vec)
    chunk_norms = chunk_vecs / np.linalg.norm(chunk_vecs, axis=1, keepdims=True)
    return chunk_norms @ query_norm


class RegulationRAG:
    def __init__(self):
        self.client = genai.Client()
        self.chunks = pd.read_csv(DATA_DIR / "chunks.csv")
        self.embeddings = np.load(DATA_DIR / "embeddings.npy")

    def embed_query(self, question: str) -> tuple[np.ndarray, int]:
        response = self.client.models.embed_content(model=EMBEDDING_MODEL, contents=question)
        vec = np.array(response.embeddings[0].values, dtype=np.float32)
        # The embeddings endpoint doesn't return usage_metadata the way
        # generate_content does - approximate at ~4 chars/token, which is
        # accurate enough for a cost estimate rather than a bill.
        token_estimate = max(1, len(question) // 4)
        return vec, token_estimate

    def retrieve(self, question: str, k: int = 5) -> tuple[pd.DataFrame, int]:
        query_vec, embed_tokens = self.embed_query(question)
        scores = _cosine_similarity(query_vec, self.embeddings)
        top_idx = np.argsort(scores)[::-1][:k]
        results = self.chunks.iloc[top_idx].copy()
        results["similarity"] = scores[top_idx]
        return results.reset_index(drop=True), embed_tokens

    def answer(self, question: str, k: int = 5) -> tuple[str, pd.DataFrame, CostBreakdown]:
        retrieved, embed_tokens = self.retrieve(question, k=k)
        context = "\n\n".join(
            f"[{row.citation}]\n{row.text}" for row in retrieved.itertuples()
        )
        prompt = f"Regulation extracts:\n\n{context}\n\n---\n\nQuestion: {question}"
        response = self.client.models.generate_content(
            model=GENERATION_MODEL,
            contents=prompt,
            # Low temperature deliberately: a regulatory Q&A tool should give
            # the same answer to the same question every time, not vary by
            # sampling luck - reliability matters more than creativity here.
            config=genai.types.GenerateContentConfig(
                system_instruction=SYSTEM_INSTRUCTION, temperature=0.1
            ),
        )
        usage = response.usage_metadata
        cost = CostBreakdown(
            embedding_tokens=embed_tokens,
            generation_input_tokens=usage.prompt_token_count or 0,
            generation_output_tokens=usage.candidates_token_count or 0,
        )
        return response.text or "", retrieved, cost


if __name__ == "__main__":
    import sys

    rag = RegulationRAG()
    question = " ".join(sys.argv[1:]) or "What must a firm do before appointing a money service business agent?"
    answer_text, sources, cost = rag.answer(question)
    print(f"Q: {question}\n")
    print(f"A: {answer_text}\n")
    print("Retrieved:")
    for row in sources.itertuples():
        print(f"  {row.citation}  (similarity {row.similarity:.3f})")
    print(f"\nEstimated cost at paid-tier pricing: ${cost.total_cost_usd:.6f} "
          f"(embedding ${cost.embedding_cost_usd:.6f} + generation ${cost.generation_cost_usd:.6f})")
