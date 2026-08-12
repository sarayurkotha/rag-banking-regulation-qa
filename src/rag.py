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

from pathlib import Path

import numpy as np
import pandas as pd
from dotenv import load_dotenv
from google import genai

load_dotenv()

EMBEDDING_MODEL = "gemini-embedding-001"
GENERATION_MODEL = "gemini-3.5-flash-lite"
DATA_DIR = Path(__file__).resolve().parent.parent / "data"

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


def _cosine_similarity(query_vec: np.ndarray, chunk_vecs: np.ndarray) -> np.ndarray:
    query_norm = query_vec / np.linalg.norm(query_vec)
    chunk_norms = chunk_vecs / np.linalg.norm(chunk_vecs, axis=1, keepdims=True)
    return chunk_norms @ query_norm


class RegulationRAG:
    def __init__(self):
        self.client = genai.Client()
        self.chunks = pd.read_csv(DATA_DIR / "chunks.csv")
        self.embeddings = np.load(DATA_DIR / "embeddings.npy")

    def embed_query(self, question: str) -> np.ndarray:
        response = self.client.models.embed_content(model=EMBEDDING_MODEL, contents=question)
        return np.array(response.embeddings[0].values, dtype=np.float32)

    def retrieve(self, question: str, k: int = 5) -> pd.DataFrame:
        query_vec = self.embed_query(question)
        scores = _cosine_similarity(query_vec, self.embeddings)
        top_idx = np.argsort(scores)[::-1][:k]
        results = self.chunks.iloc[top_idx].copy()
        results["similarity"] = scores[top_idx]
        return results.reset_index(drop=True)

    def answer(self, question: str, k: int = 5) -> tuple[str, pd.DataFrame]:
        retrieved = self.retrieve(question, k=k)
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
        return response.text or "", retrieved


if __name__ == "__main__":
    import sys

    rag = RegulationRAG()
    question = " ".join(sys.argv[1:]) or "What must a firm do before appointing a money service business agent?"
    answer_text, sources = rag.answer(question)
    print(f"Q: {question}\n")
    print(f"A: {answer_text}\n")
    print("Retrieved:")
    for row in sources.itertuples():
        print(f"  {row.citation}  (similarity {row.similarity:.3f})")
