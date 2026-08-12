"""
Runs every question in data/eval_questions.csv through the RAG system 3 times
each and scores three things:

  - retrieval_hit:    for answerable questions, did the expected regulation
                       actually show up in the top-5 retrieved chunks? (tests
                       the retrieval half of RAG on its own, independent of
                       what the LLM does with it)
  - answer_correct:   for answerable questions, does the generated answer
                       cite the expected regulation? For out-of-scope
                       questions, did the system correctly refuse instead of
                       making something up? (tests the generation half)
  - consistency:      fraction of the 3 repeated runs that gave the same
                       correct/incorrect verdict - low temperature (see
                       rag.py) should make this close to 1.0

Saves results/eval_results.csv (per-run detail) and results/eval_summary.csv
(per-question aggregate), plus outputs/retrieval_vs_answer_accuracy.png.
"""

import re
import time
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from google.genai.errors import ClientError

from rag import RegulationRAG

N_RUNS = 3
SECONDS_BETWEEN_CALLS = 5  # generation free tier: 15 requests/minute -> 4s minimum, +1s buffer
MAX_RETRIES = 4
DATA_DIR = Path(__file__).resolve().parent.parent / "data"
RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"
OUTPUTS_DIR = Path(__file__).resolve().parent.parent / "outputs"

TEAL = "#087c7f"
CORAL = "#ff6f61"
TEAL_DARK = "#05363d"

REFUSAL_PHRASE = "don't cover this"


def _answer_with_retry(rag: RegulationRAG, question: str, k: int = 5):
    for attempt in range(MAX_RETRIES):
        try:
            return rag.answer(question, k=k)
        except ClientError as exc:
            if "RESOURCE_EXHAUSTED" in str(exc) and attempt < MAX_RETRIES - 1:
                backoff = 20 * (attempt + 1)
                print(f"    rate limited, retrying in {backoff}s...")
                time.sleep(backoff)
                continue
            raise
    raise RuntimeError("unreachable")


def run_evaluation(rag: RegulationRAG, questions: pd.DataFrame, out_path: Path) -> pd.DataFrame:
    rows = []
    total = len(questions) * N_RUNS
    done = 0
    for q in questions.itertuples():
        in_scope = bool(q.in_scope)
        # expected_regulation loads as float64 (column has NaN for out-of-scope
        # rows), so a plain str() would give "18.0" - go through int() first.
        expected_reg = str(int(q.expected_regulation)) if in_scope else None

        for run_index in range(N_RUNS):
            answer_text, retrieved, _cost = _answer_with_retry(rag, q.question, k=5)
            retrieved_regs = set(retrieved["regulation_number"].astype(str))

            if in_scope:
                retrieval_hit = expected_reg in retrieved_regs
                answer_correct = bool(re.search(rf"Regulation {expected_reg}\b", answer_text))
            else:
                retrieval_hit = None  # not meaningful for out-of-scope questions
                answer_correct = REFUSAL_PHRASE in answer_text.lower() or "don't cover" in answer_text.lower()

            rows.append(
                {
                    "question": q.question,
                    "in_scope": in_scope,
                    "expected_regulation": expected_reg,
                    "run_index": run_index,
                    "retrieval_hit": retrieval_hit,
                    "answer_correct": answer_correct,
                    "answer_text": answer_text,
                    "retrieved_regulations": ",".join(sorted(retrieved_regs, key=int)),
                }
            )
            done += 1
            print(f"[{done}/{total}] {'in-scope' if in_scope else 'out-of-scope':13} "
                  f"run {run_index + 1}/{N_RUNS}: {'correct' if answer_correct else 'WRONG'}  "
                  f"- {q.question[:60]}")

            # Write incrementally so a crash partway through doesn't lose progress.
            pd.DataFrame(rows).to_csv(out_path, index=False)
            if done < total:
                time.sleep(SECONDS_BETWEEN_CALLS)

    return pd.DataFrame(rows)


def summarise(results: pd.DataFrame) -> pd.DataFrame:
    summary_rows = []
    for question, group in results.groupby("question", sort=False):
        in_scope = group["in_scope"].iloc[0]
        retrieval_hit_rate = group["retrieval_hit"].mean() if in_scope else None
        answer_correct_rate = group["answer_correct"].mean()
        consistency = max(
            group["answer_correct"].sum(), (~group["answer_correct"]).sum()
        ) / len(group)
        summary_rows.append(
            {
                "question": question,
                "in_scope": in_scope,
                "expected_regulation": group["expected_regulation"].iloc[0],
                "retrieval_hit_rate": retrieval_hit_rate,
                "answer_correct_rate": round(answer_correct_rate, 3),
                "consistency": round(consistency, 3),
            }
        )
    return pd.DataFrame(summary_rows)


def plot_accuracy(summary: pd.DataFrame) -> None:
    in_scope = summary[summary["in_scope"]]
    out_scope = summary[~summary["in_scope"]]

    fig, axes = plt.subplots(1, 2, figsize=(15, 6.5))

    axes[0].barh(
        [q[:45] for q in in_scope["question"]],
        in_scope["retrieval_hit_rate"],
        color=TEAL,
        label="Retrieval hit rate",
    )
    axes[0].set_xlim(0, 1)
    axes[0].set_title("Retrieval accuracy - answerable questions")
    axes[0].set_xlabel("Fraction of runs where the correct regulation was retrieved")

    all_q = summary["question"]
    colors = [TEAL if s else CORAL for s in summary["in_scope"]]
    axes[1].barh([q[:45] for q in all_q], summary["answer_correct_rate"], color=colors)
    axes[1].set_xlim(0, 1)
    axes[1].set_title("Answer accuracy\n(teal = should answer, coral = should refuse)", fontsize=11)
    axes[1].set_xlabel("Fraction of runs with a correct answer/refusal")

    fig.tight_layout()
    fig.savefig(OUTPUTS_DIR / "retrieval_vs_answer_accuracy.png", dpi=150)
    plt.close(fig)


def main() -> None:
    OUTPUTS_DIR.mkdir(exist_ok=True)
    RESULTS_DIR.mkdir(exist_ok=True)

    questions = pd.read_csv(DATA_DIR / "eval_questions.csv")
    rag = RegulationRAG()
    results = run_evaluation(rag, questions, RESULTS_DIR / "eval_results.csv")

    summary = summarise(results)
    summary.to_csv(RESULTS_DIR / "eval_summary.csv", index=False)
    plot_accuracy(summary)

    in_scope_summary = summary[summary["in_scope"]]
    out_scope_summary = summary[~summary["in_scope"]]
    print(f"\nAnswerable questions: retrieval hit rate = {in_scope_summary['retrieval_hit_rate'].mean():.2%}, "
          f"answer accuracy = {in_scope_summary['answer_correct_rate'].mean():.2%}")
    print(f"Out-of-scope questions: correct refusal rate = {out_scope_summary['answer_correct_rate'].mean():.2%}")
    print(f"Overall consistency across {N_RUNS} repeated runs: {summary['consistency'].mean():.2%}")


if __name__ == "__main__":
    main()
