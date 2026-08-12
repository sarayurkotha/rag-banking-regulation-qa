# RAG System for Banking Regulation Q&A

A retrieval-augmented generation system that answers questions about UK money
laundering regulations using only the regulation text itself - never the
model's general training knowledge. If a question isn't covered by the
provided documents, it says so instead of guessing.

## Why RAG, and why not just ask the model directly?

Ask an LLM a regulatory question with no context and it will confidently
answer from whatever it happened to absorb during training - which might be
outdated, slightly wrong, or entirely made up, with no way to check. RAG
fixes this by giving the model the actual, current source text at answer
time and instructing it to use nothing else. The trade-off is a small system
to build: turn documents into searchable chunks, retrieve the relevant ones
for each question, then generate an answer grounded in exactly those chunks.

This is deliberately the opposite design choice from the companion project
[prompt-engineering-study-finance](https://github.com/sarayurkotha/prompt-engineering-study-finance),
which held a single short, fixed excerpt constant and varied only the
prompt - there was nothing to retrieve. Here the corpus is large enough
(16 regulations, 119 chunks) that retrieval is the whole point.

## Data source

[The Money Laundering, Terrorist Financing and Transfer of Funds
(Information on the Payer) Regulations 2017](https://www.legislation.gov.uk/uksi/2017/692/made)
(SI 2017/692) - Part 2 Chapter 2 (Risk Assessment and Controls, regulations
16-25) and Part 3 Chapter 1 (Customer Due Diligence, regulations 27-32).

This is UK Crown copyright legislation, published under the Open Government
Licence v3.0, which explicitly permits copying and republishing with
attribution - unlike the FCA Handbook (which is also publicly readable but
copyrighted, so not reproduced here). The raw XML in `data/raw/` was
downloaded directly from legislation.gov.uk's own data endpoint - not
fetched through an AI summarizer - specifically to preserve the exact
original wording. See `src/prepare_data.py` for the parsing.

## Pipeline

```mermaid
flowchart LR
    A["Raw legislation XML\ndata/raw/"] -->|prepare_data.py| B["16 regulations, clean text\ndata/source_regulations.txt"]
    B -->|chunking.py| C["119 chunks\none per numbered paragraph"]
    C -->|build_index.py| D["Embeddings\ndata/embeddings.npy"]
    D -->|rag.py| E["Retrieval + grounded answer\ncosine similarity, then LLM"]
    E -->|evaluate.py| F["results/eval_summary.csv\noutputs/*.png"]
```

## How it works

![How the RAG system answers a question](outputs/rag_pipeline_diagram.png)

1. **Chunk**: each regulation is split at its top-level numbered paragraph
   (e.g. "Regulation 28(3)") - the granularity a compliance officer would
   actually cite, not an arbitrary character count.
2. **Embed**: every chunk gets a 3072-dimension vector via Gemini's
   embedding model, stored in `data/embeddings.npy`.
3. **Retrieve**: a question is embedded the same way, then compared against
   every chunk by cosine similarity. Plain numpy - no vector database. At
   119 chunks this is instant and every step is inspectable.
4. **Generate**: the top-5 retrieved chunks are placed directly in the
   prompt, with an instruction to answer *only* from them and cite the
   regulation, or say the extracts don't cover it if they don't.

**Temperature is set to 0.1, deliberately.** Early testing found the same
question could get a correct, well-cited answer on one run and an
unnecessary refusal on the next, purely from sampling variance at default
temperature - a regulatory Q&A tool needs to give the same answer to the
same question every time, not vary by luck. See `src/rag.py`.

## Try it yourself

`src/app.py` is a small local UI (Streamlit) on top of `rag.py` - not
deployed anywhere, just a nicer way to run the system than the command line.
Same typeface (Inter) and colour palette as the rest of the portfolio, so it
reads as part of the same body of work rather than a one-off tool.

```bash
cd src
streamlit run app.py
```

The prompt and answer areas are always visible, even before you've asked
anything - so the layout never jumps around, and it's always clear where
the response will appear:

![Empty state - prompt and answer windows always visible](outputs/screenshots/app_empty_state.png)

Ask something the regulations cover, and it answers with a citation:

![The app answering a question with a citation](outputs/screenshots/app_answered_question.png)

Ask something out of scope, and it refuses instead of guessing:

![The app correctly refusing an out-of-scope question](outputs/screenshots/app_refusal.png)

## Evaluation

`data/eval_questions.csv` has 14 real test questions: 10 answerable from the
corpus (each with a known-correct regulation number) and 4 deliberately
**out of scope** (insider trading sentencing, mortgage rules, Basel III
capital ratios, GDPR marketing consent - none of which this corpus covers).
Each question runs 3 times through `src/evaluate.py`, scoring:

- **Retrieval hit rate** - did the correct regulation actually show up in
  the top-5 retrieved chunks? (tests retrieval on its own)
- **Answer accuracy** - for answerable questions, does the answer cite the
  right regulation; for out-of-scope questions, did it correctly refuse
  instead of fabricating an answer? (tests generation)
- **Consistency** - how often did repeated runs of the same question agree?

## Results

| Metric | Score |
|--------|-------|
| Retrieval hit rate (10 answerable questions) | **100%** |
| Answer accuracy (10 answerable questions) | 73.3% |
| Correct refusal rate (4 out-of-scope questions) | **100%** |
| Consistency across 3 repeated runs (all 14 questions) | 97.6% |

Full per-question table: `results/eval_summary.csv`. Raw per-run detail
(every answer, every retrieved chunk): `results/eval_results.csv`.

![Retrieval vs answer accuracy](outputs/retrieval_vs_answer_accuracy.png)

**Retrieval is perfect; two answers are worth explaining rather than just
reporting as failures.** 8 of 10 answerable questions scored 100% on both
retrieval and answer accuracy. The other 2 scored 0% on answer accuracy
*despite* retrieval finding the right regulation both times - and both are
the system correctly recognising its own context was incomplete, not a bug:

- *"What must a firm do before using an agent for a money service
  business?"* - the retrieved text (Regulation 19(4)) only references "the
  fit and proper test provided for in regulation 58," and regulation 58
  itself isn't part of this corpus (it's in a different part of the
  legislation I didn't include). The system correctly declined to guess at
  a requirement it couldn't actually see.
- *"Are trustees of debt issues exempt from any customer due diligence
  requirements?"* - Regulation 32 as extracted here ends at paragraph (2),
  which only defines *who* the exception might apply to, not what the
  exception actually *is* - the operative clause is in a later paragraph
  outside this corpus's scope. Same situation: incomplete context,
  correctly flagged rather than filled in with a guess.

Both are gaps in *my corpus scope*, not in the retrieval or generation
logic - and a system that refuses when it should is a much safer failure
mode than one that answers confidently either way. That's the entire
argument for building this as RAG instead of just asking the model
directly.

## Reproducing this project

**1. Clone the repo**

```bash
git clone https://github.com/sarayurkotha/rag-banking-regulation-qa.git
cd rag-banking-regulation-qa
```

**2. Install the dependencies** (a virtual environment is optional but keeps
this separate from other Python projects on your machine)

```bash
python -m venv venv
venv\Scripts\activate        # Windows - on macOS/Linux use: source venv/bin/activate
pip install google-genai python-dotenv pandas numpy matplotlib streamlit
```

**3. Get a free API key** at [aistudio.google.com](https://aistudio.google.com)
(Google account, no credit card, ~2 minutes).

**4. Set up your `.env` file** - in the project root (not inside `src/`),
copy the example file and fill in your own key:

```bash
cp .env.example .env
```

Then open `.env` and replace `your-key-here` with the key from step 3. `.env`
is gitignored - it stays on your machine and is never committed; only
`.env.example` (with a placeholder, not a real key) is checked in.

**5. Run the scripts in order**, from inside `src/`:

```bash
cd src
python prepare_data.py             # -> data/source_regulations.txt (parses data/raw/ XML, no API calls)
python build_index.py              # -> data/chunks.csv + embeddings.npy (~119 embedding calls, ~1 min)
python rag.py "your question"      # -> ask a single question from the command line
python evaluate.py                 # -> results/eval_summary.csv + outputs/*.png (~42 calls, ~4 min)
python build_explainer_diagram.py  # -> outputs/rag_pipeline_diagram.png (no API calls)
streamlit run app.py               # -> opens the local UI at http://localhost:8501
```

`prepare_data.py` and `build_index.py` only need to be run once - after
that, `data/chunks.csv` and `data/embeddings.npy` already exist and every
other script (`rag.py`, `evaluate.py`, `app.py`) just reads them.

## Repository structure

```
README.md
.env                                 (gitignored - you create this yourself)
.env.example                         (checked in - shows the required variable name)
data/
  raw/                                (180KB - small enough to commit, unlike a raw dataset)
    mlr2017_part2_chapter2.xml
    mlr2017_part3_chapter1.xml
  source_regulations.txt
  chunks.csv
  embeddings.npy
  eval_questions.csv
src/
  prepare_data.py
  chunking.py
  build_index.py
  rag.py
  evaluate.py
  build_explainer_diagram.py
  app.py
results/
  eval_results.csv
  eval_summary.csv
outputs/
  rag_pipeline_diagram.png
  retrieval_vs_answer_accuracy.png
  screenshots/
    app_empty_state.png
    app_answered_question.png
    app_refusal.png
notebooks/
  rag_demo.ipynb
```
