"""
A local UI on top of rag.py - not deployed anywhere, just a nicer way to run
and demo the system than the command line. Run with:
    streamlit run app.py

Shows the estimated cost of each query at paid-tier pricing (see
PRICE_PER_1M_TOKENS in rag.py) - this project runs on the free tier, so the
real cost is $0, but showing what a business actually paying for the API
would spend per query is the more useful number to understand.
"""

import streamlit as st

from rag import GENERATION_MODEL, EMBEDDING_MODEL, PRICE_PER_1M_TOKENS, RegulationRAG

EXAMPLE_QUESTIONS = [
    "What risk factors must a relevant person take into account when carrying out a risk assessment?",
    "Who must appoint a central contact point for electronic money issuers and payment service providers?",
    "What must a firm do if it is unable to apply customer due diligence measures to a customer?",
    "What is the maximum prison sentence for insider trading in the UK?",  # deliberately out of scope
]

TEAL = "#087c7f"
TEAL_DARK = "#05363d"
CORAL = "#ff6f61"
LEMON = "#f4c95d"

st.set_page_config(page_title="Banking Regulation Q&A", page_icon="\U0001F4D8", layout="wide")

st.markdown(
    f"""
    <style>
    .stApp {{ background-color: #f8fbf9; }}
    .block-container {{ padding-top: 1.5rem; max-width: 1200px; }}

    .hero {{
        background: linear-gradient(120deg, {TEAL_DARK} 0%, {TEAL} 100%);
        color: white; border-radius: 12px; padding: 28px 32px; margin-bottom: 24px;
    }}
    .hero h1 {{ margin: 0 0 6px 0; font-size: 2.1rem; font-weight: 800; }}
    .hero p {{ margin: 0; opacity: 0.9; font-size: 1.02rem; }}

    .panel {{
        background: white; border: 1px solid rgba(5,54,61,0.08); border-radius: 10px;
        padding: 18px 20px; margin-bottom: 14px;
    }}
    .panel h4 {{ margin-top: 0; color: {TEAL_DARK}; }}
    .tag {{
        display: inline-block; background: rgba(8,124,127,0.1); color: {TEAL};
        padding: 3px 10px; border-radius: 999px; font-size: 0.75rem; font-weight: 700;
        margin: 2px 4px 2px 0;
    }}

    .cost-row {{
        display: flex; justify-content: space-between; align-items: center;
        background-color: {TEAL_DARK}; color: white; border-radius: 8px;
        padding: 10px 18px; margin-top: 14px; font-size: 0.85rem;
        white-space: nowrap; overflow-x: auto; gap: 16px;
    }}
    .cost-row .label {{ flex-shrink: 0; }}
    .cost-row .amount {{ font-size: 1.15rem; font-weight: 800; color: {LEMON}; flex-shrink: 0; }}
    .cost-row .breakdown {{ opacity: 0.75; font-size: 0.78rem; }}
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def load_rag() -> RegulationRAG:
    return RegulationRAG()


if "total_cost" not in st.session_state:
    st.session_state.total_cost = 0.0
    st.session_state.query_count = 0

rag = load_rag()

# Full-width hero banner, spanning the space that will hold both the left
# info panel and the main Q&A area below it.
st.markdown(
    """
    <div class="hero">
      <h1>RAG System for Banking Regulation Q&A</h1>
      <p>Answers questions using only the UK Money Laundering Regulations 2017 - never the model's general knowledge. Ask something out of scope and watch it refuse.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

left_col, main_col = st.columns([1, 2.4], gap="large")

# --- Run the query (if any) BEFORE the left panel draws, so its session ---
# --- stats reflect this run, not the previous one. ------------------------
with main_col:
    st.write("**Try an example:**")
    example_cols = st.columns(2)
    clicked_example = None
    for i, ex in enumerate(EXAMPLE_QUESTIONS):
        label = ex if len(ex) <= 55 else ex[:52] + "..."
        if example_cols[i % 2].button(label, help=ex, use_container_width=True):
            clicked_example = ex

    question = st.text_input(
        "Or ask your own question",
        value=clicked_example or "",
        placeholder="What must a firm do before appointing an agent for a money service business?",
    )

result = None
if question:
    with st.spinner("Retrieving relevant regulations and generating a grounded answer..."):
        answer_text, retrieved, cost = rag.answer(question)
    st.session_state.total_cost += cost.total_cost_usd
    st.session_state.query_count += 1
    result = (answer_text, retrieved, cost)

with left_col:
    st.markdown(
        f"""
        <div class="panel">
          <h4>About this system</h4>
          <p><b>Corpus</b>: 16 regulations, 119 chunks from the UK Money
          Laundering Regulations 2017 (Part 2 Ch.2 + Part 3 Ch.1).</p>
          <p><b>Retrieval</b>: cosine similarity over <code>{EMBEDDING_MODEL}</code>
          embeddings - no vector database, plain numpy.</p>
          <p><b>Generation</b>: <code>{GENERATION_MODEL}</code>, temperature 0.1
          for consistency. Answers ONLY from retrieved text, or refuses.</p>
          <span class="tag">RAG</span><span class="tag">No hallucination</span><span class="tag">Cited sources</span>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown(
        f"""
        <div class="panel">
          <h4>Pricing (paid tier)</h4>
          <p style="font-size:0.85rem; color:#5a6c70;">This demo runs on the
          free tier - actual cost is $0. Prices below are what a business
          paying for the API would be charged.</p>
          <p style="font-size:0.85rem;">
            Embedding: ${PRICE_PER_1M_TOKENS[EMBEDDING_MODEL]['input']:.2f} / 1M tokens<br>
            Generation input: ${PRICE_PER_1M_TOKENS[GENERATION_MODEL]['input']:.2f} / 1M tokens<br>
            Generation output: ${PRICE_PER_1M_TOKENS[GENERATION_MODEL]['output']:.2f} / 1M tokens
          </p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    session_cols = st.columns(2)
    session_cols[0].metric("Queries", st.session_state.query_count)
    session_cols[1].metric("Session cost", f"${st.session_state.total_cost:.5f}")

with main_col:
    # Prompt and Answer windows are always visible, not just after a question
    # is submitted - an empty state is shown until then, so the layout never
    # jumps around and it's always clear where the response will appear.
    st.markdown("### Answer")
    if result:
        answer_text, retrieved, cost = result
        if "don't cover this" in answer_text.lower():
            st.warning(answer_text)
        else:
            st.success(answer_text)

        st.markdown(
            f"""
            <div class="cost-row">
              <span class="label">Est. cost (paid tier)</span>
              <span class="amount">${cost.total_cost_usd:.6f}</span>
              <span class="breakdown">embed ${cost.embedding_cost_usd:.6f} + gen ${cost.generation_cost_usd:.6f}
              &middot; {cost.embedding_tokens}+{cost.generation_input_tokens}+{cost.generation_output_tokens} tokens
              &middot; this demo runs free</span>
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        st.info(
            "Type a question above, or click an example. The answer will use "
            "only the actual regulation text shown below, with the exact "
            "regulation cited - or it'll tell you plainly if the answer "
            "isn't covered, instead of guessing."
        )
        st.markdown(
            """
            <div class="cost-row">
              <span class="label">Est. cost (paid tier)</span>
              <span class="amount">$0.000000</span>
              <span class="breakdown">waiting for a question&hellip;</span>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("### Retrieved chunks")
    st.caption("What the model was allowed to use - nothing else.")
    if result:
        _, retrieved, _ = result
        for row in retrieved.itertuples():
            with st.expander(f"{row.citation}  (similarity {row.similarity:.3f})"):
                st.text(row.text)
    else:
        st.caption("The regulation extracts retrieved for your question will be listed here.")
