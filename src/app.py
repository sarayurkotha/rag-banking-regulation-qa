"""
A local UI on top of rag.py - not deployed anywhere, just a nicer way to run
and demo the system than the command line. Run with:
    streamlit run app.py
"""

import streamlit as st

from rag import GENERATION_MODEL, EMBEDDING_MODEL, RegulationRAG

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
PAPER = "#f8fbf9"
INK = "#102428"
MUTED = "#5a6c70"

st.set_page_config(page_title="Banking Regulation Q&A", page_icon="\U0001F4D8", layout="wide")

# Same typeface as the rest of the portfolio (sarayurkotha.github.io) - Inter,
# via Google Fonts - so this demo reads as part of the same body of work
# rather than a one-off tool with a different visual identity.
st.markdown(
    f"""<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

    html, body, [class*="css"] {{ font-family: 'Inter', system-ui, sans-serif; }}
    .stApp {{ background-color: {PAPER}; }}
    .block-container {{ padding-top: 1.5rem; max-width: 1220px; }}

    h1, h2, h3, h4 {{ font-family: 'Inter', system-ui, sans-serif; letter-spacing: -0.01em; }}

    .hero {{
        background: linear-gradient(120deg, {TEAL_DARK} 0%, {TEAL} 100%);
        color: white; border-radius: 14px; padding: 32px 36px; margin-bottom: 26px;
        box-shadow: 0 20px 50px rgba(5, 54, 61, 0.25);
    }}
    .hero h1 {{ margin: 0 0 8px 0 !important; font-size: 2.2rem !important; font-weight: 800 !important; color: white !important; }}
    .hero p {{ margin: 0 !important; opacity: 0.92; font-size: 1.04rem !important; color: white !important; max-width: 780px; }}

    .panel {{
        background: white; border: 1px solid rgba(5,54,61,0.08); border-radius: 12px;
        padding: 20px 22px; margin-bottom: 16px; box-shadow: 0 10px 30px rgba(5,54,61,0.06);
    }}
    .panel h4 {{ margin-top: 0; margin-bottom: 12px; color: {TEAL_DARK}; font-size: 1.05rem; }}
    .panel p {{ color: {MUTED}; font-size: 0.92rem; line-height: 1.55; }}
    .panel code {{ background: rgba(8,124,127,0.08); color: {TEAL_DARK}; padding: 1px 6px; border-radius: 5px; font-size: 0.85em; }}

    .tag {{
        display: inline-block; background: rgba(8,124,127,0.1); color: {TEAL};
        padding: 4px 12px; border-radius: 999px; font-size: 0.74rem; font-weight: 700;
        text-transform: uppercase; letter-spacing: 0.02em; margin: 3px 5px 0 0;
    }}

    section[data-testid="stTextInput"] input {{
        border-radius: 10px !important; border: 1.5px solid rgba(5,54,61,0.15) !important;
        padding: 12px 14px !important; font-size: 0.98rem !important;
    }}
    section[data-testid="stTextInput"] input:focus {{
        border-color: {TEAL} !important; box-shadow: 0 0 0 3px rgba(8,124,127,0.15) !important;
    }}

    div[data-testid="stButton"] button {{
        border-radius: 10px !important; border: 1.5px solid rgba(5,54,61,0.15) !important;
        background: white !important; color: {INK} !important; font-weight: 600 !important;
        transition: all 0.15s ease; padding: 10px 14px !important;
    }}
    div[data-testid="stButton"] button:hover {{
        border-color: {TEAL} !important; color: {TEAL_DARK} !important;
        background: rgba(8,124,127,0.06) !important;
    }}

    .stAlert {{ border-radius: 10px !important; font-size: 0.98rem !important; }}

    div[data-testid="stMetric"] {{
        background: rgba(8,124,127,0.06); border-radius: 10px; padding: 10px 14px;
    }}
    div[data-testid="stMetricLabel"] {{ color: {MUTED} !important; }}
    div[data-testid="stMetricValue"] {{ color: {TEAL_DARK} !important; }}

    details {{ border-radius: 10px !important; border: 1px solid rgba(5,54,61,0.1) !important; }}
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def load_rag() -> RegulationRAG:
    return RegulationRAG()


if "query_count" not in st.session_state:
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

# Run the query (if any) BEFORE the left panel draws, so its session stats
# reflect this run, not the previous one.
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
        answer_text, retrieved = rag.answer(question)
    st.session_state.query_count += 1
    result = (answer_text, retrieved)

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
    st.metric("Queries this session", st.session_state.query_count)

with main_col:
    # Prompt and Answer windows are always visible, not just after a question
    # is submitted - an empty state is shown until then, so the layout never
    # jumps around and it's always clear where the response will appear.
    st.markdown("### Answer")
    if result:
        answer_text, retrieved = result
        if "don't cover this" in answer_text.lower():
            st.warning(answer_text)
        else:
            st.success(answer_text)
    else:
        st.info(
            "Type a question above, or click an example. The answer will use "
            "only the actual regulation text shown below, with the exact "
            "regulation cited - or it'll tell you plainly if the answer "
            "isn't covered, instead of guessing."
        )

    st.markdown("### Retrieved chunks")
    st.caption("What the model was allowed to use - nothing else.")
    if result:
        _, retrieved = result
        for row in retrieved.itertuples():
            with st.expander(f"{row.citation}  (similarity {row.similarity:.3f})"):
                st.text(row.text)
    else:
        st.caption("The regulation extracts retrieved for your question will be listed here.")
