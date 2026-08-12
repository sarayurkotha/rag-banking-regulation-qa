<!--
LinkedIn write-up. LinkedIn doesn't render Markdown, so when posting: copy
the text below into the post composer and attach outputs/rag_pipeline_diagram.png,
outputs/screenshots/app_answered_question.png, outputs/screenshots/app_refusal.png,
and outputs/retrieval_vs_answer_accuracy.png as native image uploads.
-->

# I built a RAG system that refuses to guess - here's why that's the whole point

Ask an LLM a regulatory question with no context and it will confidently
answer from whatever it absorbed during training - possibly outdated,
possibly wrong, with no way to check. For my third portfolio project I built
a retrieval-augmented generation (RAG) system that answers questions about
UK anti-money laundering regulation using *only* the actual regulation text,
and says so when a question isn't covered - rather than making something up.

## What RAG actually is

Most explanations of RAG jump straight to vector databases and embeddings.
The actual idea is simpler: instead of asking a model to answer from memory,
you look the answer up first, then ask the model to write up only what it
found.

![How the RAG system answers a question](outputs/rag_pipeline_diagram.png)

Five steps: turn the question into a vector, compare it against every chunk
of the source document (also pre-converted to vectors), keep the closest
matches, hand only those to the model, and require every claim in the answer
to trace back to a specific place in the source.

## Seeing it work

I built a small local UI on top of the system (not deployed anywhere - just
a nicer way to run it than the command line). The prompt and answer areas
are always visible, even before you've asked anything, so the layout stays
stable and it's always obvious where the response will show up. Ask
something the regulations actually cover, and it answers with a citation:

![The app answering a question with a citation and cost breakdown](outputs/screenshots/app_answered_question.png)

Ask something they don't cover - here, UK insider trading sentencing, which
has nothing to do with money laundering regulations - and it refuses instead
of guessing:

![The app correctly refusing an out-of-scope question](outputs/screenshots/app_refusal.png)

Each answer shows an estimated cost at Gemini's paid-tier pricing ($0.30/1M
input tokens, $2.50/1M output tokens for generation; $0.15/1M for
embeddings) - this project runs entirely on the free tier, so the real cost
is $0, but seeing what a business actually paying for the API would spend
per query (a fraction of a cent, here) is the more useful number to
understand than an abstract "it's free."

## The corpus

16 regulations (119 individually citable paragraphs) from the UK's Money
Laundering, Terrorist Financing and Transfer of Funds Regulations 2017 -
covering risk assessment, internal controls, and customer due diligence.
Real legislation, not a toy example: Crown copyright, published under the
Open Government Licence, downloaded directly from legislation.gov.uk's own
data feed to preserve the exact original wording rather than an AI-summarised
paraphrase.

## A finding I almost missed

Early on, I asked the same question twice in a row: *"What must a firm
consider when assessing money laundering risk factors?"* Retrieval correctly
found the exact right regulation both times. The first answer said the
provided extracts didn't cover it. The second gave a complete, correctly
cited answer.

Same retrieval, same context, different verdict - purely from sampling
randomness in the generation step. That's a real problem for a compliance
tool: an answer that's sometimes right and sometimes wrongly refuses isn't
trustworthy either way. I set the model's temperature to 0.1 and the
inconsistency disappeared. It's a one-line fix, but only because I happened
to run the same question twice and noticed the disagreement - most people
demoing a RAG system once wouldn't catch this at all.

## Evaluation: 14 questions, 10 answerable and 4 that shouldn't be

Retrieval hit rate on the 10 answerable questions: **100%** - the right
regulation showed up in the top-5 every single time. Correct-refusal rate on
the 4 deliberately out-of-scope questions (insider trading sentencing,
mortgage rules, Basel III capital ratios, GDPR marketing consent - none of
which this corpus covers): also **100%**. Consistency across 3 repeated runs
of all 14 questions: 97.6%.

![Retrieval vs answer accuracy](outputs/retrieval_vs_answer_accuracy.png)

The 4 out-of-scope questions matter as much as the 10 answerable ones. A
system that answers everything confidently, including questions its source
documents never covered, is the exact failure mode RAG is supposed to
prevent - so I measured that failure mode directly instead of assuming it
away.

Answer accuracy on the answerable questions came out at 73.3% - 8 of 10
scored perfectly, and the other 2 scored zero *despite* retrieval finding
the right regulation both times. I checked why rather than reporting a flat
number: in both cases, the regulation I'd picked as "the answer" actually
cross-references a different regulation that isn't in my corpus (one points
to "regulation 58," which sits in a part of the legislation I didn't
include; the other is truncated at a sub-paragraph that only defines who an
exception might apply to, not what the exception is). The system correctly
recognised it didn't have the full picture and declined to guess rather
than fabricating a plausible-sounding answer from an incomplete regulation.
Those are gaps in my corpus, not in the system - and refusing on incomplete
context is a far safer failure mode than confidently answering wrong.

## Why this, not the prompt-engineering study's approach

My [previous project](https://github.com/sarayurkotha/prompt-engineering-study-finance)
held one short document fixed and tested 13 ways of asking about it - there
was nothing to retrieve, so RAG would have been unnecessary complexity.
Here, the corpus is large enough that finding the *right* few paragraphs out
of 119 is the actual problem to solve. Knowing which architecture fits which
problem - not defaulting to the most sophisticated option every time - is
the point of building both.

Full system, evaluation methodology, and code:
[github.com/sarayurkotha/rag-banking-regulation-qa](https://github.com/sarayurkotha/rag-banking-regulation-qa)

*Source: The Money Laundering, Terrorist Financing and Transfer of Funds
(Information on the Payer) Regulations 2017 (SI 2017/692), Crown copyright,
Open Government Licence v3.0.*
