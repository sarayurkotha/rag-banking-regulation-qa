"""
Splits data/source_regulations.txt into chunks, one per top-level numbered
paragraph within a regulation (e.g. "Regulation 28(3)") - that's the
granularity a compliance officer would actually cite, and it keeps each
chunk focused on one specific rule rather than a whole multi-paragraph
regulation. Short regulations with no top-level paragraphs are kept whole.

Each chunk keeps its regulation number and title, so retrieval results can
always be cited back to a specific place in the source document.
"""

import re
from dataclasses import dataclass


@dataclass
class Chunk:
    chunk_id: str
    regulation_number: str
    regulation_title: str
    paragraph_number: str | None
    text: str


_REG_HEADER_RE = re.compile(r"^Regulation (\d+) - (.+)$")
_TOP_PARA_RE = re.compile(r"^  \((\d+)\) ")


def chunk_regulations(source_text: str) -> list[Chunk]:
    # Body starts after the citation header, marked by the "---" separator.
    body = source_text.split("---", 1)[1] if "---" in source_text else source_text
    lines = body.splitlines()

    chunks: list[Chunk] = []
    current_reg_number = None
    current_reg_title = None
    current_para_number = None
    current_lines: list[str] = []

    def flush(is_header_only: bool):
        # A "header only" flush happens right as the first numbered paragraph
        # starts - there's no standalone content to keep, so skip it. Every
        # other flush (whole short regulation, or one numbered paragraph) is real.
        if current_reg_number is None or not current_lines or is_header_only:
            return
        text = "\n".join(current_lines).strip()
        if not text:
            return
        chunk_id = (
            f"reg{current_reg_number}"
            if current_para_number is None
            else f"reg{current_reg_number}_{current_para_number}"
        )
        chunks.append(
            Chunk(chunk_id, current_reg_number, current_reg_title, current_para_number, text)
        )

    seen_paragraph_this_reg = False
    for line in lines:
        if line.startswith("## "):
            continue
        reg_match = _REG_HEADER_RE.match(line)
        if reg_match:
            flush(is_header_only=not seen_paragraph_this_reg and current_para_number is None)
            current_reg_number, current_reg_title = reg_match.groups()
            current_para_number = None
            current_lines = [line]
            seen_paragraph_this_reg = False
            continue

        top_para_match = _TOP_PARA_RE.match(line)
        if top_para_match:
            flush(is_header_only=not seen_paragraph_this_reg and current_para_number is None)
            current_para_number = top_para_match.group(1)
            current_lines = [f"Regulation {current_reg_number} - {current_reg_title}", line]
            seen_paragraph_this_reg = True
            continue

        if current_reg_number is not None:
            current_lines.append(line)

    flush(is_header_only=not seen_paragraph_this_reg and current_para_number is None)
    return [c for c in chunks if c.text]


def citation(chunk: Chunk) -> str:
    if chunk.paragraph_number is None:
        return f"Regulation {chunk.regulation_number}"
    return f"Regulation {chunk.regulation_number}({chunk.paragraph_number})"
