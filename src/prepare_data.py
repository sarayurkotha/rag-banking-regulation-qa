"""
Parses the raw legislation.gov.uk XML for the Money Laundering, Terrorist
Financing and Transfer of Funds (Information on the Payer) Regulations 2017
(MLR 2017) into clean, readable regulation text, and writes the combined
result to data/source_regulations.txt.

The raw XML in data/raw/ was downloaded directly from legislation.gov.uk's
own data endpoint (not fetched through an AI summarizer) specifically to get
the exact original wording - this is UK Crown copyright legislation,
published under the Open Government Licence, which explicitly permits
copying and republishing with attribution:
https://www.legislation.gov.uk/uksi/2017/692/made

Regulation numbering/nesting in the source XML is deeply structured
(P1group > P1 > P1para > P2 > P2para > P3 ...) - one level per sub-paragraph
depth, e.g. "(2)(b)(i)". extract_para() walks that recursively so a
regulation with sub-sub-paragraphs renders as properly indented text instead
of one run-on paragraph.
"""

import re
import xml.etree.ElementTree as ET
from pathlib import Path

NS = "{http://www.legislation.gov.uk/namespaces/legislation}"
RAW_DIR = Path(__file__).resolve().parent.parent / "data" / "raw"
OUTPUT_PATH = Path(__file__).resolve().parent.parent / "data" / "source_regulations.txt"

# (source file, chapter label) - order here is the order they appear in the corpus.
SOURCES = [
    ("mlr2017_part2_chapter2.xml", "Part 2, Chapter 2: Risk Assessment and Controls"),
    ("mlr2017_part3_chapter1.xml", "Part 3, Chapter 1: Customer Due Diligence"),
]

CITATION = """\
Source: The Money Laundering, Terrorist Financing and Transfer of Funds
(Information on the Payer) Regulations 2017 (SI 2017/692), Part 2 Chapter 2
and Part 3 Chapter 1. Crown copyright, published under the Open Government
Licence v3.0: https://www.legislation.gov.uk/uksi/2017/692/made
"""


def _get_text(elem: ET.Element) -> str:
    parts = [elem.text or ""]
    for child in elem:
        parts.append(_get_text(child))
        parts.append(child.tail or "")
    return "".join(parts)


def _clean(text: str) -> str:
    text = (
        text.replace("’", "'").replace("‘", "'")
        .replace("“", '"').replace("”", '"')
        .replace("�", "'")
    )
    return re.sub(r"\s+", " ", text).strip()


_PARA_LEVELS = ["P1para", "P2para", "P3para", "P4para", "P5para"]


def _extract_paragraph(elem: ET.Element, depth: int = 0) -> list[str]:
    """One P2/P3/P4/P5 element = one sub-paragraph, e.g. "(2)" or "(b)" or
    "(i)". Recurses into any nested sub-paragraphs, indenting one level per
    depth so the output visually mirrors the legal numbering structure."""
    lines = []
    number = elem.findtext(NS + "Pnumber", default="")
    para = next((elem.find(NS + tag) for tag in _PARA_LEVELS if elem.find(NS + tag) is not None), None)
    if para is None:
        return lines

    text_elem = para.find(NS + "Text")
    own_text = _clean(_get_text(text_elem if text_elem is not None else para))
    lines.append(f"{'  ' * depth}({number}) {own_text}")

    for child in para:
        if child.tag.split("}")[-1] in ("P2", "P3", "P4", "P5"):
            lines.extend(_extract_paragraph(child, depth + 1))
    return lines


def _extract_regulation(group: ET.Element) -> str:
    title = _clean(group.findtext(NS + "Title", default=""))
    p1 = group.find(NS + "P1")
    number = p1.findtext(NS + "Pnumber", default="?") if p1 is not None else "?"

    lines = [f"Regulation {number} - {title}"]
    p1para = p1.find(NS + "P1para") if p1 is not None else None
    if p1para is not None:
        for child in p1para:
            tag = child.tag.split("}")[-1]
            if tag == "P2":
                lines.extend(_extract_paragraph(child, depth=1))
            elif tag == "Text":
                lines.append(_clean(_get_text(child)))
    return "\n".join(lines)


def parse_chapter(xml_path: Path) -> list[str]:
    root = ET.parse(xml_path).getroot()
    return [_extract_regulation(g) for g in root.iter(NS + "P1group")]


def main() -> None:
    sections = [CITATION, "---"]
    total_regs = 0
    for filename, chapter_label in SOURCES:
        regulations = parse_chapter(RAW_DIR / filename)
        total_regs += len(regulations)
        sections.append(f"## {chapter_label}\n\n" + "\n\n".join(regulations))

    OUTPUT_PATH.write_text("\n\n".join(sections), encoding="utf-8")
    print(f"Wrote {total_regs} regulations ({OUTPUT_PATH.stat().st_size:,} bytes) to {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
