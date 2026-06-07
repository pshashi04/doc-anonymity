"""Stage 4 — Plan. Decide replacement content for every element.

- text_line: per word, typed fake (date/email/currency/id) else gibberish.
- table:     infer each column's dominant type from its data cells, then fill
             every data cell with a same-type fake; header cells get fake labels.
- figure/logo: tagged here; the actual synthetic asset is rendered in synthesize.
"""
from __future__ import annotations

from collections import Counter
from typing import Dict, List

from ..idr import Document, Element
from ..generators.field_types import detect_field_type, generate_fake
from ..generators.text_gen import gibberish_like


def _fake_token(src: str) -> str:
    ftype = detect_field_type(src)
    return generate_fake(src, ftype) if ftype else gibberish_like(src)


def _plan_text_line(line: Element) -> None:
    new_words: List[str] = []
    for word in line.children:
        src = word.original.text if word.original else ""
        ftype = detect_field_type(src)
        word.synthetic.text = generate_fake(src, ftype) if ftype else gibberish_like(src)
        word.synthetic.field_type = ftype
        new_words.append(word.synthetic.text)
    line.synthetic.text = " ".join(new_words)


def _plan_table(table: Element) -> None:
    # gather data cells by column to infer a column type
    col_types: Dict[int, str] = {}
    col_cells: Dict[int, List[Element]] = {}
    for row in table.children:
        for cell in row.children:
            col = cell.meta.get("col", 0)
            col_cells.setdefault(col, []).append(cell)
    for col, cells in col_cells.items():
        votes = Counter()
        for c in cells:
            if c.meta.get("header"):
                continue
            t = detect_field_type((c.original.text if c.original else "") or "")
            votes[t or "text"] += 1
        col_types[col] = votes.most_common(1)[0][0] if votes else "text"

    for row in table.children:
        for cell in row.children:
            src = (cell.original.text if cell.original else "") or ""
            col = cell.meta.get("col", 0)
            if cell.meta.get("header"):
                syn = " ".join(gibberish_like(w) for w in src.split()) if src else ""
            else:
                ctype = col_types.get(col, "text")
                if ctype != "text" and src.strip():
                    syn = generate_fake(src, ctype)
                else:
                    syn = " ".join(_fake_token(w) for w in src.split()) if src else ""
            cell.synthetic.text = syn
            cell.synthetic.field_type = cell.meta.get("col") and col_types.get(col)


def plan(doc: Document) -> Document:
    for page in doc.pages:
        for el in page.elements:
            if el.type == "text_line":
                _plan_text_line(el)
            elif el.type == "table":
                _plan_table(el)
            elif el.type in ("figure", "logo"):
                el.synthetic.field_type = el.style.category or el.type
    return doc
