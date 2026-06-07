"""Stage 4 — Plan. Decide the replacement content for every element.

Per word: detect a field type; if found, generate a plausible-but-fake value of
the same format, else character-class-preserving gibberish. Lines, and now table
cells, set their synthetic text to the space-join of their words. Logos get a
fake company name (rendered as a brand mark downstream); figures are flagged for
the figure synthesizer. The synthetic line/cell text preserves width and wrapping.
"""
from __future__ import annotations

from ..idr import Document, Element
from ..generators.field_types import detect_field_type, generate_fake, generate_company
from ..generators.text_gen import gibberish_like


def _plan_words(container: Element) -> str:
    """Plan every child word of a line/cell; return the joined synthetic text."""
    new_words = []
    for word in container.children:
        if word.type != "word":
            continue
        src = word.original.text if word.original else ""
        ftype = detect_field_type(src)
        syn = generate_fake(src, ftype) if ftype else gibberish_like(src)
        word.synthetic.text = syn
        word.synthetic.field_type = ftype
        new_words.append(syn)
    return " ".join(new_words)


def _plan_element(el: Element) -> None:
    if el.type in ("text_line", "cell"):
        el.synthetic.text = _plan_words(el)
    elif el.type == "logo":
        el.synthetic.text = generate_company()
        el.synthetic.field_type = "company"
        el.style.category = "logo"
    elif el.type == "figure":
        el.synthetic.field_type = "figure"
        el.style.category = el.style.category or "figure"
    # recurse (table -> row -> cell -> word)
    for child in el.children:
        if child.type in ("table", "row", "cell", "text_line", "logo", "figure"):
            _plan_element(child)


def plan(doc: Document) -> Document:
    for page in doc.pages:
        for el in page.elements:
            _plan_element(el)
    return doc
