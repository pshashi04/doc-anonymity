"""Type-aware fake content generation.

Two strategies, combined in plan.py:
  - If a token matches a known field type (date/email/currency/...), emit a
    plausible-but-fake value in the SAME format.
  - Otherwise fall back to character-class-preserving gibberish (text_gen.py),
    which keeps width and line-wrapping nearly identical to the original.
"""
from __future__ import annotations

import random
import re
import string
from typing import Optional

_FIRST = ["Alvin", "Mara", "Sefton", "Doreen", "Kasper", "Lenna", "Orrin",
          "Petra", "Galen", "Briony", "Tobias", "Esme", "Roderick", "Niamh"]
_LAST = ["Hollering", "Quist", "Vandermeer", "Aldous", "Brackley", "Fenwick",
         "Marlowe", "Pendry", "Saxby", "Thorne", "Ulverston", "Wraye"]
_STREET = ["Maple", "Cedar", "Linden", "Harlow", "Pinemarsh", "Castelane",
           "Brookmere", "Wexford", "Tanner", "Velberg"]
_STREET_T = ["St", "Ave", "Rd", "Ln", "Blvd", "Way", "Ct"]
_CITY = ["Ashbourne", "Calderon", "Drenmoor", "Felsworth", "Granby", "Holloway"]
_DOMAIN = ["example.com", "mailtest.org", "noreply.net", "sample.io"]

# Invented brand vocabulary for fake company names (logo replacement).
_CO_ROOT = ["Vant", "Quor", "Brindle", "Astron", "Helix", "Mercato", "Nimbus",
            "Orbex", "Pyre", "Caldra", "Strato", "Verdant", "Lumen", "Kestrel",
            "Falkon", "Drayton", "Ovara", "Sable", "Tarn", "Wexel"]
_CO_TAIL = ["dyne", "corp", "ix", "tech", "works", "labs", "systems", "ware",
            "tron", "forge", "core", "wave"]
_CO_SUFFIX = ["Ltd", "Inc", "LLC", "Group", "GmbH", "Co", "PLC", "SA"]

_RE_EMAIL = re.compile(r"^[\w.+-]+@[\w-]+\.[\w.-]+$")
_RE_DATE = re.compile(r"^\d{1,4}[/-]\d{1,2}[/-]\d{1,4}$")
_RE_CURRENCY = re.compile(r"^[$£€]?\s?\d{1,3}(,\d{3})*(\.\d{2})?$|^\d+\.\d{2}$")
_RE_PHONE = re.compile(r"^\+?[\d().\-\s]{7,}$")
_RE_NUM = re.compile(r"^\d[\d,]*$")
_RE_ID = re.compile(r"^[A-Z0-9][A-Z0-9\-]{4,}$")


def detect_field_type(token: str) -> Optional[str]:
    t = token.strip()
    if not t:
        return None
    if _RE_EMAIL.match(t):
        return "email"
    if _RE_DATE.match(t):
        return "date"
    if _RE_CURRENCY.match(t):
        return "currency"
    if _RE_PHONE.match(t) and any(c.isdigit() for c in t) and len(t) >= 7:
        return "phone"
    if _RE_ID.match(t) and any(c.isdigit() for c in t):
        return "id"
    if _RE_NUM.match(t):
        return "number"
    if t[0].isupper() and t[1:].islower() and t.isalpha():
        return "propername"
    return None


def _digits_like(template: str) -> str:
    out = "".join(random.choice(string.digits) if c.isdigit() else c for c in template)
    # never echo the source token verbatim
    for _ in range(8):
        if out != template:
            break
        out = "".join(random.choice(string.digits) if c.isdigit() else c for c in template)
    return out


def _rand_year(original: str) -> str:
    y = random.randint(1990, 2025)
    while str(y) == original:
        y = random.randint(1990, 2025)
    return str(y)


def generate_fake(token: str, field_type: str) -> str:
    if field_type == "email":
        return f"{random.choice(_FIRST).lower()}.{random.choice(_LAST).lower()}@{random.choice(_DOMAIN)}"
    if field_type == "date":
        sep = "/" if "/" in token else "-"
        parts = re.split(r"[/-]", token)
        # preserve component widths so layout stays put
        out = []
        for p in parts:
            if len(p) == 4:
                out.append(_rand_year(p))
            elif len(p) <= 2:
                out.append(f"{random.randint(1, 28):0{len(p)}d}")
            else:
                out.append(_digits_like(p))
        return sep.join(out)
    if field_type == "currency":
        return _digits_like(token)  # keep symbol/commas/decimals, randomise digits
    if field_type == "phone":
        return _digits_like(token)
    if field_type == "id":
        return "".join(
            random.choice(string.ascii_uppercase) if c.isalpha()
            else random.choice(string.digits) if c.isdigit() else c
            for c in token
        )
    if field_type == "number":
        return _digits_like(token)
    if field_type == "propername":
        pool = _FIRST + _LAST
        cand = random.choice(pool)
        return cand[: len(token)].ljust(len(token), "x")[: len(token)] if len(token) < 3 else cand
    if field_type == "company":
        return generate_company()
    return token


def generate_company(with_suffix: bool = False) -> str:
    """Invent a plausible-but-fake company name for logo replacement.

    Not driven by ``detect_field_type`` (a logo is found by the layout model, not
    by a text regex); ``plan.py`` calls this directly for ``logo`` elements.
    """
    name = random.choice(_CO_ROOT)
    if random.random() < 0.6:
        name += random.choice(_CO_TAIL)
    if with_suffix:
        name = f"{name} {random.choice(_CO_SUFFIX)}"
    return name
