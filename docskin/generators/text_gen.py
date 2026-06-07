"""Character-class-preserving gibberish.

Maps each source character to a random one of the same class:
  upper->upper, lower->lower, digit->digit, everything else kept.
This preserves token length, casing pattern, punctuation and spacing, so the
synthetic line wraps and fills its box almost exactly like the original — while
sharing no real content.
"""
from __future__ import annotations

import random
import string

_VOWELS = "aeiou"
_CONS = "bcdfghjklmnpqrstvwxyz"


def _pronounceable_lower(i: int) -> str:
    # alternate consonant/vowel for readable-but-fake words
    return random.choice(_CONS) if i % 2 == 0 else random.choice(_VOWELS)


def gibberish_like(token: str, pronounceable: bool = True) -> str:
    out = []
    li = 0
    for ch in token:
        if ch.isupper():
            out.append((_pronounceable_lower(li).upper() if pronounceable
                        else random.choice(string.ascii_uppercase)))
            li += 1
        elif ch.islower():
            out.append(_pronounceable_lower(li) if pronounceable
                       else random.choice(string.ascii_lowercase))
            li += 1
        elif ch.isdigit():
            out.append(random.choice(string.digits))
        else:
            out.append(ch)  # keep spaces / punctuation positions
    return "".join(out)
