"""Tiny finance-flavoured lexicon sentiment scorer (no ML dependency).

Deliberately simple: counts positive vs negative words in a headline + summary,
with a one-word negation window. Good enough to label headlines for display;
it is NOT fed into any model (there is no free news history to validate it on)."""

from __future__ import annotations

import re

POSITIVE = set(
    """beat beats beating surge surges surged soar soars soared jump jumps jumped rally rallies rallied gain gains
    gained rise rises rising rose record strong stronger strongest growth grow grows grew upgrade upgraded upgrades
    outperform outperforms bullish boost boosts boosted profit profits profitable exceed exceeds exceeded top tops
    topped raise raises raised optimism optimistic win wins won breakthrough expand expands expansion momentum
    rebound rebounds rebounded buy positive robust accelerate accelerates accelerating higher high best upbeat""".split()
)
NEGATIVE = set(
    """miss misses missed fall falls fell drop drops dropped plunge plunges plunged slump slumps slumped decline
    declines declined loss losses lose loses losing weak weaker weakest downgrade downgraded downgrades
    underperform underperforms bearish cut cuts cutting lawsuit lawsuits probe investigation recall recalls
    layoff layoffs warn warns warning slowdown slow slows concern concerns fear fears risk risks crash crashes
    sell selloff sell-off lower low worst halt halts tariff tariffs fine fined penalty delay delays delayed
    negative volatile volatility uncertainty disappoint disappoints disappointing""".split()
)
NEGATORS = {"not", "no", "never", "without", "fails", "failed", "despite"}
WORD = re.compile(r"[a-z][a-z\-']*")


def score_text(text: str) -> float:
    """Return a score in [-1, 1]; 0 when no sentiment words are found."""
    words = WORD.findall((text or "").lower())
    pos = neg = 0
    for i, w in enumerate(words):
        flip = i > 0 and words[i - 1] in NEGATORS
        if w in POSITIVE:
            pos, neg = (pos, neg + 1) if flip else (pos + 1, neg)
        elif w in NEGATIVE:
            pos, neg = (pos + 1, neg) if flip else (pos, neg + 1)
    total = pos + neg
    return 0.0 if total == 0 else round((pos - neg) / total, 3)


def label(score: float, threshold: float = 0.2) -> str:
    if score >= threshold:
        return "positive"
    if score <= -threshold:
        return "negative"
    return "neutral"
