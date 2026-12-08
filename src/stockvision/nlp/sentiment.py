"""NLP sentiment for financial headlines — implemented by us, NO external API.

Approach (explainable, viva-friendly): a finance-domain lexicon scorer in the
spirit of Loughran & McDonald (2011), the standard dictionary method in
financial NLP research:
  score = (positive_words - negative_words) / (positive + negative + 1)  in [-1, 1]
with simple negation handling ("not good" flips the next sentiment word).

HONEST SCOPE NOTE (important for the viva):
When this module was first written, no key-free *historical* PSX headline
archive aligned to trading days could be verified, so news sentiment was
not used as a training feature — claiming otherwise would have been
fabrication. That changed in Stage 5 (2026-11-28): CNH-PSX (Mendeley
Data, CC BY 4.0) was verified and downloaded — real headlines from The
News International, 2006-2018, categorised by market/sector/ticker — and
news sentiment IS now a feature inside that covered window only, built
causally (lag-1) in stockvision.news.features and scored by this lexicon
and by FinBERT. Outside 2006-2018 there is still no verified archive,
and no sentiment feature is claimed there; from 2026 onward the live
logger (stockvision.news.live) accumulates real headlines daily.
"""
from __future__ import annotations
import re
from abc import ABC, abstractmethod
from dataclasses import dataclass

POSITIVE = {
    "surge", "surged", "rally", "rallied", "gain", "gains", "gained", "profit", "profits",
    "growth", "record", "dividend", "upgrade", "upgraded", "bullish", "recovery", "recover",
    "strong", "rise", "rises", "rose", "jump", "jumped", "soar", "soared", "optimism",
    "optimistic", "beat", "beats", "outperform", "expansion", "approval", "approved",
    "breakthrough", "boom", "positive", "higher", "increase", "increased", "improved",
}
NEGATIVE = {
    "plunge", "plunged", "crash", "crashed", "loss", "losses", "decline", "declined",
    "fall", "falls", "fell", "drop", "dropped", "bearish", "downgrade", "downgraded",
    "default", "crisis", "weak", "slump", "fear", "fears", "selloff", "sell-off",
    "negative", "lower", "decrease", "decreased", "warning", "risk", "risks", "concern",
    "concerns", "fraud", "penalty", "suspended", "halt", "volatile", "uncertainty",
}
NEGATIONS = {"not", "no", "never", "without", "isn't", "isnt", "don't", "dont"}


@dataclass
class SentimentResult:
    score: float            # -1 (very negative) .. +1 (very positive)
    positive: int
    negative: int
    label: str              # POSITIVE / NEGATIVE / NEUTRAL


class LexiconSentimentAnalyzer:
    """Dictionary-based financial sentiment. Deterministic and fully testable."""

    def analyze(self, text: str) -> SentimentResult:
        tokens = re.findall(r"[a-z']+", text.lower())
        pos = neg = 0
        for i, tok in enumerate(tokens):
            polarity = 1 if tok in POSITIVE else (-1 if tok in NEGATIVE else 0)
            if polarity == 0:
                continue
            window = tokens[max(0, i - 3): i]
            if any(w in NEGATIONS for w in window):
                polarity = -polarity
            if polarity > 0: pos += 1
            else: neg += 1
        score = (pos - neg) / (pos + neg + 1)
        label = "POSITIVE" if score > 0.15 else ("NEGATIVE" if score < -0.15 else "NEUTRAL")
        return SentimentResult(round(float(score), 4), pos, neg, label)

    def analyze_batch(self, texts: list[str]) -> list[SentimentResult]:
        return [self.analyze(t) for t in texts]

    @staticmethod
    def daily_aggregate(results: list[SentimentResult]) -> float:
        """Mean score of one day's headlines -> one causal daily feature."""
        return float(sum(r.score for r in results) / len(results)) if results else 0.0


class HeadlineProvider(ABC):
    """Interface for a future news source (licensed API, RSS archive, ...).

    Any implementation must return, per trading day, ONLY headlines published
    before that day's forecast time — otherwise the feature leaks the future.
    """
    @abstractmethod
    def headlines_for(self, symbol: str, date: str) -> list[str]:
        ...


class DemoHeadlineProvider(HeadlineProvider):
    """Small hand-written demo set — for TESTING/DEMO of the NLP module only.
    These are illustrative example headlines, NOT real historical news data,
    and are never used to train the forecasting models."""

    DEMO = {
        ("HBL", "demo"): [
            "HBL posts record profit as deposits surge and dividend announced",
            "Banking stocks rally on strong earnings growth and optimism",
        ],
        ("OGDC", "demo"): [
            "Oil exploration firms plunge amid weak prices and downgrade fears",
            "Energy sector faces losses as crisis concerns increase",
        ],
    }

    def headlines_for(self, symbol: str, date: str) -> list[str]:
        if date != "demo":  # demo headlines exist only for the demo key, never for real dates
            return []
        return self.DEMO.get((symbol.upper(), "demo"), [])
