"""Headline sentiment scorers — Stage 5.

Two scorers with one output schema (sentiment in [-1, 1]):

  * LexiconScorer — the project's own Loughran-McDonald-style lexicon
    (stockvision.nlp.sentiment). Deterministic, offline, instant.
  * FinBertScorer — ProsusAI/finbert (Hugging Face, free download),
    a BERT model fine-tuned on financial text. sentiment = P(positive)
    - P(negative); the three class probabilities are kept alongside.

The lexicon scorer is the fallback and the cross-check; FinBERT is the
primary scorer for the Stage 5 experiment. Both are run over the same
cleaned headlines so their agreement can be reported honestly.
"""
from __future__ import annotations

import numpy as np


class LexiconScorer:
    name = "lexicon"

    def __init__(self):
        from stockvision.nlp.sentiment import LexiconSentimentAnalyzer
        self._an = LexiconSentimentAnalyzer()

    def score(self, texts: list[str]) -> dict:
        res = self._an.analyze_batch(list(texts))
        s = np.array([r.score for r in res], dtype=float)
        nan = np.full(len(s), np.nan)
        return {"sentiment": s, "p_pos": nan, "p_neg": nan, "p_neu": nan}


class FinBertScorer:
    name = "finbert"
    MODEL = "ProsusAI/finbert"

    def __init__(self, batch: int = 32):
        self.batch = batch
        self._tok = self._model = None
        self._idx: dict = {}

    def _load(self):
        import torch
        from transformers import (AutoModelForSequenceClassification,
                                  AutoTokenizer)
        torch.set_num_threads(2)
        self._tok = AutoTokenizer.from_pretrained(self.MODEL)
        self._model = AutoModelForSequenceClassification.from_pretrained(self.MODEL)
        self._model.eval()
        labels = {i: str(lbl).lower()
                  for i, lbl in self._model.config.id2label.items()}
        self._idx = {name: i for i, name in labels.items()}

    def score(self, texts: list[str]) -> dict:
        import torch
        if self._model is None:
            self._load()
        pos = np.empty(len(texts))
        neg = np.empty(len(texts))
        neu = np.empty(len(texts))
        for i in range(0, len(texts), self.batch):
            chunk = list(texts[i: i + self.batch])
            enc = self._tok(chunk, return_tensors="pt", padding=True,
                            truncation=True, max_length=64)
            with torch.no_grad():
                probs = torch.softmax(self._model(**enc).logits, dim=-1).numpy()
            pos[i: i + len(chunk)] = probs[:, self._idx["positive"]]
            neg[i: i + len(chunk)] = probs[:, self._idx["negative"]]
            neu[i: i + len(chunk)] = probs[:, self._idx["neutral"]]
        return {"sentiment": pos - neg, "p_pos": pos, "p_neg": neg, "p_neu": neu}
