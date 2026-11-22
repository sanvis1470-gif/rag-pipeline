"""Second-pass relevance scoring. A cross-encoder reads (question, chunk) TOGETHER, so it can judge
relevance far better than the embedding comparison, which encodes each side separately."""
from __future__ import annotations

import math
import re
from typing import Protocol


class Reranker(Protocol):
    def score(self, query: str, texts: list[str]) -> list[float]:
        """One relevance score per text (higher = more relevant)."""


def _identity():
    try:
        import torch
        return torch.nn.Identity()
    except ImportError:
        return None


class CrossEncoderReranker:
    """Local cross-encoder (default: ms-marco MiniLM, ~90 MB). No API key, runs on CPU.

    Different models ship with different default output activations (MiniLM returns raw logits, BGE rerankers
    return sigmoid probabilities). The rest of the pipeline (confidence, cutoff margin, gate threshold) assumes
    logits, so this class always returns logits."""
    score_kind = "logit"        # roughly -11 (irrelevant) to +5 (answers the question) for MiniLM

    def __init__(self, model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2", batch_size: int = 16, model=None):
        if model is None:
            from sentence_transformers import CrossEncoder      # downloads the model on first use
            model = CrossEncoder(model_name, max_length=512)
        self.model = model
        self.batch_size = batch_size

    def score(self, query: str, texts: list[str]) -> list[float]:
        if not texts:
            return []
        pairs = [(query, t) for t in texts]
        kw = dict(batch_size=self.batch_size, show_progress_bar=False)
        raw, forced, ident = None, False, _identity()
        if ident is not None:
            for name in ("activation_fn", "activation_fct"):    # the keyword was renamed between library versions
                try:
                    raw, forced = self.model.predict(pairs, **kw, **{name: ident}), True
                    break
                except TypeError:
                    continue
        if raw is None:
            raw = self.model.predict(pairs, **kw)
        scores = [float(x) for x in raw]
        if not forced and all(0.0 <= s <= 1.0 for s in scores):
            # the model applied its default sigmoid: map back to logits so every model shares one scale
            scores = [math.log(min(max(s, 1e-6), 1 - 1e-6) / (1 - min(max(s, 1e-6), 1 - 1e-6))) for s in scores]
        return scores


class LexicalOverlapReranker:
    """Offline stand-in for tests: fraction of query words that appear in the chunk."""
    score_kind = "unit"         # already between 0 and 1

    def score(self, query: str, texts: list[str]) -> list[float]:
        q = set(re.findall(r"\w+", query.lower()))
        return [len(q & set(re.findall(r"\w+", t.lower()))) / max(len(q), 1) for t in texts]


def make_reranker(cfg) -> Reranker:
    return CrossEncoderReranker(cfg.reranker_model)
