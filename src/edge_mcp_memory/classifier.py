"""Lightweight calibrated softmax intent classifier (word + char n-gram TF-IDF) for Edge SLMs."""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass

import numpy as np

from .router_types import IntentClass

_WORD_RE = re.compile(r"[a-z0-9_]+")

# Seed intent corpus covering diverse phrasings across all 5 routing classes
# (intentionally excludes exact benchmark queries to test generalization).
DEFAULT_INTENT_SAMPLES: list[tuple[str, IntentClass]] = [
    # DIRECT (general knowledge / parametric reasoning; no personal memory or MCP tool needed)
    ("Explain quicksort time complexity in Big-O notation.", IntentClass.DIRECT),
    ("What does HTTP status code 503 mean?", IntentClass.DIRECT),
    ("What does TCP handshake mean in networking?", IntentClass.DIRECT),
    ("How does gradient descent work in neural networks?", IntentClass.DIRECT),
    ("Define idempotency in REST APIs.", IntentClass.DIRECT),
    ("Explain the difference between stack and heap memory.", IntentClass.DIRECT),
    ("Write a Python function to reverse a linked list.", IntentClass.DIRECT),
    ("What is the CAP theorem in distributed systems?", IntentClass.DIRECT),
    ("How do B-trees index rows in relational databases?", IntentClass.DIRECT),
    ("Why do transformers use layer normalization?", IntentClass.DIRECT),
    # MEMORY_WRITE (explicitly storing/updating user facts or preferences)
    ("Remember that I prefer dark mode in my editor.", IntentClass.MEMORY_WRITE),
    ("Save this rule: never book calls on Friday afternoon.", IntentClass.MEMORY_WRITE),
    ("Note that my primary laptop has 4 GB GPU memory.", IntentClass.MEMORY_WRITE),
    ("I moved to Boston last week for a new job.", IntentClass.MEMORY_WRITE),
    ("From now on I switched to Postgres instead of MySQL.", IntentClass.MEMORY_WRITE),
    ("My preference is using pytest for Python unit tests.", IntentClass.MEMORY_WRITE),
    # MEMORY_RECALL (asking about personal past decisions, facts, or temporal history)
    ("What framework did I pick for the frontend dashboard?", IntentClass.MEMORY_RECALL),
    ("Which port did I assign for the local API?", IntentClass.MEMORY_RECALL),
    ("What constraint did I mention for scheduling calls?", IntentClass.MEMORY_RECALL),
    ("Where should I deploy my service right now?", IntentClass.MEMORY_RECALL),
    ("Where did I host my backend before August?", IntentClass.MEMORY_RECALL),
    ("Which database does our analytics team use now?", IntentClass.MEMORY_RECALL),
    ("What is my driver license renewal date?", IntentClass.MEMORY_RECALL),
    ("What is my home WiFi password?", IntentClass.MEMORY_RECALL),
    ("Which coffee roast did I say I like?", IntentClass.MEMORY_RECALL),
    ("What did I decide last sprint about caching?", IntentClass.MEMORY_RECALL),
    # EXTERNAL_TOOL (generic action without personal preference cues)
    ("Fetch the latest error logs from the server.", IntentClass.EXTERNAL_TOOL),
    ("Query the billing status for account 12345.", IntentClass.EXTERNAL_TOOL),
    ("List open pull requests in the repository.", IntentClass.EXTERNAL_TOOL),
    ("Delete expired temporary cache entries from storage.", IntentClass.EXTERNAL_TOOL),
    ("Run a health check on the staging endpoint.", IntentClass.EXTERNAL_TOOL),
    ("Open a support ticket for the payment outage.", IntentClass.EXTERNAL_TOOL),
    # MEMORY_AND_TOOL (action whose target MCP tool or args depend on stored user memory)
    ("Create a bug ticket for the authentication failure.", IntentClass.MEMORY_AND_TOOL),
    ("Log an issue for the broken webhook handler.", IntentClass.MEMORY_AND_TOOL),
    ("Save a personal shopping list for tomorrow.", IntentClass.MEMORY_AND_TOOL),
    ("Save my travel packing checklist for the trip.", IntentClass.MEMORY_AND_TOOL),
    ("Send the release summary to my engineering team.", IntentClass.MEMORY_AND_TOOL),
    ("Post our daily standup update to my channel.", IntentClass.MEMORY_AND_TOOL),
    ("Check my customer subscription billing status.", IntentClass.MEMORY_AND_TOOL),
    ("Schedule my usual weekly sync with the design lead.", IntentClass.MEMORY_AND_TOOL),
    ("Delete old invoice records from my billing database.", IntentClass.MEMORY_AND_TOOL),
]


def _extract_features(text: str) -> Counter[str]:
    lowered = text.lower().strip()
    words = _WORD_RE.findall(lowered)
    feats: Counter[str] = Counter()
    for w in words:
        feats[f"w:{w}"] += 1.0
    for i in range(len(words) - 1):
        feats[f"bg:{words[i]}_{words[i + 1]}"] += 1.2
    for w in words:
        if len(w) >= 4:
            for j in range(len(w) - 2):
                feats[f"c3:{w[j:j + 3]}"] += 0.35
    return feats


@dataclass
class LightweightIntentClassifier:
    """Fast CPU-only TF-IDF + Softmax Logistic Regression classifier (<1 ms inference)."""

    classes: tuple[IntentClass, ...] = (
        IntentClass.DIRECT,
        IntentClass.MEMORY_RECALL,
        IntentClass.MEMORY_WRITE,
        IntentClass.EXTERNAL_TOOL,
        IntentClass.MEMORY_AND_TOOL,
    )

    def __post_init__(self) -> None:
        self._vocab: dict[str, int] = {}
        self._idf: np.ndarray = np.array([])
        self._weights: np.ndarray = np.array([])
        self._bias: np.ndarray = np.array([])
        self.fit(DEFAULT_INTENT_SAMPLES)

    def fit(
        self,
        samples: list[tuple[str, IntentClass]],
        *,
        epochs: int = 350,
        lr: float = 0.4,
        l2: float = 1e-3,
    ) -> None:
        doc_feats = [_extract_features(text) for text, _ in samples]
        df: Counter[str] = Counter()
        for feats in doc_feats:
            for k in feats:
                df[k] += 1

        vocab_keys = sorted(df.keys())
        self._vocab = {k: idx for idx, k in enumerate(vocab_keys)}
        n_docs = len(samples)
        self._idf = np.array(
            [math.log((1.0 + n_docs) / (1.0 + df[k])) + 1.0 for k in vocab_keys],
            dtype=np.float64,
        )

        x = np.stack([self._vectorize_feats(f) for f in doc_feats])
        class_to_idx = {c: i for i, c in enumerate(self.classes)}
        y = np.zeros((n_docs, len(self.classes)), dtype=np.float64)
        for row_i, (_, label) in enumerate(samples):
            y[row_i, class_to_idx[label]] = 1.0

        w = np.zeros((x.shape[1], len(self.classes)), dtype=np.float64)
        b = np.zeros(len(self.classes), dtype=np.float64)

        for _ in range(epochs):
            logits = x @ w + b
            logits -= np.max(logits, axis=1, keepdims=True)
            exp_l = np.exp(logits)
            probs = exp_l / np.sum(exp_l, axis=1, keepdims=True)
            grad = (probs - y) / n_docs
            w -= lr * (x.T @ grad + l2 * w)
            b -= lr * np.sum(grad, axis=0)

        self._weights = w
        self._bias = b

    def _vectorize_feats(self, feats: Counter[str]) -> np.ndarray:
        vec = np.zeros(len(self._vocab), dtype=np.float64)
        for k, val in feats.items():
            idx = self._vocab.get(k)
            if idx is not None:
                vec[idx] = val * self._idf[idx]
        norm = float(np.linalg.norm(vec))
        if norm > 0.0:
            vec /= norm
        return vec

    def predict(self, query: str) -> tuple[IntentClass, float, float]:
        """Return (predicted_intent, top_probability, top1_minus_top2_margin)."""
        vec = self._vectorize_feats(_extract_features(query))
        if float(np.linalg.norm(vec)) == 0.0:
            return IntentClass.MEMORY_RECALL, 0.35, 0.0
        logits = vec @ self._weights + self._bias
        logits -= np.max(logits)
        exp_l = np.exp(logits)
        probs = exp_l / np.sum(exp_l)
        order = np.argsort(probs)[::-1]
        best_idx = int(order[0])
        second_idx = int(order[1])
        top_p = float(probs[best_idx])
        margin = float(probs[best_idx] - probs[second_idx])
        return self.classes[best_idx], top_p, margin
