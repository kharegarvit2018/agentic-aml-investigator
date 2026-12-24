"""Hybrid retrieval with no external services.

Pipeline: chunking with overlap, then BM25 (lexical) + hashed-embedding cosine (semantic), fused with
Reciprocal Rank Fusion, then a lightweight reranker. Metadata filters are applied *before* scoring
(entitlement-style filtering), and every hit carries a citation id.
"""
from __future__ import annotations

import hashlib
import math
import re
from collections import Counter
from dataclasses import dataclass, field
from typing import Any

TOKEN = re.compile(r"[a-z0-9]+")
STOP = {"the", "a", "an", "of", "and", "or", "to", "is", "in", "for", "on", "with", "by", "was", "his", "her", "at", "be"}


def tokenize(text: str) -> list[str]:
    return [t for t in TOKEN.findall(text.lower()) if t not in STOP]


def chunk(text: str, size: int = 40, overlap: int = 10) -> list[str]:
    words = text.split()
    if len(words) <= size:
        return [text]
    step = size - overlap
    return [" ".join(words[i:i + size]) for i in range(0, max(len(words) - overlap, 1), step)]


class HashingEmbedder:
    """Feature-hashing embedding over unigrams and bigrams. A deterministic stand-in for a real embedding model."""

    def __init__(self, dim: int = 512) -> None:
        self.dim = dim

    def embed(self, text: str) -> list[float]:
        toks = tokenize(text)
        vec = [0.0] * self.dim
        for feat in toks + [f"{a}_{b}" for a, b in zip(toks, toks[1:])]:
            h = int(hashlib.md5(feat.encode()).hexdigest(), 16)
            vec[h % self.dim] += 1.0 if (h >> 8) % 2 else -1.0
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [v / norm for v in vec]


@dataclass
class Doc:
    doc_id: str
    text: str
    meta: dict[str, Any] = field(default_factory=dict)


@dataclass
class Hit:
    chunk_id: str
    doc_id: str
    text: str
    meta: dict[str, Any]
    score: float


class HybridIndex:
    def __init__(self, docs: list[Doc], embedder: HashingEmbedder | None = None, k1: float = 1.5, b: float = 0.75) -> None:
        self.embedder = embedder or HashingEmbedder()
        self.chunks: list[tuple[str, Doc, str]] = []
        for d in docs:
            for i, piece in enumerate(chunk(d.text)):
                self.chunks.append((f"{d.doc_id}#c{i}", d, piece))
        self.toks = [tokenize(f"{d.meta.get('title', '')} {t}") for _, d, t in self.chunks]
        self.vecs = [self.embedder.embed(f"{d.meta.get('title', '')} {t}") for _, d, t in self.chunks]
        self.k1, self.b = k1, b
        self.avgdl = sum(map(len, self.toks)) / max(len(self.toks), 1)
        df: Counter[str] = Counter()
        for t in self.toks:
            df.update(set(t))
        n = len(self.toks)
        self.idf = {w: math.log(1 + (n - f + 0.5) / (f + 0.5)) for w, f in df.items()}

    def _bm25(self, q: list[str], i: int) -> float:
        tf, dl = Counter(self.toks[i]), len(self.toks[i])
        return sum(self.idf.get(w, 0) * tf[w] * (self.k1 + 1) / (tf[w] + self.k1 * (1 - self.b + self.b * dl / self.avgdl))
                   for w in q if w in tf)

    def search(self, query: str, k: int = 4, filters: dict[str, Any] | None = None, rrf_k: int = 60) -> list[Hit]:
        allowed = [i for i, (_, d, _) in enumerate(self.chunks)
                   if all(d.meta.get(key) == val for key, val in (filters or {}).items())]
        q, qv = tokenize(query), self.embedder.embed(query)
        lexical = sorted((i for i in allowed if self._bm25(q, i) > 0), key=lambda i: -self._bm25(q, i))
        semantic = sorted(allowed, key=lambda i: -sum(a * b for a, b in zip(qv, self.vecs[i])))
        fused: dict[int, float] = {}
        for ranking in (lexical, semantic[: max(len(lexical), k * 2)]):
            for rank, i in enumerate(ranking):
                fused[i] = fused.get(i, 0.0) + 1.0 / (rrf_k + rank + 1)
        # Rerank: boost chunks containing more distinct query terms (cheap cross-feature, no model call).
        qset = set(q)
        reranked = sorted(fused, key=lambda i: -(fused[i] + 0.01 * len(qset & set(self.toks[i]))))
        out = []
        for i in reranked[:k]:
            cid, d, text = self.chunks[i]
            out.append(Hit(cid, d.doc_id, text, d.meta, round(fused[i], 5)))
        return out
