"""Tiny TF-IDF retriever (numpy only) — replaces ChromaDB + sentence-transformers.

Builds its index in memory at startup from the knowledge-base files shipped in
the image (JSON databases + the markdown sources of the PDFs). The corpus is a
few hundred KB, so indexing takes well under a second and nothing is written to
disk (Lambda's filesystem is read-only except ``/tmp``).
"""

from __future__ import annotations

import json
import math
import re
from collections import Counter
from pathlib import Path

import numpy as np

_TOKEN_RE = re.compile(r"[\w\u0900-\u097F]+", re.UNICODE)  # Latin + Devanagari
_CHUNK_CHARS = 1000
_OVERLAP = 150


def _tokenize(text: str) -> list[str]:
    return [t for t in _TOKEN_RE.findall(text.lower()) if len(t) > 1]


def _chunk(text: str) -> list[str]:
    text, chunks, start = text.strip(), [], 0
    while start < len(text):
        end = start + _CHUNK_CHARS
        chunks.append(text[start:end])
        if end >= len(text):
            break
        start = end - _OVERLAP
    return chunks


def _flatten(value) -> str:
    if isinstance(value, dict):
        return " ".join(f"{k}: {_flatten(v)}" for k, v in value.items())
    if isinstance(value, list):
        return " ".join(_flatten(v) for v in value)
    return str(value)


def load_corpus(kb_dir: Path) -> list[str]:
    """Collect text chunks from the knowledge-base directory."""
    docs: list[str] = []
    for name in ("disease_info.json", "pesticide_database.json"):
        path = kb_dir / name
        if path.exists():
            data = json.loads(path.read_text(encoding="utf-8"))
            docs += [f"{cls}: {_flatten(rec)}" for cls, rec in data.items()]
    for md in sorted(kb_dir.glob("*.md")):
        docs += _chunk(md.read_text(encoding="utf-8"))
    return [d for d in docs if d.strip()]


class TfidfRetriever:
    """Cosine-similarity search over a TF-IDF matrix."""

    def __init__(self, documents: list[str]) -> None:
        self.documents = documents
        tokenized = [_tokenize(d) for d in documents]
        df = Counter(t for toks in tokenized for t in set(toks))
        self.vocab = {t: i for i, t in enumerate(sorted(df))}
        n = len(documents)
        self.idf = np.array(
            [math.log((1 + n) / (1 + df[t])) + 1 for t in sorted(df)], dtype=np.float32
        )
        self.matrix = np.zeros((n, len(self.vocab)), dtype=np.float32)
        for row, toks in enumerate(tokenized):
            for t, c in Counter(toks).items():
                self.matrix[row, self.vocab[t]] = 1 + math.log(c)
        self.matrix *= self.idf
        self.matrix /= np.linalg.norm(self.matrix, axis=1, keepdims=True) + 1e-9

    def query(self, text: str, top_k: int = 4) -> list[str]:
        vec = np.zeros(len(self.vocab), dtype=np.float32)
        for t, c in Counter(_tokenize(text)).items():
            if t in self.vocab:
                vec[self.vocab[t]] = (1 + math.log(c)) * self.idf[self.vocab[t]]
        norm = np.linalg.norm(vec)
        if norm == 0 or not len(self.documents):
            return []
        scores = self.matrix @ (vec / norm)
        order = np.argsort(scores)[::-1][:top_k]
        return [self.documents[i] for i in order if scores[i] > 0]
