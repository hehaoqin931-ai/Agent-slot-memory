"""Local sentence embeddings with a deterministic offline fallback."""

from __future__ import annotations

import hashlib
import math
import re
from typing import List, Sequence

import numpy as np

_TOKEN_RE = re.compile(r'[a-z0-9_]+')


class HashingEmbedder:
    """Deterministic bag-of-hashed-tokens embedder (no external model)."""

    def __init__(self, dim: int = 256):
        self.dim = int(dim)

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        if isinstance(texts, str):
            texts = [texts]
        vectors = np.zeros((len(texts), self.dim), dtype=np.float32)
        for row, text in enumerate(texts):
            tokens = _TOKEN_RE.findall(str(text).lower())
            if not tokens:
                continue
            for token in tokens:
                digest = hashlib.md5(token.encode('utf-8')).digest()
                index = int.from_bytes(digest[:4], 'little') % self.dim
                sign = 1.0 if digest[4] & 1 else -1.0
                vectors[row, index] += sign
            norm = float(np.linalg.norm(vectors[row]))
            if norm > 0:
                vectors[row] /= norm
        return vectors


class Embedder:
    """sentence-transformers when available, hashing fallback otherwise."""

    def __init__(self, model_name: str = 'all-MiniLM-L6-v2', backend: str = 'auto'):
        self.model_name = model_name
        self.backend = backend
        self._model = None
        self._fallback = None
        if backend in ('auto', 'sentence_transformers'):
            try:
                from sentence_transformers import SentenceTransformer  # type: ignore

                self._model = SentenceTransformer(model_name)
                self.backend = 'sentence_transformers'
            except Exception:
                self._model = None
        if self._model is None:
            self._fallback = HashingEmbedder()
            self.backend = 'hashing'

    def encode(self, texts):
        if isinstance(texts, str):
            texts = [texts]
        texts = [str(t) for t in texts]
        if not texts:
            dim = 384 if self._model is not None else self._fallback.dim
            return np.zeros((0, dim), dtype=np.float32)
        if self._model is not None:
            arr = self._model.encode(texts, normalize_embeddings=True)
            return np.asarray(arr, dtype=np.float32)
        return self._fallback.encode(texts)

    @staticmethod
    def cosine(a: np.ndarray, b: np.ndarray) -> float:
        na = float(np.linalg.norm(a))
        nb = float(np.linalg.norm(b))
        if na <= 1e-12 or nb <= 1e-12:
            return 0.0
        return float(np.dot(a, b) / (na * nb))

    @staticmethod
    def cosine_scores(query: np.ndarray, matrix: np.ndarray) -> np.ndarray:
        if matrix.size == 0:
            return np.zeros((0,), dtype=np.float32)
        q = float(np.linalg.norm(query))
        if q <= 1e-12:
            return np.zeros((matrix.shape[0],), dtype=np.float32)
        norms = np.linalg.norm(matrix, axis=1)
        norms = np.where(norms <= 1e-12, 1.0, norms)
        return (matrix @ query) / (norms * q)
