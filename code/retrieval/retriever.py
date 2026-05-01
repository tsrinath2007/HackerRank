"""
TF-IDF retriever over the scraped corpus.
Returns top-k passages most relevant to a query string.
"""

import json
import re
from pathlib import Path
from typing import Optional

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

CORPUS_FILE = Path(__file__).parent.parent / "data" / "corpus.json"


class Retriever:
    def __init__(self, corpus: Optional[list[dict]] = None):
        self._passages: list[dict] = []
        self._vectorizer: Optional[TfidfVectorizer] = None
        self._matrix = None

        if corpus is not None:
            self._build(corpus)
        elif CORPUS_FILE.exists():
            self._load_and_build()
        else:
            raise FileNotFoundError(
                f"Corpus not found at {CORPUS_FILE}. Run: python run.py --scrape"
            )

    def _load_and_build(self):
        with open(CORPUS_FILE, "r", encoding="utf-8") as f:
            corpus = json.load(f)
        self._build(corpus)

    def _build(self, corpus: list[dict]):
        self._passages = corpus
        texts = [self._normalize(p["text"]) for p in corpus]
        self._vectorizer = TfidfVectorizer(
            ngram_range=(1, 2),
            max_df=0.85,
            min_df=1,
            sublinear_tf=True,
        )
        self._matrix = self._vectorizer.fit_transform(texts)
        print(f"Retriever indexed {len(self._passages)} passages.")

    @staticmethod
    def _normalize(text: str) -> str:
        text = text.lower()
        text = re.sub(r"[^\w\s]", " ", text)
        text = re.sub(r"\s+", " ", text)
        return text.strip()

    def retrieve(self, query: str, top_k: int = 3, domain_filter: Optional[str] = None) -> list[dict]:
        """Return top_k passages most similar to query, optionally filtered by domain."""
        if self._vectorizer is None or self._matrix is None:
            return []

        q_vec = self._vectorizer.transform([self._normalize(query)])
        sims = cosine_similarity(q_vec, self._matrix).flatten()

        if domain_filter:
            domain_mask = np.array(
                [1.0 if p["domain"] == domain_filter else 0.3 for p in self._passages]
            )
            sims = sims * domain_mask

        top_indices = np.argsort(sims)[::-1][:top_k]
        results = []
        for idx in top_indices:
            if sims[idx] > 0.0:
                passage = dict(self._passages[idx])
                passage["score"] = float(sims[idx])
                results.append(passage)
        return results

    def retrieve_multi_query(self, queries: list[str], top_k: int = 3, domain_filter: Optional[str] = None) -> list[dict]:
        """Retrieve with multiple query variants, deduplicate by text."""
        seen_texts = set()
        combined = []
        for q in queries:
            for p in self.retrieve(q, top_k=top_k, domain_filter=domain_filter):
                key = p["text"][:80]
                if key not in seen_texts:
                    seen_texts.add(key)
                    combined.append(p)
        combined.sort(key=lambda x: x["score"], reverse=True)
        return combined[:top_k]


_singleton: Optional[Retriever] = None


def get_retriever(corpus: Optional[list[dict]] = None) -> Retriever:
    """Return module-level singleton retriever (build once, reuse)."""
    global _singleton
    if _singleton is None:
        _singleton = Retriever(corpus)
    return _singleton
