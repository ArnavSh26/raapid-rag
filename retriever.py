"""Step 2: find the chunks most relevant to a question.

Two searches are combined:
  - embeddings find text with a similar MEANING
  - BM25 finds text with the same WORDS (good for drug names and codes)
"""
import re

import numpy as np
from rank_bm25 import BM25Okapi

from config import EMBED_MODEL, MIN_SIMILARITY, TOP_K

STOPWORDS = set("a an and are as at be by did do does for from has have how in is it of on "
                "or that the this to was what when which who why will with patient".split())


def tokenize(text):
    return [w for w in re.findall(r"[a-z0-9.]+", text.lower()) if w not in STOPWORDS]


class Embedder:
    """Turns text into a list of numbers. Similar meanings give similar numbers."""

    def __init__(self):
        from fastembed import TextEmbedding
        self.model = TextEmbedding(EMBED_MODEL)

    def documents(self, texts):
        return self._normalise(list(self.model.embed(texts)))

    def query(self, text):
        return self._normalise(list(self.model.query_embed(text)))[0]

    @staticmethod
    def _normalise(vectors):
        v = np.array(vectors, dtype=np.float32)
        return v / np.linalg.norm(v, axis=1, keepdims=True)


class Retriever:
    def __init__(self, chunks, embedder=None):
        self.chunks = chunks
        self.embedder = embedder or Embedder()
        self.vectors = self.embedder.documents([c.text for c in chunks])  # our vector store
        self.bm25 = BM25Okapi([tokenize(c.text) for c in chunks])

    def search(self, question, top_k=TOP_K):
        """Return (chunks, best_similarity, reason). Empty chunks means: refuse."""
        # Safety filter: never mix patients. Policies (patient == "") are always allowed.
        # A lowercase "a" is ignored, because "is the patient a smoker" is not Patient A.
        found = re.findall(r"\b[Pp]atients? ([A-Zb-z])\b", question)
        asked = {p.upper() for p in found}
        unknown = asked - {c.patient for c in self.chunks}
        if unknown:
            return [], 0.0, f"No records found for patient {', '.join(sorted(unknown))}."
        allowed = [i for i, c in enumerate(self.chunks)
                   if not asked or c.patient in asked or c.patient == ""]

        similarity = self.vectors @ self.embedder.query(question)
        keyword = self.bm25.get_scores(tokenize(question))
        best = float(max(similarity[i] for i in allowed))
        if best < MIN_SIMILARITY:
            return [], best, "No document is similar enough to the question."

        # Reciprocal Rank Fusion: a chunk ranked high in either list gets a high score.
        scores = dict.fromkeys(allowed, 0.0)
        for values in (similarity, keyword):
            for rank, i in enumerate(sorted(allowed, key=lambda i: -values[i]), start=1):
                if values[i] > 0:
                    scores[i] += 1 / (60 + rank)
        top = sorted(allowed, key=lambda i: -scores[i])[:top_k]
        return [self.chunks[i] for i in top], best, ""
