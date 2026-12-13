"""Knowledge base the retrieval agent grounds answers in: in memory or Pinecone."""

import json
import math
import re
from collections import Counter
from importlib import resources
from typing import Protocol

from .state import KBDoc

_TOKEN = re.compile(r"[a-z0-9]+")
_STOP = frozenset(
    "a an the to of and or is are do does i my me can how what when for in on it".split()
)


def _tokens(text: str) -> list[str]:
    return [t for t in _TOKEN.findall(text.lower()) if t not in _STOP]


class KnowledgeBase(Protocol):
    def search(self, query: str, k: int = 3) -> list[KBDoc]: ...


class InMemoryKB:
    """TF-IDF keyword search over a small article set. Good for tests and local demos."""

    def __init__(self, articles: list[dict]):
        self.articles = articles
        self._tf = [Counter(_tokens(a["title"] + " " + a["text"])) for a in articles]
        df = Counter(t for tf in self._tf for t in tf)
        n = len(articles)
        self._idf = {t: math.log((n + 1) / (c + 0.5)) for t, c in df.items()}

    @classmethod
    def from_package_data(cls) -> "InMemoryKB":
        raw = resources.files("support_agent").joinpath("data/kb_articles.json").read_text()
        return cls(json.loads(raw))

    def search(self, query: str, k: int = 3) -> list[KBDoc]:
        q = _tokens(query)
        scored = []
        for art, tf in zip(self.articles, self._tf, strict=True):
            score = sum(tf[t] * self._idf.get(t, 0.0) for t in q) / math.sqrt(sum(tf.values()) or 1)
            if score > 0:
                scored.append(
                    KBDoc(id=art["id"], title=art["title"], text=art["text"], score=round(score, 4))
                )
        return sorted(scored, key=lambda d: d["score"], reverse=True)[:k]


class PineconeKB:
    """Semantic search in a Pinecone index whose records carry ``title`` and ``text`` metadata.

    ``embed`` is any callable that turns a string into a vector (e.g. OpenAI embeddings).
    Requires ``pip install .[pinecone]``.
    """

    def __init__(self, index_name: str, embed, api_key: str | None = None, namespace: str = "kb"):
        from pinecone import Pinecone

        self._index = Pinecone(api_key=api_key).Index(index_name)
        self._embed = embed
        self._namespace = namespace

    def search(self, query: str, k: int = 3) -> list[KBDoc]:
        res = self._index.query(
            vector=self._embed(query), top_k=k, include_metadata=True, namespace=self._namespace
        )
        return [
            KBDoc(
                id=m["id"],
                title=m["metadata"].get("title", ""),
                text=m["metadata"]["text"],
                score=float(m["score"]),
            )
            for m in res["matches"]
        ]
