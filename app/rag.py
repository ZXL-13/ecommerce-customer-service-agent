"""RAG 知识检索：中文按字切 bigram + BM25 打分（零依赖、可离线）。

为什么不用向量库：语料只有十几条 FAQ，BM25 已足够准且完全可解释；
真实项目把 `KnowledgeBase.search()` 换成 Milvus / Chroma 的检索即可，Agent 层无感知。
"""
from __future__ import annotations

import json
import math
import re
from pathlib import Path

DATA_PATH = Path(__file__).parent / "data" / "knowledge_base.json"
_ASCII_WORD = re.compile(r"[a-z0-9]+")
_CJK_RUN = re.compile(r"[\u4e00-\u9fff]+")


def tokenize(text: str) -> list[str]:
    text = (text or "").lower()
    tokens = _ASCII_WORD.findall(text)
    for run in _CJK_RUN.findall(text):
        if len(run) == 1:
            tokens.append(run)
        else:
            tokens.extend(run[i:i + 2] for i in range(len(run) - 1))
    return tokens


class KnowledgeBase:
    def __init__(self, path: str | Path | None = None, entries: list[dict] | None = None) -> None:
        if entries is not None:
            self.entries = entries
        else:
            self.entries = json.loads(Path(path or DATA_PATH).read_text(encoding="utf-8"))
        self._docs = [self._doc_tokens(e) for e in self.entries]
        self._df: dict[str, int] = {}
        for toks in self._docs:
            for t in set(toks):
                self._df[t] = self._df.get(t, 0) + 1
        self._n = len(self.entries)
        self._avgdl = sum(len(d) for d in self._docs) / max(1, self._n)

    @staticmethod
    def _doc_tokens(entry: dict) -> list[str]:
        # 关键词重复 2 次加权；问题权重高于答案
        parts = [entry["question"], entry["question"], entry["category"], entry["answer"]]
        parts += [" ".join(entry.get("keywords", []))] * 2
        return tokenize(" ".join(parts))

    def _idf(self, term: str) -> float:
        df = self._df.get(term, 0)
        return math.log(1 + (self._n - df + 0.5) / (df + 0.5))

    def _bm25(self, query_tokens: list[str], idx: int) -> float:
        doc = self._docs[idx]
        dl = len(doc)
        k1, b = 1.5, 0.75
        score = 0.0
        tf_map: dict[str, int] = {}
        for t in doc:
            tf_map[t] = tf_map.get(t, 0) + 1
        for q in set(query_tokens):
            tf = tf_map.get(q, 0)
            if tf:
                score += self._idf(q) * (tf * (k1 + 1)) / (tf + k1 * (1 - b + b * dl / self._avgdl))
        return score

    def search(self, query: str, top_k: int = 3, category: str | None = None,
               min_score: float = 0.5) -> list[dict]:
        q = (query or "").strip()
        if not q:
            return []
        q_tokens = tokenize(q)
        results = []
        for idx, entry in enumerate(self.entries):
            if category and entry["category"] != category:
                continue
            score = self._bm25(q_tokens, idx)
            # 显式命中关键词直接加权（用户原话里出现"运费""发票"等）
            kw_hits = [k for k in entry.get("keywords", []) if k and k in q]
            score += 1.2 * len(kw_hits)
            if score >= min_score:
                results.append({"entry": entry, "score": round(score, 3), "keyword_hits": kw_hits})
        results.sort(key=lambda x: -x["score"])
        return results[:top_k]

    def best(self, query: str, **kwargs) -> dict | None:
        res = self.search(query, top_k=1, **kwargs)
        return res[0] if res else None