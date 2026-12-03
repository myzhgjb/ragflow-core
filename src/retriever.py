"""混合检索：关键词倒排 + 向量相似度，用 RRF 倒数排名融合。

单靠向量会漏掉精确术语（如错误码、配置项），单靠关键词又无法理解同义表述。
RRF（Reciprocal Rank Fusion）不比较原始分数，只融合排名，
因此两条召回通路的分数尺度不必对齐，工程上非常实用。
"""

from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass
from typing import Any

from .embedder import SimpleEmbedder, tokenize
from .parser import Chunk
from .vectorstore import VectorStore

RRF_K = 60  # RRF 平滑常数，越大越弱化头部名次的差距


@dataclass
class RetrievalResult:
    """融合后的检索结果，同时保留两路原始分数便于解释。"""

    chunk: Chunk
    rrf_score: float
    keyword_score: float
    vector_score: float
    keyword_rank: int | None
    vector_rank: int | None


class HybridRetriever:
    """关键词 + 向量双路召回，RRF 融合排序。"""

    def __init__(self, embedder: SimpleEmbedder, store: VectorStore):
        self.embedder = embedder
        self.store = store
        self._inverted: dict[str, dict[str, float]] = defaultdict(dict)
        self._chunks: dict[str, Chunk] = {}

    def add_chunk(self, chunk: Chunk, vector: dict[int, float]) -> None:
        """同时写入关键词索引与向量库。"""
        self._chunks[chunk.chunk_id] = chunk
        counts: dict[str, float] = defaultdict(float)
        for token in tokenize(chunk.text):
            counts[token] += 1.0
        for token, tf in counts.items():
            self._inverted[token][chunk.chunk_id] = 1.0 + math.log(tf)
        self.store.add(chunk.chunk_id, vector, chunk)

    @staticmethod
    def fuse(rankings: list[list[str]], k: int = RRF_K) -> dict[str, float]:
        """RRF 融合：score(d) = Σ 1/(k + rank(d))。"""
        scores: dict[str, float] = defaultdict(float)
        for ranking in rankings:
            for rank, doc_id in enumerate(ranking, start=1):
                scores[doc_id] += 1.0 / (k + rank)
        return dict(scores)

    def _keyword_search(self, query: str, limit: int) -> list[tuple[str, float]]:
        tokens = set(tokenize(query))
        if not tokens:
            return []
        scores: dict[str, float] = defaultdict(float)
        for token in tokens:
            idf = 1.0
            idx = self.embedder.vocab.get(token)
            if idx is not None and idx < len(self.embedder.idf):
                idf = self.embedder.idf[idx]
            for chunk_id, weight in self._inverted.get(token, {}).items():
                scores[chunk_id] += weight * idf
        # 归一化到 0~1，表示查询词被该片段覆盖的程度
        ranked = sorted(
            ((cid, min(1.0, score / len(tokens))) for cid, score in scores.items()),
            key=lambda kv: (-kv[1], kv[0]),
        )
        return ranked[:limit]

    def retrieve(self, query: str, top_k: int = 5) -> list[RetrievalResult]:
        """执行双路召回并融合，返回 top_k 结果。"""
        if top_k <= 0:
            return []
        limit = max(top_k * 2, 6)

        kw_hits = self._keyword_search(query, limit)
        vec_hits = self.store.search(self.embedder.encode(query), top_k=limit)

        kw_rank = {cid: i for i, (cid, _) in enumerate(kw_hits, start=1)}
        vec_rank = {hit.chunk_id: i for i, hit in enumerate(vec_hits, start=1)}
        fused = self.fuse([[cid for cid, _ in kw_hits], [h.chunk_id for h in vec_hits]])

        kw_score = {cid: score for cid, score in kw_hits}
        vec_score = {h.chunk_id: h.score for h in vec_hits}

        results: list[RetrievalResult] = []
        for chunk_id, rrf in sorted(
            fused.items(), key=lambda kv: (-kv[1], kv[0])
        ):
            chunk = self._chunks.get(chunk_id)
            if chunk is None:
                continue
            results.append(
                RetrievalResult(
                    chunk=chunk,
                    rrf_score=round(rrf, 6),
                    keyword_score=round(kw_score.get(chunk_id, 0.0), 4),
                    vector_score=round(vec_score.get(chunk_id, 0.0), 4),
                    keyword_rank=kw_rank.get(chunk_id),
                    vector_rank=vec_rank.get(chunk_id),
                )
            )
        return results[:top_k]
