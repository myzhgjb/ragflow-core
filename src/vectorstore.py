"""内存向量库：余弦相似度 + top-k 检索。

向量用稀疏字典表示，只遍历查询向量中非零的维度做点积，
在中小规模语料上比稠密矩阵更快，也更适合教学演示。
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any


@dataclass
class SearchHit:
    """一次向量检索的命中结果。"""

    chunk_id: str
    score: float
    payload: Any


class VectorStore:
    """简易向量库：加向量、按余弦相似度取 top-k。"""

    def __init__(self) -> None:
        self._vectors: dict[str, dict[int, float]] = {}
        self._payloads: dict[str, Any] = {}

    def __len__(self) -> int:
        return len(self._vectors)

    def add(self, chunk_id: str, vector: dict[int, float], payload: Any = None) -> None:
        self._vectors[chunk_id] = dict(vector)
        self._payloads[chunk_id] = payload

    def add_many(
        self, vectors: list[tuple[str, dict[int, float], Any]]
    ) -> None:
        for chunk_id, vector, payload in vectors:
            self.add(chunk_id, vector, payload)

    @staticmethod
    def cosine(a: dict[int, float], b: dict[int, float]) -> float:
        """余弦相似度；向量已归一化时即点积。"""
        if not a or not b:
            return 0.0
        # 只遍历较短的向量，减少计算量
        small, large = (a, b) if len(a) <= len(b) else (b, a)
        dot = sum(w * large.get(i, 0.0) for i, w in small.items())
        na = math.sqrt(sum(w * w for w in a.values()))
        nb = math.sqrt(sum(w * w for w in b.values()))
        if na == 0 or nb == 0:
            return 0.0
        return dot / (na * nb)

    def search(self, query_vec: dict[int, float], top_k: int = 5) -> list[SearchHit]:
        """返回相似度最高的 top_k 条，过滤零分结果。"""
        if top_k <= 0:
            return []
        hits = [
            SearchHit(chunk_id=cid, score=self.cosine(query_vec, vec), payload=self._payloads[cid])
            for cid, vec in self._vectors.items()
        ]
        hits = [h for h in hits if h.score > 0]
        hits.sort(key=lambda h: (-h.score, h.chunk_id))
        return hits[:top_k]
