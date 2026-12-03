"""RAG 引擎编排层：把解析、向量化、混合检索、带引用生成串成一条流水线。

用法：
    engine = RAGEngine()
    engine.ingest_text("手册.txt", "……")
    answer = engine.ask("如何申请报销?")
"""

from __future__ import annotations

import pickle
from pathlib import Path

from .answer import AnswerGenerator, AnswerResult
from .embedder import SimpleEmbedder
from .parser import Chunk, DocumentParser
from .retriever import HybridRetriever, RetrievalResult
from .vectorstore import VectorStore


class RAGEngine:
    """端到端 RAG 引擎：灌库 -> 提问 -> 带引用回答。"""

    def __init__(
        self,
        chunk_size: int = 120,
        overlap: int = 30,
        min_confidence: float = 0.30,
    ):
        self.parser = DocumentParser(chunk_size=chunk_size, overlap=overlap, page_size=200)
        self.embedder = SimpleEmbedder()
        self.store = VectorStore()
        self.retriever = HybridRetriever(self.embedder, self.store)
        self.generator = AnswerGenerator(min_confidence=min_confidence)
        self.chunks: list[Chunk] = []
        self._vectors: dict[str, dict[int, float]] = {}

    def ingest_text(self, doc_name: str, text: str, doc_id: str | None = None) -> int:
        """灌入文本，返回新增的 chunk 数。"""
        before = len(self.chunks)
        for chunk in self.parser.parse_text(text, doc_id or doc_name, doc_name):
            self.chunks.append(chunk)
        self._reindex()
        return len(self.chunks) - before

    def ingest_file(self, path: str | Path) -> int:
        """灌入 txt / md 文件，返回新增的 chunk 数。"""
        path = Path(path)
        before = len(self.chunks)
        self.chunks.extend(self.parser.parse_file(path))
        self._reindex()
        return len(self.chunks) - before

    def _reindex(self) -> None:
        """语料变化后重训 TF-IDF 并重建两路索引（教学实现，追求正确性）。"""
        if not self.chunks:
            return
        self.embedder.fit([c.text for c in self.chunks])
        self.store = VectorStore()
        self.retriever = HybridRetriever(self.embedder, self.store)
        self._vectors = {}
        for chunk in self.chunks:
            vector = self.embedder.encode(chunk.text)
            self._vectors[chunk.chunk_id] = vector
            self.retriever.add_chunk(chunk, vector)

    def ask(
        self, query: str, top_k: int = 5, min_confidence: float | None = None
    ) -> tuple[AnswerResult, list[RetrievalResult]]:
        """提问：先检索再生成，返回答案和检索证据。"""
        if not self.chunks:
            empty = AnswerResult(
                answer="知识库为空，请先灌入文档后再提问。", refused=True, confidence=0.0
            )
            return empty, []
        hits = self.retriever.retrieve(query, top_k=top_k)
        answer = self.generator.generate(query, hits, min_confidence=min_confidence)
        return answer, hits

    def stats(self) -> dict:
        """查看引擎规模：文档数、片段数、词表维度。"""
        doc_ids = {c.doc_id for c in self.chunks}
        return {
            "documents": len(doc_ids),
            "chunks": len(self.chunks),
            "vocab_size": self.embedder.dimension,
        }

    def save_index(self, path: str | Path) -> Path:
        """持久化索引（含 embedder 词表与所有向量）。"""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("wb") as f:
            pickle.dump(
                {
                    "embedder": self.embedder,
                    "chunks": self.chunks,
                    "vectors": self._vectors,
                },
                f,
            )
        return path

    def load_index(self, path: str | Path) -> None:
        """重新加载索引，无需重新解析原始文档。"""
        with Path(path).open("rb") as f:
            data = pickle.load(f)
        self.embedder = data["embedder"]
        self.chunks = data["chunks"]
        self._vectors = data["vectors"]
        self.store = VectorStore()
        self.retriever = HybridRetriever(self.embedder, self.store)
        for chunk in self.chunks:
            self.retriever.add_chunk(chunk, self._vectors[chunk.chunk_id])
