"""带引用的答案生成：只基于检索片段作答，证据不足就拒答。

这是 RAG 与普通"自由生成"的关键区别：答案必须能追溯到原文，
每个结论后面强制带 [来源N] 标注；检索置信度低于阈值时明确拒答，
而不是编造内容。
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from .embedder import tokenize
from .retriever import RetrievalResult

_SENTENCE_RE = re.compile(r"[^。！？；\n]+[。！？；]?")


@dataclass
class AnswerResult:
    """生成结果：答案正文、引用列表、是否拒答、置信度。"""

    answer: str
    citations: list[str] = field(default_factory=list)
    refused: bool = False
    confidence: float = 0.0


class AnswerGenerator:
    """基于检索片段拼装答案，强制引用 + 低置信度拒答。"""

    def __init__(self, min_confidence: float = 0.30, max_sources: int = 3):
        if not 0 <= min_confidence <= 1:
            raise ValueError("min_confidence 必须在 0~1 之间")
        self.min_confidence = min_confidence
        self.max_sources = max_sources

    @staticmethod
    def _confidence(results: list[RetrievalResult]) -> float:
        """综合关键词覆盖度与向量相似度，取最强证据作为置信度。"""
        if not results:
            return 0.0
        return max(
            0.6 * r.keyword_score + 0.4 * r.vector_score for r in results
        )

    @staticmethod
    def _pick_sentences(text: str, query_tokens: set[str]) -> list[str]:
        """只挑命中查询词的句子；宁可少答，也不把无关原文塞进答案。"""
        sentences = [s.strip() for s in _SENTENCE_RE.findall(text) if s.strip()]
        hit = [s for s in sentences if any(t in s for t in query_tokens if len(t) >= 2)]
        return hit[:2]

    def generate(
        self, query: str, results: list[RetrievalResult], min_confidence: float | None = None
    ) -> AnswerResult:
        """根据检索结果生成带引用答案；证据不足时返回拒答。"""
        threshold = self.min_confidence if min_confidence is None else min_confidence
        confidence = self._confidence(results)
        if not results or confidence < threshold:
            return AnswerResult(
                answer=(
                    "抱歉，知识库中未找到足够可靠的相关内容，无法回答该问题。\n"
                    "建议换一种表述，或先补充相关文档。"
                ),
                refused=True,
                confidence=round(confidence, 4),
            )

        query_tokens = set(tokenize(query))
        lines: list[str] = []
        citations: list[str] = []
        # 只引用真正贡献了答案句子的来源，避免"挂羊头卖狗肉"式引用
        for i, result in enumerate(results[: self.max_sources], start=1):
            label = f"[来源{i}]"
            chunk = result.chunk
            sentences = self._pick_sentences(chunk.text, query_tokens)
            if not sentences:
                continue
            for sentence in sentences:
                lines.append(f"- {label} {sentence}")
            citations.append(f"{label} {chunk.source_label}")
        if not lines:
            first = results[0].chunk
            lines.append(f"- [来源1] {first.text}")
            citations.append(f"[来源1] {first.source_label}")

        answer = "\n".join(
            [f"根据知识库中的 {len(citations)} 条相关资料：", *lines]
        )
        return AnswerResult(
            answer=answer,
            citations=citations,
            refused=False,
            confidence=round(confidence, 4),
        )
