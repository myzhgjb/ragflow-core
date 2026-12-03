"""纯标准库向量化器：中文 bigram + 英文单词的 TF-IDF 稀疏向量。

不依赖 sklearn / numpy：中文按"单字 + 相邻两字"切分，英文按单词切分，
用 TF-IDF 加权后做 L2 归一化，得到可直接算余弦相似度的稀疏字典向量。
整个对象可 pickle 持久化，保证重新加载后编码结果一致。
"""

from __future__ import annotations

import math
import pickle
import re
from collections import Counter
from pathlib import Path

# 英文/数字单词、中文单字
_TOKEN_RE = re.compile(r"[a-zA-Z0-9]+|[\u4e00-\u9fff]")


def tokenize(text: str) -> list[str]:
    """把文本切成 token：英文单词原样，中文额外生成相邻 bigram。"""
    parts = _TOKEN_RE.findall(text.lower())
    tokens: list[str] = []
    for i, part in enumerate(parts):
        tokens.append(part)
        # 中文单字与后一个中文字组成 bigram，保留一定词序信息
        if len(part) == 1 and i + 1 < len(parts) and len(parts[i + 1]) == 1:
            tokens.append(part + parts[i + 1])
    return tokens


class SimpleEmbedder:
    """可持久化的 TF-IDF 稀疏向量化器。"""

    def __init__(self, max_features: int = 4000):
        if max_features <= 0:
            raise ValueError("max_features 必须为正整数")
        self.max_features = max_features
        self.vocab: dict[str, int] = {}
        self.idf: list[float] = []
        self._fitted = False

    @property
    def dimension(self) -> int:
        return len(self.vocab)

    def fit(self, corpus: list[str]) -> "SimpleEmbedder":
        """根据语料构建词表与 IDF。"""
        if not corpus:
            raise ValueError("语料不能为空")
        df: Counter[str] = Counter()
        for doc in corpus:
            df.update(set(tokenize(doc)))
        n_docs = len(corpus)
        # 先按文档频率降序、再按字典序，保证词表顺序稳定可复现
        ordered = sorted(df.items(), key=lambda kv: (-kv[1], kv[0]))[: self.max_features]
        self.vocab = {token: idx for idx, (token, _) in enumerate(ordered)}
        self.idf = [math.log((1 + n_docs) / (1 + df[t])) + 1.0 for t, _ in ordered]
        self._fitted = True
        return self

    def encode(self, text: str) -> dict[int, float]:
        """把文本编码为归一化稀疏向量 {词表下标: 权重}。"""
        if not self._fitted:
            raise RuntimeError("请先调用 fit() 或 load()")
        tf = Counter(tokenize(text))
        vec: dict[int, float] = {}
        for token, count in tf.items():
            idx = self.vocab.get(token)
            if idx is None:
                continue
            vec[idx] = (1.0 + math.log(count)) * self.idf[idx]
        norm = math.sqrt(sum(v * v for v in vec.values()))
        if norm > 0:
            vec = {k: v / norm for k, v in vec.items()}
        return vec

    def save(self, path: str | Path) -> Path:
        """pickle 持久化，供下次直接 load 复用。"""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("wb") as f:
            pickle.dump(self, f)
        return path

    @classmethod
    def load(cls, path: str | Path) -> "SimpleEmbedder":
        with Path(path).open("rb") as f:
            obj = pickle.load(f)
        if not isinstance(obj, cls):
            raise TypeError("持久化文件不是 SimpleEmbedder 对象")
        return obj
