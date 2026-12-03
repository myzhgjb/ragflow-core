"""文档解析与切块：把 txt / md 变成带来源信息的 Chunk。

真实 RAG 系统第一步就是"解析 + 切块"。这里刻意保留三个工程细节：
1. 滑动窗口带重叠（overlap），避免句子被硬切断丢失语义；
2. 每个 chunk 记录来源页码与段落号，回答时可以精确引用；
3. md 文档识别标题作为分节，txt 按空行分段，页码按字符偏移推算。
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path


@dataclass
class Chunk:
    """一个可检索的文本片段，携带精确来源信息。"""

    chunk_id: str
    doc_id: str
    doc_name: str
    text: str
    page: int
    paragraph: int
    char_start: int
    char_end: int

    @property
    def source_label(self) -> str:
        """人类可读的来源标签，用于回答中的引用标注。"""
        return f"{self.doc_name} p.{self.page} 段{self.paragraph}"


class DocumentParser:
    """文档切块器：按段落切分，再在段落内做带重叠的滑动窗口。"""

    def __init__(self, chunk_size: int = 120, overlap: int = 30, page_size: int = 400):
        if chunk_size <= 0:
            raise ValueError("chunk_size 必须为正整数")
        if overlap < 0 or overlap >= chunk_size:
            raise ValueError("overlap 必须 >=0 且小于 chunk_size")
        self.chunk_size = chunk_size
        self.overlap = overlap
        self.page_size = page_size  # 模拟页码：每 page_size 个字符算一页

    def parse_text(self, text: str, doc_id: str, doc_name: str) -> list[Chunk]:
        """解析纯文本，返回带来源的 chunk 列表。"""
        chunks: list[Chunk] = []
        # 空行分段；用游标查找段落偏移，避免重复段落被定位到同一位置
        cursor = 0
        paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
        for para_no, para in enumerate(paragraphs, start=1):
            offset = text.find(para, cursor)
            if offset < 0:
                offset = cursor
            cursor = offset + len(para)
            page = offset // self.page_size + 1
            step = self.chunk_size - self.overlap
            start = 0
            while start < len(para):
                end = min(start + self.chunk_size, len(para))
                piece = para[start:end].strip()
                if piece:
                    chunks.append(
                        Chunk(
                            chunk_id=f"{doc_id}-p{page}-s{para_no}-{len(chunks) + 1}",
                            doc_id=doc_id,
                            doc_name=doc_name,
                            text=piece,
                            page=page,
                            paragraph=para_no,
                            char_start=offset + start,
                            char_end=offset + end,
                        )
                    )
                if end >= len(para):
                    break
                start += step
        return chunks

    def parse_markdown(self, text: str, doc_id: str, doc_name: str) -> list[Chunk]:
        """解析 markdown：标题行作为强制分段边界，其余按空行处理。"""
        # 在每个 markdown 标题前插入空行，令标题独立成段
        normalized = re.sub(r"(?m)^(#{1,6}\s.+)$", r"\n\n\1\n\n", text)
        return self.parse_text(normalized, doc_id, doc_name)

    def parse_file(self, path: str | Path) -> list[Chunk]:
        """按文件后缀自动选择解析器。"""
        path = Path(path)
        text = path.read_text(encoding="utf-8")
        doc_id = path.stem
        if path.suffix.lower() in {".md", ".markdown"}:
            return self.parse_markdown(text, doc_id, path.name)
        if path.suffix.lower() in {".txt", ".text"}:
            return self.parse_text(text, doc_id, path.name)
        raise ValueError(f"不支持的文件类型: {path.suffix}")
