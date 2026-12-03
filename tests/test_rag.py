"""ragflow-core 单元测试：覆盖切块重叠、向量化、检索、RRF、引用与拒答。

运行：python -m unittest discover -s tests -v
"""

import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.answer import AnswerGenerator  # noqa: E402
from src.embedder import SimpleEmbedder, tokenize  # noqa: E402
from src.parser import DocumentParser  # noqa: E402
from src.rag import RAGEngine  # noqa: E402
from src.retriever import HybridRetriever  # noqa: E402
from src.vectorstore import VectorStore  # noqa: E402

DOCS = {
    "报销制度.txt": "差旅报销需在出差结束后三十天内提交报销单，需附交通票据、住宿发票和行程单。报销单经部门负责人审批后提交财务。",
    "运维手册.txt": "CPU 使用率连续五分钟超过 85% 触发一级告警，内存超过 90% 触发二级告警。告警推送到值班群。",
    "产品手册.md": "## 部署方式\n平台支持公有云 SaaS 和私有化离线部署两种模式，离线部署需要 Kubernetes 1.24 以上版本。",
}


class TestParser(unittest.TestCase):
    def test_chunk_overlap(self):
        parser = DocumentParser(chunk_size=100, overlap=20)
        text = "汉字" * 125  # 250 字符
        chunks = parser.parse_text(text, "d1", "测试.txt")
        self.assertEqual(len(chunks), 3)
        self.assertEqual(chunks[0].char_start, 0)
        self.assertEqual(chunks[0].char_end, 100)
        # 相邻 chunk 应重叠 20 个字符
        self.assertEqual(chunks[0].char_end - chunks[1].char_start, 20)
        self.assertEqual(chunks[1].char_end - chunks[2].char_start, 20)
        self.assertEqual(chunks[2].char_end, 250)

    def test_source_metadata(self):
        parser = DocumentParser(chunk_size=50, overlap=10, page_size=40)
        chunks = parser.parse_text("第一段内容。" * 10 + "\n\n第二段内容。", "d1", "手册.txt")
        self.assertTrue(all(c.doc_id == "d1" for c in chunks))
        self.assertTrue(all(c.page >= 1 for c in chunks))
        self.assertIn("手册.txt", chunks[0].source_label)
        self.assertIn("p.", chunks[0].source_label)
        self.assertGreater(max(c.paragraph for c in chunks), 1)

    def test_markdown_heading_split(self):
        parser = DocumentParser(chunk_size=80, overlap=10)
        text = "## 部署方式\n支持离线部署。\n\n## 权限管理\n管理员分配角色。"
        chunks = parser.parse_markdown(text, "d2", "产品.md")
        self.assertGreaterEqual(max(c.paragraph for c in chunks), 2)
        self.assertTrue(any("部署方式" in c.text for c in chunks))


class TestEmbedder(unittest.TestCase):
    def test_tokenize_chinese_bigram(self):
        tokens = tokenize("离线部署")
        self.assertIn("离", tokens)
        self.assertIn("线", tokens)
        self.assertIn("离线", tokens)

    def test_encode_is_normalized(self):
        embedder = SimpleEmbedder().fit(["差旅报销需要发票", "CPU 告警阈值配置"])
        vec = embedder.encode("差旅报销发票")
        self.assertTrue(vec)
        self.assertAlmostEqual(sum(v * v for v in vec.values()), 1.0, places=6)
        self.assertEqual(vec, embedder.encode("差旅报销发票"))  # 结果稳定

    def test_pickle_roundtrip(self):
        embedder = SimpleEmbedder().fit(["告警阈值配置", "报销发票审核"])
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "embedder.pkl"
            embedder.save(path)
            loaded = SimpleEmbedder.load(path)
        self.assertEqual(loaded.dimension, embedder.dimension)
        self.assertEqual(loaded.encode("告警阈值"), embedder.encode("告警阈值"))


class TestVectorStore(unittest.TestCase):
    def test_cosine_and_topk(self):
        store = VectorStore()
        store.add("a", {0: 1.0}, "A")
        store.add("b", {0: 0.9, 1: 0.436}, "B")
        store.add("c", {1: 1.0}, "C")  # 与查询正交，应被过滤
        hits = store.search({0: 1.0}, top_k=3)
        self.assertEqual([h.chunk_id for h in hits], ["a", "b"])
        self.assertAlmostEqual(hits[0].score, 1.0, places=6)
        self.assertLess(hits[1].score, hits[0].score)
        self.assertEqual(store.search({0: 1.0}, top_k=0), [])


class TestRetriever(unittest.TestCase):
    def test_rrf_fusion(self):
        fused = HybridRetriever.fuse([["a", "b", "c"], ["a", "b", "d"]], k=60)
        # a / b 都被两路召回，但 a 名次更高，融合分也更高
        self.assertGreater(fused["a"], fused["b"])
        self.assertGreater(fused["b"], fused["c"])
        self.assertAlmostEqual(fused["c"], 1 / 63, places=6)  # c 在第一路排第 3

    def test_hybrid_retrieval(self):
        engine = RAGEngine(chunk_size=100, overlap=20)
        for name, text in DOCS.items():
            engine.ingest_text(name, text)
        hits = engine.retriever.retrieve("CPU 告警阈值是多少", top_k=3)
        self.assertTrue(hits)
        self.assertIn("运维手册", hits[0].chunk.doc_name)
        self.assertGreater(hits[0].rrf_score, 0)
        self.assertIsNotNone(hits[0].keyword_rank)


class TestAnswerGenerator(unittest.TestCase):
    def setUp(self):
        self.engine = RAGEngine(chunk_size=100, overlap=20, min_confidence=0.30)
        for name, text in DOCS.items():
            self.engine.ingest_text(name, text)

    def test_citation_generation(self):
        answer, hits = self.engine.ask("差旅报销需要哪些材料", top_k=3)
        self.assertFalse(answer.refused)
        self.assertIn("[来源1]", answer.answer)
        self.assertTrue(answer.citations)
        self.assertTrue(any("报销制度.txt" in c for c in answer.citations))
        self.assertTrue(1 <= len(hits) <= 3)

    def test_refusal_low_confidence(self):
        answer, _ = self.engine.ask("今天北京天气怎么样", top_k=3)
        self.assertTrue(answer.refused)
        self.assertIn("无法回答", answer.answer)
        self.assertEqual(answer.citations, [])

    def test_empty_knowledge_base(self):
        empty = RAGEngine()
        answer, hits = empty.ask("任意问题")
        self.assertTrue(answer.refused)
        self.assertEqual(hits, [])

    def test_min_confidence_override(self):
        results = self.engine.retriever.retrieve("差旅报销", top_k=3)
        gen = AnswerGenerator(min_confidence=0.30)
        normal = gen.generate("差旅报销", results)
        strict = gen.generate("差旅报销", results, min_confidence=1.0)
        self.assertFalse(normal.refused)
        self.assertTrue(strict.refused)


class TestPersistence(unittest.TestCase):
    def test_index_save_and_load(self):
        engine = RAGEngine(chunk_size=100, overlap=20, min_confidence=0.30)
        for name, text in DOCS.items():
            engine.ingest_text(name, text)
        expected = engine.ask("CPU 告警阈值", top_k=3)[0].answer
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "rag.pkl"
            engine.save_index(path)
            loaded = RAGEngine()
            loaded.load_index(path)
        self.assertEqual(loaded.stats()["chunks"], engine.stats()["chunks"])
        self.assertEqual(loaded.ask("CPU 告警阈值", top_k=3)[0].answer, expected)


if __name__ == "__main__":
    unittest.main()
