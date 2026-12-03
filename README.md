# ragflow-core — RAG 引擎核心实现（文档解析 + 向量检索 + 带引用回答）

> 用 Python 标准库复刻 RAGFlow 的四项核心能力：**文档解析切块 / 向量化 / 混合检索 / 带引用生成**。零第三方依赖，开箱即跑。

本项目是「AI 企业提效开源项目拆解」系列的知识库篇。它不追求复刻 RAGFlow 的全量功能，而是把最值得学习的架构内核抽出来，做成一个人人能读懂、能运行、能改的完整实现。

## 一、它解决什么问题

| 痛点 | 本项目的解法 |
| --- | --- |
| 长文档直接塞给模型会超限、语义被切断 | `DocumentParser` 按段落切块 + 滑动窗口重叠，记录页码/段落号 |
| 没有 embedding 模型也能做语义检索 | `SimpleEmbedder` 用中文 bigram + TF-IDF 稀疏向量，可 pickle 持久化 |
| 纯向量检索漏掉错误码、配置项等精确术语 | `HybridRetriever` 关键词 + 向量双路召回，RRF 倒数排名融合 |
| 模型一本正经地胡编，答案无法溯源 | `AnswerGenerator` 强制 `[来源N]` 引用，证据不足直接拒答 |

## 二、核心架构

```
   txt / md 文档
        │
        ▼
  DocumentParser ──► Chunk(文本, 页码, 段落号, 字符区间)
        │
        ▼
  SimpleEmbedder ──► TF-IDF 稀疏向量（中文单字+bigram / 英文单词）
        │
        ├──► VectorStore ──► 余弦相似度 top-k ──┐
        │                                      ├─► RRF 融合 ─► AnswerGenerator
        └──► 关键词倒排索引 ──►  Coverage 召回 ─┘                    │
                                                              带 [来源N] 的答案
                                                              或"证据不足，拒答"
```

关键设计：

- **重叠窗口**：`chunk_size=100, overlap=25`，相邻片段共享 25 字符，避免句子被硬切。
- **可溯源**：每个 Chunk 带 `page` / `paragraph` / `char_start` / `char_end`，引用直接定位到"文件名 p.页 段N"。
- **RRF 融合**：`score(d) = Σ 1/(60 + rank(d))`，只融合排名不比较分数尺度，两路召回天然可组合。
- **保守生成**：只引用真正命中查询词的句子；置信度 `0.6×关键词覆盖 + 0.4×向量相似度` 低于 0.30 就拒答。

## 三、目录结构

```
ragflow/
├── src/
│   ├── __init__.py
│   ├── parser.py      # 文档解析：txt/md 切块、重叠窗口、来源信息
│   ├── embedder.py    # 纯标准库 TF-IDF 向量化 + pickle 持久化
│   ├── vectorstore.py # 余弦相似度检索、top-k
│   ├── retriever.py   # 关键词倒排 + 向量双路召回、RRF 融合
│   ├── answer.py      # 带引用答案拼装、低置信度拒答
│   ├── rag.py         # 引擎编排：灌库 / 提问 / 索引持久化
│   └── cli.py         # 命令行演示入口
├── tests/
│   ├── test_rag.py        # 14 项单元测试
│   └── make_screenshots.py # 截图生成脚本
├── screenshots/
│   ├── 01-cli-demo.png
│   └── 02-unit-tests.png
└── README.md
```

## 四、运行过程（本人实测，Windows + Python 3.13）

### 环境要求

仅 Python 3.8+，无需 pip 安装任何包。生成截图时才需要 Pillow（可选）。

### 步骤 1：运行核心能力演示

```bash
cd ragflow
python -m src.cli demo
```

实际输出见截图 `screenshots/01-cli-demo.png`：

![CLI 演示](screenshots/01-cli-demo.png)

演示依次验证四件事：

1. **灌库**：3 篇内部文档切出 13 个 chunk，词表 601 维
2. **带引用回答**：`差旅报销需要提交哪些材料？` → 返回 `[来源1] 财务报销制度.txt p.1 段2` 等精确引用
3. **低置信度拒答**：`今天北京天气怎么样？` → 置信度仅 0.205，明确回复"无法回答"
4. **索引持久化**：pickle 保存后重新加载，答案与原文完全一致

### 步骤 2：运行单元测试

```bash
python -m unittest discover -s tests -v
```

实际输出见截图 `screenshots/02-unit-tests.png`：

![单元测试](screenshots/02-unit-tests.png)

14 项测试覆盖切块重叠、来源元数据、markdown 标题分段、中文 bigram、向量归一化、pickle 往返、余弦 top-k、RRF 融合、混合检索、引用生成、拒答、空知识库、阈值覆盖、索引重载，全部通过：

```
Ran 14 tests in 0.035s

OK
```

### 步骤 3：查看已生成的索引

```bash
python -m src.cli stats
```

实测输出：

```
{'documents': 3, 'chunks': 13, 'vocab_size': 601}
```

### 步骤 4：重新生成截图（可选）

```bash
pip install pillow
python tests/make_screenshots.py
```

生成 `screenshots/01-cli-demo.png` 与 `screenshots/02-unit-tests.png`，字体使用 `C:/Windows/Fonts/msyh.ttc`，capture 时 `stderr=subprocess.STDOUT` 保证 unittest 输出完整。

## 五、接真实 Embedding 模型

`SimpleEmbedder` 的接口只有 `fit(corpus)` / `encode(text)`，替换成真实 embedding 只需实现同样接口：

```python
from src.rag import RAGEngine

engine = RAGEngine()
engine.embedder = MyEmbeddingModel()   # 实现 fit() 和 encode() 即可
engine.ingest_text("手册.txt", "文档正文...")
```

> 真实模型中 `encode()` 返回稠密向量（list[float]），需把 `VectorStore.cosine()` 的点积实现换成对应版本；其余流水线无需改动。

## 六、和原版 RAGFlow 的差距

这是教学向精简实现，刻意省略了：PDF/Word/OCR 解析、表格与图片理解、分布式向量库、多路召回重排序模型（rerank）、Web UI 与工作流编排、多租户权限。保留的是最核心的设计思想——**切块可溯源 + 混合召回 + 有证据才回答**。这些代码量约 500 行，适合作为理解 RAG 系统的入口。

## 七、许可

MIT — 可自由使用、修改、商用。
