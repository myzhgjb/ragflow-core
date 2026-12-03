"""CLI 演示入口：一条命令跑通"灌库 -> 提问 -> 带引用回答 -> 拒答"。

用法：
  python -m src.cli demo     # 完整演示
  python -m src.cli stats    # 查看当前索引规模
"""

from __future__ import annotations

import sys
from pathlib import Path

from .rag import RAGEngine

INDEX_PATH = Path(__file__).resolve().parent.parent / "index" / "rag.pkl"

DOCS = {
    "星云协作平台产品手册.md": """# 星云协作平台产品手册

## 产品概述
星云协作平台是企业级知识协同工具，支持文档协作、任务管理与团队空间。

## 部署方式
平台支持公有云 SaaS 和私有化离线部署两种模式。离线部署需要 Kubernetes 1.24 以上版本，
并准备至少 4 核 8G 的服务器资源。部署包包含完整的镜像与离线安装包。

## 权限管理
空间管理员可以分配成员角色，包括所有者、编辑者和只读成员三种权限。
""",
    "运维值班手册.txt": """运维值班手册

服务重启流程：先执行 systemctl stop nebula-api，等待十秒后再执行 systemctl start nebula-api，
重启后需检查 /var/log/nebula/api.log 日志中是否有异常堆栈。

告警阈值配置：CPU 使用率连续五分钟超过 85% 触发一级告警，内存使用率超过 90% 触发二级告警。
告警通过企业微信机器人推送到值班群。

备份策略：每天凌晨两点执行全量备份，备份文件保留三十天，每周进行一次恢复演练。
""",
    "财务报销制度.txt": """财务报销制度

差旅报销流程：出差结束后三十天内提交报销单，需附往返交通票据、住宿发票和行程单。
报销单经部门负责人审批后提交财务，财务在五个工作日内完成审核与打款。

发票要求：增值税普通发票需填写公司全称与税号，电子发票需提供 PDF 原件，截图不予受理。
住宿费超标部分需附情况说明并由分管副总审批。

借款与还款：员工借款需在出差返回后十五天内核销，逾期未核销将从薪资中扣回。
""",
}

QUESTIONS = [
    "差旅报销需要提交哪些材料？",
    "CPU 使用率超过多少会触发告警？",
    "平台是否支持私有化离线部署？",
    "今天北京天气怎么样？",
]


def demo() -> None:
    print("=" * 64)
    print("RAG Engine mini 核心能力演示：解析 / 向量 / 混合检索 / 带引用回答")
    print("=" * 64)

    # 1) 灌入三篇内部文档
    print("\n[1] 灌入三篇内部文档，自动切块并建立索引")
    engine = RAGEngine(chunk_size=100, overlap=25, min_confidence=0.30)
    for name, content in DOCS.items():
        n = engine.ingest_text(name, content)
        print(f"  {name:<24} 新增 {n} 个 chunk")
    stats = engine.stats()
    print(f"  合计: {stats['documents']} 篇文档 / {stats['chunks']} 个片段 / 词表 {stats['vocab_size']} 维")

    # 2) 逐题提问，展示检索证据与引用
    print("\n[2] 提问并生成带引用的答案")
    for idx, question in enumerate(QUESTIONS, start=1):
        answer, hits = engine.ask(question, top_k=3)
        print(f"\n  Q{idx}: {question}")
        print(f"  置信度: {answer.confidence:.3f}  拒答: {'是' if answer.refused else '否'}")
        for line in answer.answer.splitlines():
            print(f"    {line}")
        if not answer.refused and hits:
            best = hits[0]
            print(
                f"    [检索证据] 关键词={best.keyword_score:.3f} "
                f"向量={best.vector_score:.3f} RRF={best.rrf_score:.4f}"
            )
        for citation in answer.citations:
            print(f"    {citation}")

    # 3) 索引持久化与重新加载
    print("\n[3] 索引 pickle 持久化，重新加载后答案保持一致")
    engine.save_index(INDEX_PATH)
    reloaded = RAGEngine()
    reloaded.load_index(INDEX_PATH)
    answer2, _ = reloaded.ask(QUESTIONS[0], top_k=3)
    print(f"  索引文件: {INDEX_PATH}")
    print(f"  重载后文档数: {reloaded.stats()['documents']}  片段数: {reloaded.stats()['chunks']}")
    print(f"  重载后答案一致: {answer2.answer == engine.ask(QUESTIONS[0], top_k=3)[0].answer}")


def main() -> None:
    cmd = sys.argv[1] if len(sys.argv) > 1 else "demo"
    if cmd == "demo":
        demo()
    elif cmd == "stats":
        if INDEX_PATH.exists():
            engine = RAGEngine()
            engine.load_index(INDEX_PATH)
            print(engine.stats())
        else:
            print("尚未生成索引，请先运行 python -m src.cli demo")
    else:
        print(__doc__)


if __name__ == "__main__":
    main()
