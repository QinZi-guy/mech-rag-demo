# -*- coding: utf-8 -*-
"""
eval_recall.py —— 检索命中率评估（Recall@K）

用法：
    python eval/eval_recall.py --pdf 手册.pdf                # 只测关键词检索（不花钱）
    python eval/eval_recall.py --pdf 手册.pdf --mode hybrid  # 混合检索（语义路要调 Embedding API）
    python eval/eval_recall.py --pdf 手册.pdf --mode semantic

判定标准：一题的 expected_keywords 全部出现在 top_k 检索结果的拼接文本里，
就算命中。Recall@K = 命中题数 / 总题数。

环境变量：语义/混合模式需要 DASHSCOPE_API_KEY（百炼），从环境变量读，不写死。
"""

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from chunking import extract_chunks_with_pages
from retriever import search_chunks


def load_questions(path):
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    return data["questions"]


def is_hit(hits, expected_keywords):
    """expected_keywords 全部出现在检索结果拼接文本里才算命中。"""
    joined = "\n".join(h["chunk"] for h in hits)
    return all(kw in joined for kw in expected_keywords)


def recall_at_k(questions, retrieve_fn, top_k=3):
    """跑完整套题，返回 (Recall@K, 逐题明细)。"""
    details = []
    hit_count = 0
    for q in questions:
        hits = retrieve_fn(q["question"], top_k)
        hit = is_hit(hits, q["expected_keywords"])
        hit_count += 1 if hit else 0
        details.append({
            "id": q["id"],
            "question": q["question"],
            "hit": hit,
            "pages": [h.get("page") for h in hits],
            "verified": q.get("verified", False),
        })
    recall = hit_count / len(questions) if questions else 0.0
    return recall, details


def make_retriever(mode, chunks, pages):
    """按模式返回 retrieve_fn(question, top_k) -> hits（每项含 chunk/page）。"""
    def keyword(question, top_k):
        return [
            {"chunk": h["chunk"], "index": h["index"], "page": pages[h["index"]]}
            for h in search_chunks(question, chunks, top_k=top_k)
        ]

    if mode == "keyword":
        return keyword

    # 语义 / 混合：需要百炼 Key 建向量库
    import vector_store
    from hybrid_search import rrf_fuse

    api_key = os.getenv("DASHSCOPE_API_KEY")
    if not api_key:
        raise SystemExit("语义/混合模式需要环境变量 DASHSCOPE_API_KEY")
    collection, _ = vector_store.build_collection(
        chunks, api_key, pages=pages, source_name="eval"
    )
    embed_client = vector_store.make_embedding_client(api_key)

    def semantic(question, top_k):
        return vector_store.semantic_search(
            collection, embed_client, question, top_k=top_k
        )

    if mode == "semantic":
        return semantic

    def hybrid(question, top_k):
        pool = max(top_k * 3, 10)
        return rrf_fuse(
            [semantic(question, pool), keyword(question, pool)], top_k=top_k
        )

    return hybrid


def main():
    parser = argparse.ArgumentParser(description="mech-rag-demo 检索命中率评估")
    parser.add_argument("--pdf", required=True, help="要评估的手册 PDF 路径")
    parser.add_argument("--mode", choices=["keyword", "semantic", "hybrid"],
                        default="keyword")
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--questions",
                        default=os.path.join(os.path.dirname(__file__), "questions.json"))
    args = parser.parse_args()

    with open(args.pdf, "rb") as f:
        chunks, pages, page_count = extract_chunks_with_pages(f.read())
    print(f"文档 {page_count} 页，切成 {len(chunks)} 块")

    questions = load_questions(args.questions)
    unverified = sum(1 for q in questions if not q.get("verified"))
    if unverified:
        print(f"提醒：{unverified}/{len(questions)} 题还没对照手册核对，"
              "数字只作参考")

    retrieve_fn = make_retriever(args.mode, chunks, pages)
    recall, details = recall_at_k(questions, retrieve_fn, top_k=args.top_k)

    for d in details:
        mark = "✅" if d["hit"] else "❌"
        print(f"{mark} [{d['id']:>2}] {d['question']}  命中页: {d['pages']}")
    print(f"\n模式 {args.mode} · Recall@{args.top_k} = "
          f"{sum(d['hit'] for d in details)}/{len(details)} = {recall:.1%}")


if __name__ == "__main__":
    main()
