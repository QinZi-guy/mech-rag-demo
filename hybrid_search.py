# -*- coding: utf-8 -*-
"""
hybrid_search.py —— 语义检索 + BM25 关键词检索的 RRF 融合

RRF（Reciprocal Rank Fusion，倒数排名融合）：
    两路检索的分数尺度完全不同（余弦相似度 0~1，BM25 分数无上限），
    不能直接相加。RRF 只看“排名”不看分数：
        融合分 = Σ 1 / (k + 该块在这一路里的排名)
    k=60 是论文里的常用值，排名越靠前贡献越大，两路都靠前的块自然胜出。

用法：
    from hybrid_search import rrf_fuse
    hits = rrf_fuse([semantic_hits, keyword_hits], top_k=3)
    # 每路 hits 是 [{"index": 块序号, "chunk": 原文, "score": 原始分}, ...]
    # 返回同结构列表，score 换成融合分，并多带一个 sources 字段说明来自哪几路
"""


def rrf_fuse(ranked_lists, top_k=3, k=60, weights=None):
    """
    把多路按相关度排好序的检索结果融合成一路。

    参数：
        ranked_lists : [hits_a, hits_b, ...]，每路 hits 已按相关度从高到低排好，
                       每项至少含 "index"（块序号）和 "chunk"（原文）
        top_k        : 融合后最多返回几块
        k            : RRF 常数，默认 60；越小越偏重各路的头部排名
        weights      : 每路的权重列表，如 [1.0, 0.8] 表示第二路稍弱；默认等权

    返回：
        [{"index":…, "chunk":…, "score": 融合分, "sources": [路序号,…],
          "page": 页码或 None, ...原有字段}, ...] 按融合分从高到低
    """
    if weights is None:
        weights = [1.0] * len(ranked_lists)

    fused = {}   # index -> {"score": 融合分, "item": 代表项, "sources": set}
    for list_no, hits in enumerate(ranked_lists):
        weight = weights[list_no] if list_no < len(weights) else 1.0
        for rank, hit in enumerate(hits, start=1):
            index = hit["index"]
            entry = fused.setdefault(
                index, {"score": 0.0, "item": hit, "sources": set()}
            )
            entry["score"] += weight / (k + rank)
            entry["sources"].add(list_no)
            # 代表项优先保留带页码的那份（语义路从向量库 metadata 带回页码）
            if entry["item"].get("page") is None and hit.get("page") is not None:
                entry["item"] = hit

    ranked = sorted(fused.values(), key=lambda e: e["score"], reverse=True)
    results = []
    for entry in ranked[:top_k]:
        item = dict(entry["item"])
        item["score"] = round(entry["score"], 6)
        item["sources"] = sorted(entry["sources"])
        results.append(item)
    return results
