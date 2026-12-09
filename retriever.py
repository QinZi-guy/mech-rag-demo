# -*- coding: utf-8 -*-
"""
retriever.py —— 不依赖任何第三方库的“关键词检索”小工具（只用 Python 标准库）

为什么原来的 `if keyword in chunk` 不好用？
    用户问“雷诺数公式”，原文写“雷诺数的计算公式为……”，
    整句话当然不会原样出现在文中，所以永远匹配不到。

这里的做法（全部是纯 Python，不需要 LangChain / 向量库 / jieba）：
    1. 归一化：全角转半角、英文转小写、去掉汉字之间多余的空格；
    2. 切词：中文按“相邻两个字”切成 bigram（双字组合），英文/数字按单词切。
       例如“雷诺数公式” -> 雷诺 / 诺数 / 数公 / 公式，
       原文“雷诺数的计算公式”里能命中“雷诺”“诺数”“公式”，
       这样就不要求整句连续出现了。
    3. 打分：借用 BM25 的思路 —— 越少见的词权重越高（IDF），
       一个块命中的查询词越多、命中的词越稀有，得分越高；
       最后再乘一个“覆盖率”，防止只命中一个高频词就排到前面。
    4. 排序：按分数取前 top_k 块，并丢掉分数明显偏低的块。

用法（替换 app.py 里那段 for 循环即可）：

    from retriever import search_chunks

    results = search_chunks(question, pdf_chunks, top_k=5)
    found_chunks = [item["chunk"] for item in results]
    # results 里每项是 {"score": 分数, "index": 块序号, "chunk": 原文}

如果你的资料是英文为主，这套逻辑同样适用（英文按单词匹配）。
"""

import re
import unicodedata
from math import log

# ---------------------------------------------------------------------------
# 1. 配置区：想调整效果，通常只需要动这里
# ---------------------------------------------------------------------------

# 问句里的“口水词”：切完词后如果某个词正好等于它们，就直接丢掉。
# 只做“整词相等”过滤，所以不会误伤“几何”“饱和”这类含有这些字的专业词。
STOPWORDS = {
    # 中文疑问/客套
    "请问", "请", "帮我", "我想", "想问", "知道", "告诉", "介绍", "解释", "说明",
    "什么", "是啥", "哪些", "哪个", "怎么", "怎样", "如何", "为何", "为什么",
    "多少", "是否", "可以", "能否", "一下", "这个", "那个", "这些", "那些",
    "我们", "你们", "他们", "以及", "或者", "还有", "就是", "需要", "相关",
    "问题", "内容", "资料", "文档", "书上", "文中",
    # 单字虚词（只过滤单字本身，不影响双字词）
    "的", "了", "吗", "呢", "吧", "啊", "呀", "哦", "是", "在", "有", "和",
    "与", "及", "或", "对", "中", "里", "个", "这", "那",
    # 英文停用词
    "the", "a", "an", "of", "and", "or", "is", "are", "to", "in", "on",
    "what", "how", "why", "which", "please", "tell", "me", "about",
}

# 问句开头常见的客套话，先整段砍掉
_QUESTION_HEAD = re.compile(
    r"^(什么是|啥是|何为|请问|请|帮我|我想问|我想知道|想问一下|麻烦|能否|可以)?(一下)?"
)

# 问句结尾常见的疑问说法/标点，砍掉后剩下的才是真正的“关键词”
_QUESTION_TAIL = re.compile(
    r"(是什么|是啥|有哪些|有什么|怎么样|怎么算|怎么计算|如何计算|如何|怎么|"
    r"为什么|为何|多少|吗|呢|吧|啊|呀|的|[？?。！!，,、\s])+$"
)

# 中文连续段、英文单词/数字
_CJK_RUN = re.compile(r"[\u4e00-\u9fff]+")
_LATIN_WORD = re.compile(r"[a-z]+(?:[-'][a-z]+)*|\d+(?:\.\d+)?")

# BM25 的参数：K1 控制“同一个词出现很多次”的加分上限（1.2 是常用值）
_K1 = 1.2

# 双字词/英文词的权重是 1.0，单字权重低一些（单字太容易误命中）
_UNIGRAM_WEIGHT = 0.3


# ---------------------------------------------------------------------------
# 2. 归一化 & 切词
# ---------------------------------------------------------------------------

def normalize(text: str) -> str:
    """把文本变成统一的“匹配用”形式（只用于检索，不会改动发给 AI 的原文）。"""
    # NFKC：全角字母/数字/标点转半角，例如“Ｒｅ” -> “Re”
    text = unicodedata.normalize("NFKC", text).lower()
    # 去掉软连字符、零宽字符（PDF 复制出来经常带这些看不见的字符）
    text = text.replace("\u00ad", "").replace("\u200b", "").replace("\ufeff", "")
    # PDF 抽文字时，汉字之间常常被塞进空格/换行，这里去掉，避免“雷 诺 数”匹配不到
    text = re.sub(r"(?<=[\u4e00-\u9fff])\s+(?=[\u4e00-\u9fff])", "", text)
    return text


def tokenize(text: str) -> dict:
    """
    把一段文字切成 {词: 权重} 的字典。

    中文：切“双字组合”（bigram）为主 + 少量单字兜底。
        例：“齿轮传动” -> 齿轮(1.0) 轮传(1.0) 传动(1.0) + 齿/轮/传/动(0.3)
    英文/数字：按单词切，如 “Reynolds number 2000” -> reynolds / number / 2000
    """
    weights = {}

    # 2.1 英文单词、数字
    for word in _LATIN_WORD.findall(text):
        if word in STOPWORDS:
            continue
        # 单个字母（比如 “a”“n”）信息量太低，跳过
        if len(word) == 1 and not word.isdigit():
            continue
        weights[word] = 1.0

    # 2.2 中文：按连续汉字段处理
    for run in _CJK_RUN.findall(text):
        # 双字组合（重叠切分）
        for i in range(len(run) - 1):
            bigram = run[i:i + 2]
            if bigram in STOPWORDS:
                continue
            weights[bigram] = 1.0
        # 单字兜底：用户只问一个字（如“泵”），或者双字没命中时还能得分
        for ch in run:
            if ch in STOPWORDS:
                continue
            weights[ch] = max(weights.get(ch, 0.0), _UNIGRAM_WEIGHT)

    return weights


def _clean_question(question: str) -> str:
    """去掉问句里的客套话和结尾疑问词，留下真正要查的内容。"""
    text = normalize(question).strip()
    text = _QUESTION_HEAD.sub("", text)
    text = _QUESTION_TAIL.sub("", text)
    return text


# ---------------------------------------------------------------------------
# 3. 缓存：同一个 chunks 列表只归一化一次
#    （Streamlit 每次交互都会重跑脚本，不缓存的话每次都要处理 100 多万字）
# ---------------------------------------------------------------------------

_norm_cache = {}


def _normalize_all(chunks):
    """返回归一化后的 chunk 列表；用 id 做 key，重复调用直接命中缓存。"""
    key = id(chunks)
    cached = _norm_cache.get(key)
    if cached is not None and cached[0] is chunks and len(cached[1]) == len(chunks):
        return cached[1]

    texts = [normalize(chunk) for chunk in chunks]
    _norm_cache.clear()          # 只保留最新一份，防止内存越占越多
    _norm_cache[key] = (chunks, texts)   # 同时持有 chunks 引用，避免 id 被回收后复用
    return texts


# ---------------------------------------------------------------------------
# 4. 核心检索函数
# ---------------------------------------------------------------------------

def search_chunks(question, chunks, top_k=5, relative_threshold=0.35):
    """
    在 chunks 里找出和 question 最相关的 top_k 块。

    参数：
        question           : 用户问题，如“雷诺数公式”
        chunks             : 你的 3000 多个文本块（list[str]）
        top_k              : 最多返回几块
        relative_threshold : 相对阈值。只保留分数 >= 最高分 * 0.35 的块，
                             避免把一堆勉强沾边的块都塞给大模型。

    返回：
        [{"score": 7.53, "index": 1024, "chunk": "……"}, ...]
        按相关度从高到低排序；什么都不相关时返回 []。
    """
    if not question or not chunks:
        return []

    # 4.1 处理问题：去客套话 -> 切词（带权重）
    terms = tokenize(_clean_question(question))
    if not terms:
        return []

    # 4.2 准备文本（第一次调用时归一化，之后走缓存）
    texts = _normalize_all(chunks)
    n = len(texts)
    total_weight = sum(terms.values())

    # 4.3 每个块累计得分；matched_weight 记录“命中了多少查询词的权重”
    scores = [0.0] * n
    matched_weight = [0.0] * n

    for term, weight in terms.items():
        # 先扫一遍，拿到 文档频率 df 和 每块的词频 tf。
        # df = 包含这个词的块数；越少说明这个词越“专业”、越值钱。
        postings = []           # [(块下标, 该词出现次数), ...]
        for i, text in enumerate(texts):
            tf = text.count(term)
            if tf:
                postings.append((i, tf))

        df = len(postings)
        if df == 0:
            continue            # 整个资料库都没这个词，跳过

        # IDF：稀有词权重大，常见词（“公式”“系统”）权重趋近 0
        idf = log(1 + (n - df + 0.5) / (df + 0.5))

        for i, tf in postings:
            # BM25 的词频饱和：出现 1 次加很多分，出现 10 次不会线性涨 10 倍
            tf_part = tf * (_K1 + 1) / (tf + _K1)
            scores[i] += weight * idf * tf_part
            matched_weight[i] += weight

    # 4.4 乘以“覆盖率”：
    #     只命中“公式”一个高频词的块，不该排在命中“雷诺+诺数+公式”的块前面。
    final_scores = [
        scores[i] * (0.5 + 0.5 * (matched_weight[i] / total_weight))
        for i in range(n)
    ]

    # 4.5 排序、截断
    best = max(final_scores)
    if best <= 0:
        return []
    cutoff = best * relative_threshold

    ranked = sorted(range(n), key=lambda i: final_scores[i], reverse=True)
    results = []
    for i in ranked:
        if final_scores[i] < cutoff or len(results) >= top_k:
            break
        results.append({
            "score": round(final_scores[i], 3),
            "index": i,
            "chunk": chunks[i],      # 注意：返回的是未归一化的原文
        })
    return results


# 便捷版：只要文本、不要分数时用这个
def retrieve(question, chunks, top_k=5):
    """返回最相关的若干段文本（list[str]），直接拿去拼 context。"""
    return [item["chunk"] for item in search_chunks(question, chunks, top_k=top_k)]


# ---------------------------------------------------------------------------
# 5. 直接运行本文件时，做个小演示（不依赖 PDF）
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    demo_chunks = [
        "雷诺数的计算公式为 Re = ρvd/μ，其中 ρ 为流体密度，v 为流速。",
        "齿轮传动的主要失效形式有轮齿折断、齿面磨损和齿面点蚀。",
        "液压系统一般由动力元件、执行元件、控制元件和辅助元件组成。",
        "螺栓连接的预紧力应控制在许用范围内，避免螺栓被拉断。",
    ]
    for q in ["雷诺数公式", "液压系统的组成是什么", "齿轮传动有哪些失效形式？"]:
        print(f"\n问题：{q}")
        for hit in search_chunks(q, demo_chunks, top_k=2):
            print(f"  [{hit['score']}] {hit['chunk'][:40]}...")