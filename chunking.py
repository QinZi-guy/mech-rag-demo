# -*- coding: utf-8 -*-
"""
chunking.py —— 带页码的 PDF 切块

旧版做法：把全书拼成一整段再按 500 字硬切，页码信息在拼接时就丢了，
来源只能标 REF 编号，标不出“第几页”。

新版做法：逐页提取、逐页切块，每块都记住自己来自第几页（从 1 开始，
和 PDF 阅读器里看到的页码一致）。切块不跨页，代价是每页最后一块可能
偏短，换来的是引用能精确落到页——面试官追问“哪句话出自哪页”时对得上。
"""


def chunk_pages(page_texts, chunk_size=500):
    """
    把逐页文本切成带页码的块。

    参数：
        page_texts : [第1页文本, 第2页文本, ...]，抽不出文字的页传 "" 或 None
        chunk_size : 每块最多多少字（默认 500，和旧版一致）

    返回：
        (chunks, pages)
        chunks : [块文本, ...]
        pages  : [每块对应的页码, ...]，与 chunks 一一对应，页码从 1 开始
    """
    chunks = []
    pages = []
    for page_no, text in enumerate(page_texts, start=1):
        if not text or not text.strip():
            continue
        for start in range(0, len(text), chunk_size):
            piece = text[start:start + chunk_size]
            if piece.strip():
                chunks.append(piece)
                pages.append(page_no)
    return chunks, pages


def extract_chunks_with_pages(pdf_bytes, chunk_size=500):
    """
    从 PDF 字节流提取带页码的块，返回 (chunks, pages, page_count)。
    与 app.py 旧版 extract_chunks 的区别：逐页切块、保留页码。
    """
    import io

    import PyPDF2

    reader = PyPDF2.PdfReader(io.BytesIO(pdf_bytes))
    page_texts = []
    for page in reader.pages:
        try:
            page_texts.append(page.extract_text() or "")
        except Exception:  # noqa: BLE001 - 单页抽取失败不拖垮整份文档
            page_texts.append("")
    chunks, pages = chunk_pages(page_texts, chunk_size=chunk_size)
    return chunks, pages, len(reader.pages)
