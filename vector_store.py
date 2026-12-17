# -*- coding: utf-8 -*-
"""
vector_store.py —— 用 ChromaDB + 阿里云百炼 Embedding 做“语义检索”

和之前 retriever.py 的关键词检索相比：
    关键词检索靠“字面重合”，问“雷诺数公式”，原文写“雷诺数的计算公式”就只能靠双字凑；
    语义检索先把每段文字变成一串数字（向量），意思相近的句子向量也相近，
    所以“这书里怎么算雷诺数”也能找到“Re = vd/ν”那一段。

两个关键点（容易踩坑，这里都处理了）：
    1. 百炼的 Embedding 用的是 OpenAI 兼容接口，所以直接用 OpenAI SDK 就能调，
       只要把 base_url 换成百炼的地址。
    2. qwen3.7-text-embedding-flash 单次请求最多 20 条文本，
       所以必须分批（BATCH_SIZE = 20），不能 3429 条一次性塞进去。
"""

import hashlib
import os
import time

import chromadb
from openai import OpenAI

# ---------------------------------------------------------------------------
# 配置
# ---------------------------------------------------------------------------

# 向量库的存放位置：写死成“和本文件同一个目录下的 chroma_db”，
# 这样不管从哪个目录启动 streamlit，都找得到同一份数据（用相对路径容易踩坑）。
DEFAULT_PERSIST_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "chroma_db")

# 百炼 OpenAI 兼容接口地址。
# 注意：阿里云现在推荐用“业务空间专属域名”，形如
#   https://{WorkspaceId}.cn-beijing.maas.aliyuncs.com/compatible-mode/v1
# 老的 dashscope.aliyuncs.com 仍然可用，速度也够，默认先用它。
DASHSCOPE_BASE_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1"

# 向量模型（你说的 qwen3.7-text-embedding-flash 确实是百炼的正式模型名）
EMBEDDING_MODEL = "qwen3.7-text-embedding-flash"

# 集合名字：一个库里只放一份文档，换文档就整份替换，避免新旧内容混在一起
COLLECTION_NAME = "manual_chunks"

# 这个模型单次请求最多 20 条
BATCH_SIZE = 20

# 根据官方文档 qwen3.7-text-embedding-flash 支持 1024(默认)/768/512/256。
# 这里留 None 表示“用默认的 1024 维”，最省事也最不容易出错。
EMBEDDING_DIM = None


# ---------------------------------------------------------------------------
# 1. 向量化：把文字变成向量
# ---------------------------------------------------------------------------

def make_embedding_client(api_key: str, base_url: str = DASHSCOPE_BASE_URL) -> OpenAI:
    """创建一个专门用来算 embedding 的 OpenAI 客户端（指向百炼）。"""
    if not api_key:
        raise ValueError("缺少 DASHSCOPE_API_KEY")
    return OpenAI(api_key=api_key, base_url=base_url)


def embed_texts(
    client: OpenAI,
    texts,
    model: str = EMBEDDING_MODEL,
    dimensions=None,
    batch_size: int = BATCH_SIZE,
    on_progress=None,
    max_retries: int = 3,
):
    """
    把一批文本变成向量列表，顺序和输入完全一致。

    参数：
        texts       : 要向量化的文本列表
        on_progress : 可选回调 on_progress(done, total)，用来更新进度条
    返回：
        [[0.01, -0.02, ...], [...], ...]  每条形如 1024 个浮点数的列表
    """
    texts = list(texts)
    if not texts:
        return []

    vectors = []
    total = len(texts)

    for start in range(0, total, batch_size):
        batch = texts[start:start + batch_size]
        # 空字符串会被接口拒绝，塞一个空格兜底
        batch = [t if t and t.strip() else " " for t in batch]

        # 网络抖动 / 限流时自动重试几次，指数退避
        last_error = None
        for attempt in range(max_retries):
            try:
                kwargs = {
                    "model": model,
                    "input": batch,
                    "encoding_format": "float",
                }
                if dimensions:                      # 只有你明确要换维度时才传
                    kwargs["dimensions"] = dimensions
                response = client.embeddings.create(**kwargs)
                break
            except Exception as error:              # noqa: BLE001
                last_error = error
                if attempt == max_retries - 1:
                    raise
                time.sleep(2 * (attempt + 1))

        # 接口返回的顺序不一定可信，按 index 排一下，保证和第几块一一对应
        ordered = sorted(response.data, key=lambda item: item.index)
        vectors.extend(item.embedding for item in ordered)

        if on_progress:
            on_progress(min(start + batch_size, total), total)

    return vectors


# ---------------------------------------------------------------------------
# 2. 建库：把 pdf_chunks 存进 ChromaDB
# ---------------------------------------------------------------------------

def _cache_signature(chunks, model, pages=None) -> str:
    """
    给这 3429 块算一个指纹。
    用途：下次打开网页时，如果 PDF 没变就直接复用已有数据库；
          换了 PDF 或者换了模型，就自动重建，避免新旧向量混在一起。
    """
    digest = hashlib.md5()
    digest.update(model.encode("utf-8"))
    digest.update(str(len(chunks)).encode("utf-8"))
    for chunk in chunks:
        digest.update(chunk.encode("utf-8", errors="ignore"))
    if pages:
        # 页码变了（比如切块方式升级）也要重建，否则旧库没有页码 metadata
        digest.update(",".join(str(p) for p in pages).encode("utf-8"))
    return digest.hexdigest()


def build_collection(
    chunks,
    api_key: str,
    persist_dir: str = DEFAULT_PERSIST_DIR,
    collection_name: str = COLLECTION_NAME,
    model: str = EMBEDDING_MODEL,
    dimensions=None,
    force_rebuild: bool = False,
    on_progress=None,
    source_name: str = "",
    pages=None,
):
    """
    把 chunks 存进 ChromaDB（持久化到 persist_dir 文件夹），返回 (collection, reused)。

    已经建过并且内容没变时，会直接读磁盘上的库，**完全不调用 Embedding API**：
        reused=True  表示复用了本地数据
        reused=False 表示这次真的重新算了一遍向量

    判断要不要重建，看两件事：
        1. 条数是否和 chunks 一样（防止上次写到一半崩了）
        2. 内容指纹是否一样（换了 PDF 或换了 embedding 模型就要重建）

    换了一份文档时，旧的数据会被整个删掉再写新的，
    所以不会出现“两份 PDF 的片段混在一起”的情况。

    source_name 只用于在界面上显示“当前是哪个文件”，不参与指纹判断。
    """
    os.makedirs(persist_dir, exist_ok=True)
    client = chromadb.PersistentClient(path=persist_dir)   # 持久化模式：数据落在磁盘上
    signature = _cache_signature(chunks, model, pages)

    # 先看看有没有建过
    existing = None
    if not force_rebuild:
        try:
            existing = client.get_collection(collection_name)
        except Exception:                                   # noqa: BLE001
            existing = None                                 # 还没有这个 collection

    # 已有数据、条数一致、指纹一致 -> 直接复用（不重新花钱算向量）
    if (
        existing is not None
        and existing.count() == len(chunks)
        and (existing.metadata or {}).get("signature") == signature
    ):
        if on_progress:
            on_progress(len(chunks), len(chunks))
        return existing, True

    # 否则删掉旧的，新建一个（注意：metadata 只能在创建时写死，
    # Chroma 不允许事后用 modify 改 hnsw:space，所以签名要在 create 时一起写进去）
    if existing is not None:
        client.delete_collection(collection_name)

    collection = client.create_collection(
        name=collection_name,
        metadata={
            "hnsw:space": "cosine",
            "signature": signature,
            "source": source_name or "unknown",
        },
    )

    # 算向量（分批，3429 块大约 172 次请求）
    embed_client = make_embedding_client(api_key)
    vectors = embed_texts(
        embed_client, chunks, model=model, dimensions=dimensions, on_progress=on_progress
    )

    # 写入数据库。分小批 add，避免一次塞太多内存爆掉
    write_batch = 500
    for start in range(0, len(chunks), write_batch):
        end = min(start + write_batch, len(chunks))
        collection.add(
            ids=[f"chunk-{i}" for i in range(start, end)],
            documents=chunks[start:end],                       # 原文，检索时直接取回来
            embeddings=vectors[start:end],                     # 对应的向量
            # 记住块序号和页码，检索回来能标“第 X 页”
            metadatas=[
                {"index": i, "page": int(pages[i]) if pages else 0}
                for i in range(start, end)
            ],
        )

    # 写完立刻核对一遍，防止“看起来建好了、实际是空的”这种问题
    written = collection.count()
    if written != len(chunks):
        raise RuntimeError(
            f"向量写入不完整：应有 {len(chunks)} 条，实际只有 {written} 条。"
            f"请删掉 {persist_dir} 文件夹后重试。"
        )

    return collection, False


# ---------------------------------------------------------------------------
# 2.5 清空 / 查看数据库
# ---------------------------------------------------------------------------

def clear_database(persist_dir: str = DEFAULT_PERSIST_DIR, collection_name: str = COLLECTION_NAME):
    """
    清空本地向量库（换文档之前点一下，保证不会和旧数据混在一起）。

    做法：如果有 collection 就删掉；没有就什么都不做。
    删完之后，下次提问会自动按当前这份 PDF 重新建库。
    """
    os.makedirs(persist_dir, exist_ok=True)
    client = chromadb.PersistentClient(path=persist_dir)
    deleted = False
    try:
        client.delete_collection(collection_name)
        deleted = True
    except Exception:                                   # noqa: BLE001
        deleted = False                                 # 本来就没有，不用管
    return deleted


def database_info(persist_dir: str = DEFAULT_PERSIST_DIR, collection_name: str = COLLECTION_NAME):
    """
    查看本地库里现在存的是什么，返回：
        {"count": 条数, "source": 文件名, "signature": 指纹}
    库里没有东西时返回 count=0。
    """
    os.makedirs(persist_dir, exist_ok=True)
    client = chromadb.PersistentClient(path=persist_dir)
    try:
        collection = client.get_collection(collection_name)
    except Exception:                                   # noqa: BLE001
        return {"count": 0, "source": None, "signature": None}

    metadata = collection.metadata or {}
    return {
        "count": collection.count(),
        "source": metadata.get("source"),
        "signature": metadata.get("signature"),
    }


# ---------------------------------------------------------------------------
# 3. 检索：找出和问题最相关的几块
# ---------------------------------------------------------------------------

def semantic_search(
    collection,
    embed_client: OpenAI,
    question: str,
    top_k: int = 3,
    model: str = EMBEDDING_MODEL,
    dimensions=None,
):
    """
    语义检索，返回最相关的 top_k 块。

    返回：
        [{"score": 0.83, "distance": 0.17, "index": 1024, "chunk": "……"}, ...]
        score 约等于余弦相似度，越接近 1 越相关。
    """
    if not question or not question.strip():
        return []

    question_vector = embed_texts(
        embed_client, [question], model=model, dimensions=dimensions
    )[0]

    result = collection.query(
        query_embeddings=[question_vector],
        n_results=max(1, min(top_k, collection.count() or 1)),
        include=["documents", "metadatas", "distances"],
    )

    documents = result.get("documents", [[]])[0]
    metadatas = result.get("metadatas", [[]])[0]
    distances = result.get("distances", [[]])[0]

    hits = []
    for document, metadata, distance in zip(documents, metadatas, distances):
        # 用余弦距离时：distance = 1 - 余弦相似度
        hits.append({
            "score": round(1 - float(distance), 4),
            "distance": round(float(distance), 4),
            "index": int((metadata or {}).get("index", -1)),
            "page": int((metadata or {}).get("page", 0)) or None,
            "chunk": document,
        })
    return hits