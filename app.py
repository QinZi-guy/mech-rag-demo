import os
import re

import streamlit as st
from openai import OpenAI
import PyPDF2

import vector_store
from retriever import search_chunks          # 关键词检索，留作对比 / 兜底

# ===========================================================================
# 0. API Key 读取：一律从 .streamlit/secrets.toml 或环境变量拿，不写死在代码里
#    需要两个 key：
#      DEEPSEEK_API_KEY   —— 聊天模型（回答问题）
#      DASHSCOPE_API_KEY  —— 阿里云百炼（算 embedding / 向量化）
# ===========================================================================
def get_secret(name):
    try:
        value = st.secrets[name]              # 先读 secrets.toml
        if value:
            return str(value).strip()
    except Exception:
        pass                                  # 没有 secrets.toml 就跳过

    value = os.getenv(name)                   # 再读环境变量
    if value:
        return value.strip()
    return None


# 1. 网页头部设置（必须是第一条 Streamlit 命令）
st.set_page_config(page_title="机械 AI 助手", page_icon="⚙️")
st.title("⚙️ 机械知识 AI 助手（语义检索版）")

deepseek_key = get_secret("DEEPSEEK_API_KEY")
dashscope_key = get_secret("DASHSCOPE_API_KEY")

if not deepseek_key:
    st.error(
        "❌ 没有找到 DEEPSEEK_API_KEY。\n\n"
        "在 `.streamlit/secrets.toml` 里写上：`DEEPSEEK_API_KEY = \"sk-你的key\"`"
    )
    st.stop()

chat_client = OpenAI(api_key=deepseek_key, base_url="https://api.deepseek.com")


# ===========================================================================
# 2. 把 AI 回答里的 LaTeX 转成普通文本（避免公式显示成乱码）
# ===========================================================================
_LATEX_SYMBOLS = {
    r"\nu": "ν", r"\rho": "ρ", r"\mu": "μ", r"\Delta": "Δ", r"\delta": "δ",
    r"\lambda": "λ", r"\zeta": "ζ", r"\pi": "π", r"\alpha": "α", r"\beta": "β",
    r"\eta": "η", r"\sigma": "σ", r"\omega": "ω", r"\theta": "θ",
    r"\times": "×", r"\cdot": "·", r"\div": "÷",
    r"\leq": "≤", r"\le": "≤", r"\geq": "≥", r"\ge": "≥",
    r"\approx": "≈", r"\pm": "±", r"\infty": "∞", r"\%": "%",
    r"\sim": "～", r"\to": "→", r"\rightarrow": "→",
    r"\ldots": "…", r"\cdots": "…",
}


def format_answer(text: str) -> str:
    """把 AI 回答里的 LaTeX 公式转成普通文本。"""
    if not text:
        return ""

    text = text.replace("\\\\", "\n")

    for _ in range(3):                        # 兼容嵌套分数
        new_text = re.sub(r"\\frac\{([^{}]*)\}\{([^{}]*)\}", r"\1/\2", text)
        if new_text == text:
            break
        text = new_text

    text = re.sub(r"\\sqrt\{([^{}]*)\}", r"√(\1)", text)
    text = re.sub(r"\\(?:mathrm|text|mathbf|mathit)\{([^{}]*)\}", r"\1", text)

    for latex, plain in sorted(_LATEX_SYMBOLS.items(), key=lambda kv: -len(kv[0])):
        text = text.replace(latex, plain)

    text = re.sub(r"([A-Za-z])_\{([^{}]*)\}", r"\1\2", text)
    text = re.sub(r"([A-Za-z])_([A-Za-z0-9])", r"\1\2", text)

    for token in (r"\[", r"\]", r"\(", r"\)", "$$", "$"):
        text = text.replace(token, "")
    text = re.sub(r"\\(?:left|right|,|;|!|quad|qquad|displaystyle)", "", text)
    text = re.sub(r"\\[a-zA-Z]+", "", text)
    text = text.replace("\\", "")

    return text.strip()


# ===========================================================================
# 3. 读取 PDF 并切块
# ===========================================================================
@st.cache_data
def load_and_process_pdf(file_path):
    with open(file_path, "rb") as file:
        reader = PyPDF2.PdfReader(file)
        full_text = ""
        for page in reader.pages:
            text = page.extract_text()
            if text:
                full_text += text + "\n"

    chunk_size = 500
    return [full_text[i:i + chunk_size] for i in range(0, len(full_text), chunk_size)]


def find_pdf():
    """Windows 不区分大小写，Linux（Streamlit Cloud）区分，所以两种都找。"""
    for name in ("manual.pdf", "manual.PDF", "manual.Pdf"):
        if os.path.exists(name):
            return name
    return None


pdf_path = find_pdf()

if pdf_path is None:
    st.error("❌ 找不到 manual.pdf，请把 PDF 放到和 app.py 同一个文件夹里。")
    st.stop()

pdf_chunks = load_and_process_pdf(pdf_path)
st.info(f"📄 PDF 已切分成 {len(pdf_chunks)} 个文本块")


# ===========================================================================
# 4. 建向量库（核心）：@st.cache_resource 保证整个网页只建一次
#    第一次要算 3429 条 embedding，大约 1~3 分钟；之后刷新页面直接复用。
# ===========================================================================
@st.cache_resource(show_spinner=False)
def get_vector_collection(chunks, api_key, model, persist_dir, rebuild_version):
    """
    返回 ChromaDB 的 collection（持久化在 persist_dir 文件夹里）。

    - 本地已有数据时：直接读磁盘，耗时 0.3 秒左右，不调用 Embedding API、不花钱
    - 首次或内容变了：才真正去算 3429 条向量（1~3 分钟）

    rebuild_version 只是用来“强制重建”的开关：点一次侧边栏按钮它就 +1，
    缓存键随之变化，于是会重新执行一次这个函数。
    """
    status = st.status("🔎 正在检查本地向量库…", expanded=False)
    progress_bar = st.progress(0.0)

    def on_progress(done, total):
        progress_bar.progress(min(done / total, 1.0))
        status.update(label=f"🔨 正在向量化 {done} / {total} 块…")

    collection, reused = vector_store.build_collection(
        chunks,
        api_key,
        persist_dir=persist_dir,
        model=model,
        force_rebuild=rebuild_version > 0,
        on_progress=on_progress,
    )

    progress_bar.empty()
    if reused:
        status.update(
            label=f"✅ 已复用本地向量库（{collection.count()} 条），没有调用 Embedding API",
            state="complete",
        )
    else:
        status.update(
            label=f"✅ 向量库构建完成（{collection.count()} 条）", state="complete"
        )

    st.session_state["vector_reused"] = reused
    return collection


@st.cache_resource(show_spinner=False)
def get_embedding_client(api_key):
    """算 embedding 用的客户端（指向百炼的 OpenAI 兼容接口）。"""
    return vector_store.make_embedding_client(api_key)


# ===========================================================================
# 5. 侧边栏：选检索方式，方便你对比语义检索和关键词检索的效果
# ===========================================================================
with st.sidebar:
    st.header("检索设置")

    if dashscope_key:
        mode = st.radio(
            "检索方式",
            ["语义检索（ChromaDB）", "关键词检索（旧版）"],
            help="语义检索理解意思；关键词检索只看字面重合。可以切换对比效果。",
        )
    else:
        mode = "关键词检索（旧版）"
        st.warning("未配置 DASHSCOPE_API_KEY，暂时只能用关键词检索。")

    top_k = st.slider("取回几块资料", 1, 10, 3)

    st.divider()
    st.caption(f"向量库位置：`{os.path.basename(vector_store.DEFAULT_PERSIST_DIR)}/`")

    # 强制重建：点一次把版本号 +1，缓存失效，就会真的重新算一遍向量
    if st.button("🔄 强制重建向量库"):
        st.session_state["rebuild_version"] = st.session_state.get("rebuild_version", 0) + 1
        st.rerun()


collection = None
collection_error = None

if dashscope_key and mode.startswith("语义"):
    try:
        collection = get_vector_collection(
            pdf_chunks,
            dashscope_key,
            vector_store.EMBEDDING_MODEL,
            vector_store.DEFAULT_PERSIST_DIR,
            st.session_state.get("rebuild_version", 0),
        )
        st.success(f"✅ 向量库已就绪（{collection.count()} 条向量），使用 {vector_store.EMBEDDING_MODEL}")
        if st.session_state.get("vector_reused"):
            st.caption("📦 使用的是本地已存的向量，本次没有调用 Embedding API")
        else:
            st.caption("🆕 本次新建了向量库")
    except Exception as error:                 # noqa: BLE001
        collection_error = error
        st.error(f"❌ 建立向量库失败：{error}")
        st.warning("已自动降级为关键词检索。常见原因：key 不对、没开通百炼、网络不通。")


# ===========================================================================
# 6. 检索
# ===========================================================================
def retrieve(question, k):
    """返回 [(原文, 显示用的说明), ...]"""
    if collection is not None:
        embed_client = get_embedding_client(dashscope_key)
        hits = vector_store.semantic_search(
            collection, embed_client, question, top_k=k
        )
        return [(hit["chunk"], f"相似度 {hit['score']} · 第 {hit['index']} 块") for hit in hits]

    # 兜底：关键词检索
    hits = search_chunks(question, pdf_chunks, top_k=k)
    return [(hit["chunk"], f"关键词得分 {hit['score']} · 第 {hit['index']} 块") for hit in hits]


# ===========================================================================
# 7. 页面交互
# ===========================================================================
question = st.text_input("请输入你的问题：", placeholder="例如：雷诺数怎么计算？")

if st.button("发送问题", type="primary"):
    if not question.strip():
        st.warning("请先输入问题哦！")
    else:
        with st.spinner("正在检索资料并思考…"):
            results = retrieve(question, top_k)

        if not results:
            st.warning("资料库里没找到相关内容，换个说法再试试。")
        else:
            context = "\n\n".join(chunk for chunk, _ in results)

            prompt = f"""请你作为机械专业助手，严格根据以下提供的参考资料回答问题。
如果资料中没有答案，请直接回答“资料中未提及”，不要自己编造。

【参考资料】：
{context}

【问题】：
{question}

【回答要求】：
1. 用简洁的中文分点回答，先给结论，再解释。
2. 公式用普通文本写，例如“Re = v × d / ν”，并逐条说明每个符号的含义和单位。
3. 不要使用 LaTeX，公式里不要出现反斜杠命令或 $ 符号，否则页面会显示成乱码。
"""

            try:
                response = chat_client.chat.completions.create(
                    model="deepseek-flash",
                    messages=[{"role": "user", "content": prompt}],
                )
                st.success("AI 回答：")
                st.markdown(format_answer(response.choices[0].message.content))
            except Exception as error:          # noqa: BLE001
                st.error(f"调用聊天模型出错：{error}")

            with st.expander("查看检索到的原文片段（调试用）"):
                for chunk, label in results:
                    st.markdown(f"**{label}**")
                    st.text(chunk)