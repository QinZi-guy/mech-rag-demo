# -*- coding: utf-8 -*-
"""
app.py —— 机械知识 AI 助手（Streamlit）

界面：蓝图工坊风格（方案 C）
    · 整页是一张悬浮的白色“图纸”，外面是坐标纸背景
    · 顶部：品牌 + 文档胶囊 + 检索状态 + 设置
    · 中间：多轮对话，AI 回答是一张带来源的“答案卡”
    · 底部：st.chat_input，回车即发送

数据流（和原版一致）：
    上传 PDF → 切块 → 百炼 Embedding → ChromaDB
    提问 → 语义检索 top_k 块 → 连同最近几轮对话发给 DeepSeek → 流式回答
"""

import hashlib
import io
import os
import re
from datetime import datetime
from pathlib import Path

import streamlit as st
from openai import OpenAI
import PyPDF2

import vector_store
from chunking import extract_chunks_with_pages   # 逐页切块，保留页码
from hybrid_search import rrf_fuse               # 语义 + 关键词 RRF 融合
from retriever import search_chunks          # 关键词检索，留作对比 / 兜底

# 切块大小：每块 500 字
CHUNK_SIZE = 500

APP_DIR = Path(__file__).resolve().parent
STYLE_FILE = APP_DIR / "styles.css"

# 聊天模型：想换模型只改这一行
CHAT_MODEL = "deepseek-flash"
MAX_HISTORY_MESSAGES = 12          # 最多带最近 6 轮对话（12 条消息）
MAX_HISTORY_CHARS = 6000           # 再按总字数兜底，别把上下文撑爆


# ===========================================================================
# 1. 页面设置 + 主题样式
# ===========================================================================
st.set_page_config(
    page_title="机械知识助手",
    page_icon="⚙️",
    layout="wide",
    initial_sidebar_state="collapsed",
)

if STYLE_FILE.exists():
    st.markdown(
        f"<style>{STYLE_FILE.read_text(encoding='utf-8')}</style>",
        unsafe_allow_html=True,
    )


# ===========================================================================
# 2. API Key 读取：一律从 .streamlit/secrets.toml 或环境变量拿，不写死在代码里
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


DEEPSEEK_KEY = get_secret("DEEPSEEK_API_KEY")
DASHSCOPE_KEY = get_secret("DASHSCOPE_API_KEY")

if "messages" not in st.session_state:
    st.session_state.messages = []


# ===========================================================================
# 3. 小工具：把 AI 回答里的 LaTeX 转成普通文本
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


def now_hhmm() -> str:
    return datetime.now().strftime("%H:%M")


# ===========================================================================
# 4. 读 PDF：直接解析上传的字节流，并切成 500 字一块
# ===========================================================================
def _hash_bytes(value: bytes) -> str:
    """给 Streamlit 缓存用的轻量指纹，避免每次都哈希 68MB。"""
    return hashlib.md5(value).hexdigest()


def pdf_fingerprint(pdf_bytes: bytes) -> str:
    """文件指纹：同一个文件永远得到同一个值，用来判断“换没换文档”。"""
    return hashlib.md5(pdf_bytes).hexdigest()


@st.cache_data(show_spinner=False, hash_funcs={bytes: _hash_bytes})
def extract_chunks(pdf_bytes: bytes, chunk_size: int = CHUNK_SIZE):
    """
    从上传的字节流里抽文字并切块。
    PyPDF2 可以直接读内存里的 BytesIO，不需要先存磁盘。
    """
    # 逐页切块，每块记住页码，来源能标“第 X 页”（旧版拼成整段会丢页码）
    return extract_chunks_with_pages(pdf_bytes, chunk_size=chunk_size)


# ===========================================================================
# 5. 向量库：@st.cache_resource 保证同一份文档只建一次
# ===========================================================================
@st.cache_resource(show_spinner=False)
def get_vector_collection(chunks, pages, api_key, model, persist_dir, rebuild_version, source_name):
    """
    返回 ChromaDB 的 collection（持久化在 persist_dir 文件夹里）。

    - 本地已有数据、且是同一份文档时：直接读磁盘，不调用 Embedding API
    - 首次上传 / 换了文档 / 内容变了：才真正去算向量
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
        source_name=source_name,
        pages=pages,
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
# 6. 多轮对话的上下文管理
# ===========================================================================
SYSTEM_PROMPT = """你是一名机械专业助手，正在陪用户阅读资料《{source}》，以多轮对话的方式回答问题。

回答要求：
1. 只根据【本轮参考资料】里的内容回答；资料里没有的，直接说“资料中未提及”，不要自己编造。
2. 要结合前面的对话理解用户的指代，比如“它”“这个公式”“那一步”指的是什么；但事实必须以本轮资料为准。
3. 用简洁的中文分点回答，先给结论，再解释。
4. 公式写成普通文本，例如“Re = v × d / ν”，并逐条说明每个符号的含义和单位。
5. 不要使用 LaTeX，公式里不要出现反斜杠命令或 $ 符号，否则页面会显示成乱码。
6. 如果用户只是闲聊，可以简单回应一句，再引导他回到资料内容上。
7. 每条来自资料的事实，句末必须内联标注出处片段编号，格式如 [片段1]、[片段2]，
   编号与【本轮参考资料】里的片段编号一一对应；一句话用了多个片段就并列标注。
   资料中未提及的内容不要标注，也不要编造编号。
"""

_THREAD_HINTS = ("它", "这个", "那个", "上述", "上面", "前面", "刚才",
                 "继续", "这一步", "这部分")
_THREAD_STARTS = ("那", "还有", "另外", "那么", "再", "继续")


def looks_like_follow_up(question: str) -> bool:
    """判断这句话像不像“追问”，例如“它的单位是什么”。"""
    text = question.strip()
    if len(text) <= 8:                       # 很短的问题几乎都是追问
        return True
    return any(hint in text for hint in _THREAD_HINTS) or any(
        text.startswith(start) for start in _THREAD_STARTS
    )


def build_search_query(question: str, history) -> str:
    """
    检索用的查询词。
    追问时把“上一个问题”拼进来，语义检索才找得到对应的资料块；
    独立的新问题则原样检索，避免被上一轮的话题带偏。
    """
    previous = [
        m["content"] for m in history
        if m["role"] == "user" and not m.get("error")
    ]
    if previous and looks_like_follow_up(question):
        return previous[-1] + " " + question
    return question


def trim_history(history):
    """
    只保留最近几轮对话，避免越聊越长、token 越花越多。
    同时跳过报错消息（那不是模型说过的话，不该再喂回去）。
    """
    picked = []
    total_chars = 0
    for message in reversed(history):
        if message["role"] not in ("user", "assistant") or message.get("error"):
            continue
        content = message["content"]
        if not content:
            continue
        if len(content) > MAX_HISTORY_CHARS:
            content = content[:MAX_HISTORY_CHARS] + "…"
        if picked and total_chars + len(content) > MAX_HISTORY_CHARS:
            break
        picked.append({"role": message["role"], "content": content})
        total_chars += len(content)
        if len(picked) >= MAX_HISTORY_MESSAGES:
            break
    return list(reversed(picked))


def build_api_messages(question, hits, history, source_name):
    """
    拼出发给大模型的完整消息列表：
        系统提示 + 最近几轮对话 + 本轮“资料 + 问题”
    """
    context = "\n\n".join(
        f'【片段{i} · {hit["ref"]}'
        + (f' · 第{hit["page"]}页' if hit.get("page") else "")
        + f' · {hit["kind"]} {hit["score"]}】\n{hit["chunk"]}'
        for i, hit in enumerate(hits, 1)
    )
    messages = [{"role": "system", "content": SYSTEM_PROMPT.format(source=source_name)}]
    messages.extend(trim_history(history))
    messages.append({
        "role": "user",
        "content": f"【本轮参考资料】\n{context}\n\n【用户问题】\n{question}",
    })
    return messages


# ===========================================================================
# 7. 页面 UI 片段
# ===========================================================================
GEAR_SVG = (
    '<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
    'stroke-width="1.8" stroke-linecap="round"><circle cx="12" cy="12" r="3.1"/>'
    '<path d="M12 3v2.4M12 18.6V21M3 12h2.4M18.6 12H21M5.6 5.6l1.7 1.7M16.7 16.7l1.7 1.7'
    'M18.4 5.6l-1.7 1.7M7.3 16.7l-1.7 1.7"/></svg>'
)
GEAR_SVG_LG = GEAR_SVG.replace('width="14" height="14"', 'width="22" height="22"')

BRAND_HTML = f"""
<div class="bp-brand">
  <div class="bp-logo">{GEAR_SVG}</div>
  <div>
    <div class="bp-brand-name">机械知识助手</div>
    <div class="bp-brand-sub">MECHANICAL · RAG</div>
  </div>
</div>
"""

HERO_HTML = f"""
<div class="bp-hero">
  <div class="bp-hero-icon">{GEAR_SVG_LG}</div>
  <h2>上传一份机械手册</h2>
  <p>自动切块、建立语义索引，然后就可以像聊天一样追问细节。</p>
</div>
"""

HERO_HINT = """
<div class="bp-hero-hint">
  支持 PDF · 首次建库约 1–3 分钟<br>
  同一份文档再次打开会直接复用本地索引
</div>
"""

EMPTY_HTML = """
<div class="bp-empty">
  <div class="bp-empty-kicker">READY / SESSION 01</div>
  <h3>文档已就绪，直接开始提问</h3>
  <p>对话会记住上下文，可以接着追问「它的单位是什么」。</p>
</div>
"""

NOT_FOUND = (
    "🔍 资料里没有找到和这个问题相关的内容。"
    "换个说法再试试，比如直接问某个术语、公式或零件名称。"
)


def status_html(label: str, tone: str = "ready") -> str:
    cls = "bp-status" if tone == "ready" else f"bp-status is-{tone}"
    return f'<div class="{cls}"><i></i>{label}</div>'


def assistant_head_html(time_text: str = "") -> str:
    return f"""
<div class="bp-head">
  <span class="bp-avatar">{GEAR_SVG}</span>
  <span class="bp-name">机械助手</span>
  <span class="bp-role">ASSISTANT</span>
  <span class="bp-time">{time_text}</span>
</div>
"""


def _remember_pdf(uploaded_file):
    st.session_state["pdf_bytes"] = uploaded_file.getvalue()
    st.session_state["pdf_name"] = uploaded_file.name
    st.session_state["pdf_upload_id"] = uploaded_file.file_id
    st.session_state["pdf_error"] = None
    st.session_state.pop("pdf_bad_id", None)


def _forget_pdf():
    st.session_state.pop("pdf_bytes", None)
    st.session_state.pop("pdf_name", None)
    st.session_state.pop("pdf_upload_id", None)
    st.session_state.messages = []
    st.session_state.pop("chat_file_id", None)


def _file_already_used(uploaded_file) -> bool:
    """
    上传器每次 rerun 都会把同一个文件再抛出来一次。
    这里比较 file_id，避免“保存 → rerun → 又保存”的死循环；
    解析失败的文件也会记进 pdf_bad_id，回到上传页时不再自动重试。
    """
    file_id = uploaded_file.file_id
    return file_id in (
        st.session_state.get("pdf_upload_id"),
        st.session_state.get("pdf_bad_id"),
    )


def _render_db_controls():
    """设置弹层里的向量库管理。"""
    try:
        db = vector_store.database_info()
    except Exception:
        db = {"count": 0, "source": None}

    if db["count"]:
        source = db["source"] or "未知（旧版本建的库）"
        st.caption(f"向量库 **{db['count']}** 条 · `{source}`")
    else:
        st.caption("向量库还是空的")

    confirm_clear = st.checkbox("确认清空已建好的向量", value=False, key="confirm_clear")

    col_clear, col_rebuild = st.columns(2)
    with col_clear:
        if st.button("🗑️ 清空", key="clear_db", disabled=not confirm_clear,
                     use_container_width=True):
            vector_store.clear_database()
            get_vector_collection.clear()
            st.rerun()
    with col_rebuild:
        if st.button("🔄 重建", key="rebuild_db", use_container_width=True):
            st.session_state["rebuild_version"] = st.session_state.get("rebuild_version", 0) + 1
            st.rerun()


def render_topbar(pdf_name=None, chunk_count=0, has_pdf=False):
    """
    顶部工具栏：品牌 / 文档胶囊 / 检索状态 / 设置。
    返回 (mode, top_k, status_slot)，status_slot 供建库时更新状态。
    """
    with st.container(key="topbar"):
        brand_col, doc_col, status_col, action_col = st.columns(
            [2.4, 2.2, 1.7, 0.5], gap="small", vertical_alignment="center"
        )

        with brand_col:
            st.markdown(BRAND_HTML, unsafe_allow_html=True)

        with doc_col:
            if has_pdf:
                with st.popover(f"{pdf_name} · {chunk_count} 块", key="doc_pop"):
                    new_pdf = st.file_uploader(
                        "更换 PDF 文档", type=["pdf"], key="upload_replace"
                    )
                    # 上传器每次 rerun 都会把同一个文件再抛出来一次，
                    # 所以必须比较 file_id，否则会无限 rerun。
                    if new_pdf is not None and not _file_already_used(new_pdf):
                        _remember_pdf(new_pdf)
                        st.rerun()
                    st.caption("换文档会自动重建向量库，并清空当前对话。")
            else:
                st.markdown('<div class="bp-doc-empty">NO DOCUMENT</div>',
                            unsafe_allow_html=True)

        with status_col:
            status_slot = st.empty()
            if not has_pdf:
                status_slot.markdown(status_html("等待文档", "muted"),
                                     unsafe_allow_html=True)
            elif DASHSCOPE_KEY:
                status_slot.markdown(status_html("SEMANTIC SEARCH"),
                                     unsafe_allow_html=True)
            else:
                status_slot.markdown(status_html("KEYWORD SEARCH"),
                                     unsafe_allow_html=True)

        with action_col:
            with st.popover("⚙", key="settings_pop"):
                if DASHSCOPE_KEY:
                    mode = st.radio(
                        "检索方式",
                        ["混合检索（语义+关键词）", "语义检索（ChromaDB）",
                         "关键词检索（旧版）"],
                        key="mode_radio",
                        help="混合检索把语义和关键词两路结果用 RRF 融合，"
                             "默认推荐；语义理解意思，关键词看字面重合。",
                    )
                else:
                    mode = "关键词检索（旧版）"
                    st.caption("未配置 DASHSCOPE_API_KEY，只能用关键词检索。")

                top_k = st.slider("取回几块资料", 1, 10, 3, key="top_k_slider")

                if has_pdf:
                    st.divider()
                    _render_db_controls()
                    st.divider()
                    turns = sum(
                        1 for m in st.session_state.messages
                        if m["role"] == "assistant" and not m.get("error")
                    )
                    st.caption(f"当前对话 **{turns}** 轮")
                    if st.button("🆕 开始新对话", key="new_chat", use_container_width=True):
                        st.session_state.messages = []
                        st.rerun()
                else:
                    st.caption("上传文档后可以在这里管理向量库。")

    return mode, top_k, status_slot


# ===========================================================================
# 8. 检索 + 生成
# ===========================================================================
def _ref(prefix: str, index: int) -> str:
    return f"{prefix} {index:04d}" if index >= 0 else prefix


def keyword_hits(question, k):
    """关键词检索兜底，返回带统一字段的列表。"""
    raw = search_chunks(question, pdf_chunks, top_k=k)
    return [
        {
            "chunk": hit["chunk"],
            "index": hit["index"],
            "page": pdf_pages[hit["index"]] if pdf_pages else None,
            "score": hit["score"],
            "ref": _ref("KEY", hit["index"]),
            "kind": "关键词得分",
        }
        for hit in raw
    ]


def semantic_hits(question, k):
    """语义检索，返回带统一字段的列表。"""
    embed_client = get_embedding_client(DASHSCOPE_KEY)
    raw = vector_store.semantic_search(
        collection, embed_client, question, top_k=k
    )
    return [
        {
            "chunk": hit["chunk"],
            "index": hit["index"],
            "page": hit.get("page"),
            "score": hit["score"],
            "ref": _ref("REF", hit["index"]),
            "kind": "相似度",
        }
        for hit in raw
    ]


def retrieve(question, k):
    """按界面选的模式检索；混合模式两路各取一批再 RRF 融合。"""
    if collection is None or mode.startswith("关键词"):
        return keyword_hits(question, k)
    if mode.startswith("语义"):
        return semantic_hits(question, k)
    # 混合：每路多取一些候选，融合后截断到 k，两路都靠前的块胜出
    pool = max(k * 3, 10)
    fused = rrf_fuse(
        [semantic_hits(question, pool), keyword_hits(question, pool)],
        top_k=k,
    )
    for hit in fused:
        hit["ref"] = _ref("REF", hit["index"])
        hit["kind"] = "融合分"
    return fused


def stream_chat(api_messages, placeholder):
    """
    调用大模型，把回答逐字写进 placeholder，做出“打字机”效果。
    返回 (完整回答, 错误信息)。中途断了也把已经生成的部分返回。
    """
    answer = ""
    try:
        stream = chat_client.chat.completions.create(
            model=CHAT_MODEL,
            messages=api_messages,
            stream=True,
            temperature=0.3,
        )
        for chunk in stream:
            choices = getattr(chunk, "choices", None)
            if not choices:
                continue
            delta = getattr(choices[0].delta, "content", None)
            if delta:
                answer += delta
                placeholder.markdown(format_answer(answer) + " ▌")
        placeholder.markdown(format_answer(answer) or "（模型没有返回内容）")
        return answer, None
    except Exception as error:              # noqa: BLE001
        if answer:
            placeholder.markdown(format_answer(answer))   # 去掉末尾的光标
        return answer, error


def render_sources(sources, key):
    """来源胶囊 + 一个查看原文的小弹层。"""
    if not sources:
        return

    chips = "".join(
        f'<span class="bp-src"><b>{s.get("ref", "SRC")}</b>'
        + (f'<span class="bp-score">第{s["page"]}页</span>' if s.get("page") else "")
        + f'<span class="bp-score">{float(s.get("score", 0)):.2f}</span></span>'
        for s in sources
    )
    st.markdown(f'<div class="bp-sources">{chips}</div>', unsafe_allow_html=True)

    with st.popover("查看检索片段", key=f"src_pop_{key}"):
        for source in sources:
            st.caption(
                f'{source.get("ref", "")}'
                + (f' · 第{source["page"]}页' if source.get("page") else "")
                + f' · {source.get("kind", "相似度")} '
                f'{float(source.get("score", 0)):.2f}'
            )
            st.text(source.get("chunk", ""))


def render_message(index, message):
    """画一条历史消息（用户气泡 / AI 答案卡）。"""
    if message["role"] == "user":
        with st.chat_message("user", avatar="🧑"):
            st.markdown(message["content"])
        return

    with st.chat_message("assistant", avatar="⚙️"):
        st.markdown(assistant_head_html(message.get("time", "")),
                    unsafe_allow_html=True)
        if message.get("error"):
            st.error(message["content"])
        else:
            st.markdown(format_answer(message["content"]))
        render_sources(message.get("sources"), index)


def answer_question(question, history_before):
    """检索 + 调模型 + 把本轮回答写进界面和聊天记录。"""
    search_query = build_search_query(question, history_before)

    with st.chat_message("assistant", avatar="⚙️"):
        st.markdown(assistant_head_html(now_hhmm()), unsafe_allow_html=True)
        body = st.empty()
        body.markdown('<div class="bp-thinking">正在检索资料…</div>',
                      unsafe_allow_html=True)

        try:
            hits = retrieve(search_query, top_k)
            if not hits and search_query != question:
                hits = retrieve(question, top_k)
        except Exception as error:          # noqa: BLE001
            st.caption(f"语义检索出错，已自动改用关键词检索：{error}")
            hits = keyword_hits(search_query, top_k) or keyword_hits(question, top_k)

        if not hits:
            body.markdown(NOT_FOUND)
            st.session_state.messages.append({
                "role": "assistant",
                "content": NOT_FOUND,
                "sources": [],
                "time": now_hhmm(),
            })
            return

        sources = [
            {
                "ref": hit["ref"],
                "score": hit["score"],
                "kind": hit["kind"],
                "chunk": hit["chunk"],
                "index": hit["index"],
                "page": hit.get("page"),
            }
            for hit in hits
        ]
        api_messages = build_api_messages(question, hits, history_before, pdf_name)

        body.markdown('<div class="bp-thinking">正在思考…</div>',
                      unsafe_allow_html=True)
        answer, error = stream_chat(api_messages, body)

        if not answer:
            body.empty()
            if error:
                # 一个字都没收到：当成报错记下来，但不再喂回模型
                message = f"❌ 调用聊天模型出错：{error}"
                st.error(message)
                st.session_state.messages.append({
                    "role": "assistant", "content": message,
                    "error": True, "time": now_hhmm(),
                })
            else:
                message = "⚠️ 模型没有返回内容，请再试一次。"
                st.warning(message)
                st.session_state.messages.append({
                    "role": "assistant", "content": message,
                    "time": now_hhmm(),
                })
            return

        if error:
            st.warning(f"⚠️ 回答没有生成完整：{error}")

        st.session_state.messages.append({
            "role": "assistant",
            "content": answer,
            "sources": sources,
            "time": now_hhmm(),
        })
        render_sources(sources, len(st.session_state.messages) - 1)


def render_empty_state():
    """已加载文档、还没开始聊时的引导。"""
    st.markdown(EMPTY_HTML, unsafe_allow_html=True)
    examples = [
        "雷诺数怎么计算？",
        "齿轮常见的失效形式有哪些？",
        "液压系统由哪些部分组成？",
    ]
    with st.container(key="examples"):
        cols = st.columns(3, gap="small")
        for i, (col, text) in enumerate(zip(cols, examples)):
            with col:
                if st.button(text, key=f"example_{i}", use_container_width=True):
                    st.session_state["pending_question"] = text
                    st.rerun()


# ===========================================================================
# 9. 主流程
# ===========================================================================
if not DEEPSEEK_KEY:
    render_topbar(has_pdf=False)
    st.error(
        "❌ 没有找到 DEEPSEEK_API_KEY。\n\n"
        "在 `.streamlit/secrets.toml` 里写上：`DEEPSEEK_API_KEY = \"sk-你的key\"`"
    )
    st.stop()

chat_client = OpenAI(api_key=DEEPSEEK_KEY, base_url="https://api.deepseek.com")

pdf_bytes = st.session_state.get("pdf_bytes")
pdf_name = st.session_state.get("pdf_name") or "manual.pdf"

# ---- 还没上传文档：一张上传卡片 ----
if not pdf_bytes:
    render_topbar(has_pdf=False)

    pdf_error = st.session_state.pop("pdf_error", None)
    if pdf_error:
        st.error(pdf_error)

    with st.container(key="hero"):
        st.markdown(HERO_HTML, unsafe_allow_html=True)
        hero_file = st.file_uploader(
            "选择或拖入 PDF", type=["pdf"], key="upload_first",
            label_visibility="collapsed",
        )
        st.markdown(HERO_HINT, unsafe_allow_html=True)

    if hero_file is not None and not _file_already_used(hero_file):
        _remember_pdf(hero_file)
        st.rerun()
    st.stop()

# ---- 解析 PDF ----
try:
    with st.spinner("正在解析 PDF…"):
        pdf_chunks, pdf_pages, page_count = extract_chunks(pdf_bytes, CHUNK_SIZE)
except Exception as error:                  # noqa: BLE001
    st.session_state["pdf_bad_id"] = st.session_state.get("pdf_upload_id")
    st.session_state["pdf_error"] = f"❌ 这个文件不是有效的 PDF，或者已经损坏：{error}"
    _forget_pdf()
    st.rerun()

if not pdf_chunks:
    st.session_state["pdf_bad_id"] = st.session_state.get("pdf_upload_id")
    st.session_state["pdf_error"] = (
        "❌ 这个 PDF 里抽不出任何文字（可能是扫描件/图片版），需要先做 OCR。"
    )
    _forget_pdf()
    st.rerun()

# ---- 换文档就清空对话，避免串上下文 ----
file_id = pdf_fingerprint(pdf_bytes)
if st.session_state.get("chat_file_id") != file_id:
    if st.session_state.get("chat_file_id") is not None and st.session_state.messages:
        st.session_state["chat_reset_notice"] = True
    st.session_state["chat_file_id"] = file_id
    st.session_state.messages = []

# ---- 顶部工具栏 ----
mode, top_k, status_slot = render_topbar(
    pdf_name=pdf_name,
    chunk_count=len(pdf_chunks),
    has_pdf=True,
)

# ---- 底部输入框：先拿到本轮的提问 ----
prompt = st.chat_input("接着问，或输入新的问题…")
pending_question = st.session_state.pop("pending_question", None)

question = prompt.strip() if isinstance(prompt, str) and prompt.strip() else None
if question is None and pending_question:
    question = pending_question

if question:
    st.session_state.messages.append({
        "role": "user",
        "content": question,
        "time": now_hhmm(),
    })

# ---- 对话区 ----
collection = None

with st.container(key="chat"):
    build_slot = st.empty()

    if DASHSCOPE_KEY and not mode.startswith("关键词"):
        status_slot.markdown(status_html("INDEXING…", "busy"), unsafe_allow_html=True)
        try:
            with build_slot.container():
                collection = get_vector_collection(
                    pdf_chunks,
                    pdf_pages,
                    DASHSCOPE_KEY,
                    vector_store.EMBEDDING_MODEL,
                    vector_store.DEFAULT_PERSIST_DIR,
                    st.session_state.get("rebuild_version", 0),
                    pdf_name,
                )
            build_slot.empty()
            status_slot.markdown(
                status_html("SEMANTIC SEARCH · READY", "ready"),
                unsafe_allow_html=True,
            )
        except Exception as error:          # noqa: BLE001
            collection = None
            status_slot.markdown(
                status_html("KEYWORD FALLBACK", "warn"), unsafe_allow_html=True
            )
            st.warning(f"语义检索不可用，已切换到关键词检索：{error}")
    else:
        status_slot.markdown(status_html("KEYWORD SEARCH", "ready"),
                             unsafe_allow_html=True)

    if st.session_state.pop("chat_reset_notice", False):
        st.info("🔄 检测到换了文档，已自动清空之前的对话，避免把两份资料的上下文串在一起。")

    if not st.session_state.messages:
        render_empty_state()

    for index, message in enumerate(st.session_state.messages):
        render_message(index, message)

    if question:
        answer_question(question, st.session_state.messages[:-1])