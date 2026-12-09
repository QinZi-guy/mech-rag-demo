import os
import re

import streamlit as st
from openai import OpenAI
import PyPDF2

from retriever import search_chunks


# ---------------------------------------------------------------------------
# API Key 读取：绝对不要把 key 写进代码里（否则会跟着仓库一起上传到 GitHub）
# 按下面顺序查找，找到哪个用哪个：
#   1. .streamlit/secrets.toml 里的 DEEPSEEK_API_KEY（本地开发 / Streamlit Cloud）
#   2. 环境变量 DEEPSEEK_API_KEY（命令行临时设置也行）
# ---------------------------------------------------------------------------
def get_api_key():
    try:
        key = st.secrets["DEEPSEEK_API_KEY"]      # 读 secrets.toml
        if key:
            return str(key).strip()
    except Exception:
        pass                                       # 没有 secrets.toml 时直接跳过

    key = os.getenv("DEEPSEEK_API_KEY")            # 读环境变量
    if key:
        return key.strip()
    return None


api_key = get_api_key()

# 1. 网页头部设置（必须是第一条 Streamlit 命令，所以要放在任何 st.xxx 之前）
st.set_page_config(page_title="机械 AI 助手", page_icon="⚙️")
st.title("⚙️ 机械知识 AI 助手 (PDF版)")

# 2. 没有 key 就停下来，给出清楚的提示，而不是抛一堆异常
if not api_key:
    st.error(
        "❌ 没有找到 API Key。\n\n"
        "**本地运行**：在项目里新建 `.streamlit/secrets.toml`，写入 `DEEPSEEK_API_KEY = \"sk-你的key\"`。\n\n"
        "**Streamlit Cloud**：在 App settings → Secrets 里填同样的内容。\n\n"
        "参考 `.streamlit/secrets.toml.example` 这个文件。"
    )
    st.stop()

client = OpenAI(
    api_key=api_key,
    base_url="https://api.deepseek.com"
)

# 模型有时会输出 LaTeX（\frac、\nu 这些），Streamlit 的文字框不会渲染它，
# 页面上就会显示成一堆代码。下面这个小函数把常见 LaTeX 写法翻译成普通字符，
# 这样无论模型怎么写，页面上都是人能直接读的公式。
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
    """把 AI 回答里的 LaTeX 公式转成普通文本，避免页面出现“乱码”。"""
    if not text:
        return ""

    text = text.replace("\\\\", "\n")  # LaTeX 的换行

    # \frac{a}{b} -> a/b（多跑两遍，兼容嵌套的分数）
    for _ in range(3):
        new_text = re.sub(r"\\frac\{([^{}]*)\}\{([^{}]*)\}", r"\1/\2", text)
        if new_text == text:
            break
        text = new_text

    text = re.sub(r"\\sqrt\{([^{}]*)\}", r"√(\1)", text)
    text = re.sub(r"\\(?:mathrm|text|mathbf|mathit)\{([^{}]*)\}", r"\1", text)

    # 希腊字母、乘号、不等号等
    for latex, plain in sorted(_LATEX_SYMBOLS.items(), key=lambda kv: -len(kv[0])):
        text = text.replace(latex, plain)

    # Re_{L} -> ReL，去掉下标的花括号
    text = re.sub(r"([A-Za-z])_\{([^{}]*)\}", r"\1\2", text)
    text = re.sub(r"([A-Za-z])_([A-Za-z0-9])", r"\1\2", text)

    # 去掉数学环境的分隔符和剩余反斜杠命令
    for token in (r"\[", r"\]", r"\(", r"\)", "$$", "$"):
        text = text.replace(token, "")
    text = re.sub(r"\\(?:left|right|,|;|!|quad|qquad|displaystyle)", "", text)
    text = re.sub(r"\\[a-zA-Z]+", "", text)
    text = text.replace("\\", "")

    return text.strip()

# 1. 网页头部设置
st.set_page_config(page_title="机械 AI 助手", page_icon="⚙️")
st.title("⚙️ 机械知识 AI 助手 (PDF版)")

# 2. 定义一个带有“缓存”功能的函数来读取和切分 PDF
# @st.cache_data 是 Streamlit 的神器，它会把第一次处理的结果存起来，下次直接读内存，网页就不会卡了
@st.cache_data
def load_and_process_pdf(file_path):
    with open(file_path, "rb") as file:
        reader = PyPDF2.PdfReader(file)
        full_text = ""
        for page in reader.pages:
            text = page.extract_text()
            if text:
                full_text += text + "\n"
    
    # 切块逻辑（和我们刚才测试的一样，每500字一刀）
    chunks = []
    chunk_size = 500
    for i in range(0, len(full_text), chunk_size):
        chunks.append(full_text[i : i + chunk_size])
    return chunks

# 3. 在网页刚加载时，直接调用函数读取资料
# PDF 文件名大小写要小心：Windows 不区分 manual.pdf / manual.PDF，
# 但 GitHub + Streamlit Cloud 跑在 Linux 上是区分的，所以这里自动找一下。
def find_pdf():
    for name in ("manual.pdf", "manual.PDF", "manual.Pdf"):
        if os.path.exists(name):
            return name
    return None


pdf_path = find_pdf()

if pdf_path is None:
    st.error("❌ 找不到 manual.pdf 文件，请把 PDF 放到和 app.py 同一个文件夹里。")
    pdf_chunks = []
else:
    pdf_chunks = load_and_process_pdf(pdf_path)
    st.success(f"✅ 资料库加载成功！共处理了 {len(pdf_chunks)} 个文本块。")

# 4. 网页交互输入框
question = st.text_input("请输入你的问题：", placeholder="例如：液压系统的组成是什么？")

# 5. 点击按钮触发逻辑
if st.button("发送问题", type="primary"):
    if question:
        with st.spinner("AI 正在检索资料并思考..."):
            
            # --- 核心改动：关键词检索 ---
            # search_chunks 会把问题切成关键词（双字组合），给每个块打分排序，
            # 返回最相关的 top_k 块，每块是 {"score": 分数, "index": 块序号, "chunk": 原文}
            results = search_chunks(question, pdf_chunks, top_k=5)
            found_chunks = [item["chunk"] for item in results]
            
            if not found_chunks:
                # 一块都没匹配上：直接告诉用户，不用浪费 token 调 API
                st.warning("资料库里没找到相关内容，换个说法再试试（比如用书上的术语）。")
            else:
                # 把找到的块拼起来，作为上下文
                context = "\n\n".join(found_chunks)  # 最多 5 块，防止 token 超限
                
                # 组装提示词
                prompt = f"""
                请你作为机械专业助手，严格根据以下提供的参考资料回答问题。如果资料中没有答案，请直接回答“资料中未提及”，不要自己编造。
                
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
                    response = client.chat.completions.create(
                        model="deepseek-flash",
                        messages=[{"role": "user", "content": prompt}]
                    )
                    st.success("AI 回答完毕：")
                    # 用 markdown 显示，并先把 LaTeX 转成普通字符，避免出现 \frac、\nu 之类的“乱码”
                    st.markdown(format_answer(response.choices[0].message.content))
                except Exception as e:
                    st.error(f"调用 API 出错啦：{e}")
                
                # 方便你检查检索效果：展开能看到命中了哪些原文块和对应分数
                with st.expander("查看检索到的原文片段（调试用）"):
                    for item in results:
                        st.markdown(f"**得分 {item['score']}** · 第 {item['index']} 块")
                        st.text(item["chunk"])
    else:
        st.warning("请先输入问题哦！")