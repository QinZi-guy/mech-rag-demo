> 👉 **在线体验**：[点击打开](https://mech-rag-demo-csyrqz3r83mhtdv55wnnje.streamlit.app/)
# 机械知识 AI 助手（RAG）

用 **Streamlit + PyPDF2 + ChromaDB + 阿里云百炼 Embedding** 搭的一个极简 RAG 网页应用：
在网页上**上传任意 PDF**，程序自动切块、向量化后存进本地 ChromaDB，
用户提问时做**语义检索**，再把最相关的原文片段连同**最近几轮对话**一起交给大模型回答，
像 ChatGPT 一样可以连续追问。

界面是「蓝图工坊」风格：坐标纸背景 + 一张悬浮的白色图纸 + 蓝色技术标注。

## 它是怎么工作的

```
用户上传 PDF ──st.file_uploader──> 字节流 ──PyPDF2(io.BytesIO)──> 500 字文本块
                                                                    │
                                        ├─ 百炼 qwen3.7-text-embedding-flash（20条/批）
                                        │
                                        └─> ChromaDB PersistentClient（本地 chroma_db/）

用户提问 ──> 同样算成向量 ──> ChromaDB 找最相似的 3 块 ──> 拼进提示词（+ 最近几轮对话）──> DeepSeek 回答
```

## 功能

- **网页上传 PDF**：拖一个文件进去就行，不用改代码、不用提前放好文件
- **蓝图工坊界面**：整页是一张悬浮的“图纸”，顶栏放品牌、文档胶囊、检索状态和设置；
  上传和检索设置都收进弹层，主区域只留对话
- **多轮对话**：像 ChatGPT 一样接着聊。聊天记录存在 `st.session_state.messages` 里，
  每次提问都会把最近几轮对话一起发给模型，所以可以先问「雷诺数怎么计算」，
  再追问「它的单位是什么」；AI 回答逐字流式显示
- **追问也能检索准**：问「它的单位是什么」时，会带着上一个问题一起去检索，不会搜不到
- **换文档自动清空对话**：避免上一份资料的上下文串到新资料里；右上角 ⚙ 设置里也有
  「🆕 开始新对话」可以随时手动重开（不会动向量库）
- **语义检索**：问“雷诺数公式”，即使原文写的是“雷诺数的计算公式为…”，也能命中
- **向量持久化**：用 `chromadb.PersistentClient` 存到本地 `chroma_db/`，
  同一份文档第二次打开直接读磁盘（约 0.3 秒），**完全不调用 Embedding API、不花钱**
- **换文档不串味**：上传新 PDF 时会自动重建；右上角 ⚙ 设置里还有「🗑️ 清空 / 🔄 重建」手动兜底
- 顶部文档胶囊显示当前文件名和文本块数量
- 右上角 ⚙ 设置里可以切换「语义检索 / 关键词检索」，方便对比两种效果
- 自动把 AI 回答里的 LaTeX 公式转成普通文本，避免页面显示乱码
- 每条回答下方都有来源胶囊，点「查看检索片段」能核对原文和相似度分数

## 界面预览

首页（上传 PDF）：

![界面：上传首页](mockups/implemented-home.png)

对话界面（示例对话）：

![界面：聊天](mockups/implemented-chat.png)

## 文件说明

| 文件 | 作用 |
| --- | --- |
| `app.py` | Streamlit 网页主程序 |
| `styles.css` | 蓝图工坊主题样式（坐标纸、图纸框、气泡、输入框） |
| `.streamlit/config.toml` | Streamlit 主题色和工具栏配置 |
| `vector_store.py` | 向量化 + ChromaDB 建库 + 语义检索 |
| `retriever.py` | 纯 Python 关键词检索（兜底 / 对比用） |
| `first_api.py` | 最基础的 API 调用示例 |
| `test_pdf.py` | 单独测试 PDF 提取与切块 |
| `notes.txt` | `first_api.py` 用的小段资料 |
| `.streamlit/secrets.toml.example` | 密钥配置模板 |
| `mockups/` | README 里用的界面截图 |
| `mockups/design-drafts/` | 早期三个界面方案（A/B/C）的 HTML 草稿与截图 |
| `.gitignore` / `.gitattributes` | 忽略密钥 / PDF / 向量库；统一换行符 |

## 运行方法

### 1. 安装依赖

```bash
pip install -r requirements.txt
```

### 2. 配置 API Key（**不要写进代码**）

复制模板再填 key：

```bash
cp .streamlit/secrets.toml.example .streamlit/secrets.toml
```

`.streamlit/secrets.toml`：

```toml
DEEPSEEK_API_KEY = "sk-你的 DeepSeek key"     # 负责回答问题
DASHSCOPE_API_KEY = "sk-你的百炼 key"          # 负责算 embedding
```

也可以改用环境变量 `DEEPSEEK_API_KEY` / `DASHSCOPE_API_KEY`。

> 只配了 `DEEPSEEK_API_KEY` 也能跑，但会自动降级成关键词检索。

### 3. 启动

```bash
streamlit run app.py
```

打开网页后在页面上**直接拖入一个 PDF** 即可。

首次上传会解析 PDF、切块并向量化（约 1~3 分钟，视文档大小而定）。
之后同一份文档再上传时，会直接复用 `chroma_db/` 里的向量，只花解析时间。

> 不需要提前把 PDF 放在项目目录里，仓库也不包含任何 PDF。

> **注意**：蓝图主题的 CSS 是按 Streamlit **1.68** 的页面结构写的，
> `requirements.txt` 里已经锁到 `streamlit==1.68.0`。
> 如果以后升级 Streamlit 后出现样式错位，优先检查 `styles.css` 里的
> `data-testid` 和 `.st-key-*` 选择器是否还对得上。

## 成本参考

`qwen3.7-text-embedding-flash` 约 0.000125 元 / 千 token，新用户有 100 万 token 免费额度。
一本 170 万字的手册建一次库大致在几毛钱以内；之后只要不换文档、不点重建，就不会再收费。

## 部署到 Streamlit Cloud

1. 推到 GitHub（确认 `secrets.toml` 和 `chroma_db/` 没被上传）
2. Streamlit Cloud 新建 App，指向 `app.py`
3. **App settings → Secrets** 里填上面两个 key
4. 注意：云端磁盘是临时的，容器重启后 `chroma_db/` 会丢失，需要重新上传 PDF 建库

## 常见问题

**Q：报错 `Incorrect API key provided`**
百炼的 key 和 DeepSeek 的 key 是两套，别填反了；确认百炼已开通。

**Q：报错 `Dim` / `dimension mismatch`**
换了 embedding 模型但没删旧库。打开右上角 ⚙ 设置，点「🗑️ 清空」，或删掉 `chroma_db/` 文件夹重启。

**Q：上传了一份新 PDF，会不会和旧数据混在一起？**
不会。程序用内容指纹判断，新文档会自动替换旧文档的向量；
你也可以在右上角 ⚙ 设置里先点「🗑️ 清空」（需要先勾选确认框）从零开始。

**Q：换了一份 PDF，为什么聊天记录被清空了？**
旧回答是依据上一份资料说的，继续带着它对话会让模型串上下文，
所以换文档时会自动清空聊天记录，并提示「检测到换了文档」。
这是故意的，不是 bug。

**Q：聊得久了会不会超过模型的上下文长度？**
不会。每次只带最近 6 轮对话（`MAX_HISTORY_MESSAGES = 12`），
并且总字数超过 6000 字就截断（`MAX_HISTORY_CHARS`），
这两个值都在 `app.py` 顶部，可以自己调。

**Q：检索结果不准**
把 top_k 从 3 调到 5~8，或者说明你的 500 字切块把句子切断了，可以改成带重叠的切法。

**Q：怎么确认没有重复调用 Embedding API**
首次建库时，对话区会出现「🔨 正在向量化 …」的进度；
建好之后顶部状态变成 `SEMANTIC SEARCH · READY`。
同一份文档再次打开时，程序直接读 `chroma_db/` 里的旧向量，只会花解析 PDF 的时间。

**Q：改了切块方式 / 换了 PDF，但检索结果还是旧的**
正常情况会自动重建（比对条数和内容指纹）。如果没生效，打开右上角 ⚙ 设置，
点「🗑️ 清空」或「🔄 重建」。

**Q：扫描版 PDF 抽不出文字**
`extract_text()` 对图片型 PDF 无效，页面会给出提示，需要先做 OCR。

WorkBuddy 接力测试 2026-12-18
