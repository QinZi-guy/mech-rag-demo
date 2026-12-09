# 机械知识 AI 助手（RAG）

用 **Streamlit + PyPDF2 + ChromaDB + 阿里云百炼 Embedding** 搭的一个极简 RAG 网页应用：
把一本机械手册 PDF 切块、向量化后存进本地 ChromaDB，用户提问时做**语义检索**，
再把最相关的原文片段交给大模型回答。

## 它是怎么工作的

```
PDF ──PyPDF2──> 3429 个 500 字文本块
                      │
                      ├─ 百炼 qwen3.7-text-embedding-flash 逐批(20条/次)算向量
                      │
                      └─> ChromaDB（本地文件夹 chroma_db/，余弦相似度）

用户提问 ──> 同样算成向量 ──> ChromaDB 找最相似的 3 块 ──> 拼进提示词 ──> DeepSeek 回答
```

## 功能

- **语义检索**：问“雷诺数公式”，即使原文写的是“雷诺数的计算公式为…”，也能命中
- **向量持久化**：用 `chromadb.PersistentClient` 存到本地 `chroma_db/` 文件夹，
  第二次打开网页直接读磁盘（约 0.3 秒），**完全不调用 Embedding API、不花钱**
- PDF 换内容后会自动检测并重建索引（比对条数 + md5 指纹）
- 侧边栏有「🔄 强制重建向量库」按钮，需要时可以手动重建
- 侧边栏可以切换「语义检索 / 关键词检索」，方便对比两种效果
- 自动把 AI 回答里的 LaTeX 公式转成普通文本，避免页面显示乱码
- 页面上能展开查看命中的原文片段和相似度分数

## 文件说明

| 文件 | 作用 |
| --- | --- |
| `app.py` | Streamlit 网页主程序 |
| `vector_store.py` | 向量化 + ChromaDB 建库 + 语义检索 |
| `retriever.py` | 纯 Python 关键词检索（兜底 / 对比用） |
| `first_api.py` | 最基础的 API 调用示例 |
| `test_pdf.py` | 单独测试 PDF 提取与切块 |
| `notes.txt` | `first_api.py` 用的小段资料 |
| `.streamlit/secrets.toml.example` | 密钥配置模板 |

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

### 3. 准备 PDF

把 PDF 命名为 `manual.pdf`（或 `manual.PDF`）放到项目根目录。

> 本仓库不含该 PDF：体积大（68 MB），且属于有版权的出版物。

### 4. 启动

```bash
streamlit run app.py
```

首次启动会解析 PDF（约 1 分钟），然后开始向量化 3429 块
（约 172 次请求，1~3 分钟，消耗约 170 万 token）。

## 成本参考

`qwen3.7-text-embedding-flash` 约 0.000125 元 / 千 token，新用户有 100 万 token 免费额度。
这份手册约 171 万字，建一次库大致在几毛钱以内，之后不重复收费。

## 部署到 Streamlit Cloud

1. 推到 GitHub（确认 `secrets.toml` 和 `chroma_db/` 没被上传）
2. Streamlit Cloud 新建 App，指向 `app.py`
3. **App settings → Secrets** 里填上面两个 key
4. 注意云端没有你的 PDF；而且云端磁盘是临时的，每次重启都会重新建库

## 常见问题

**Q：报错 `Incorrect API key provided`**
百炼的 key 和 DeepSeek 的 key 是两套，别填反了；确认百炼已开通。

**Q：报错 `Dim` / `dimension mismatch`**
换了 embedding 模型但没删旧库。删掉 `chroma_db/` 文件夹重启即可。
（正常情况程序会自动检测指纹重建）

**Q：检索结果不准**
把 top_k 从 3 调到 5~8，或者说明你的 500 字切块把句子切断了，可以改成带重叠的切法。

**Q：怎么确认没有重复调用 Embedding API**
页面加载后如果显示「📦 使用的是本地已存的向量，本次没有调用 Embedding API」，
就说明读的是 `chroma_db/` 里的旧数据。整个加载过程应该只有解析 PDF 的几十秒。

**Q：改了切块方式 / 换了 PDF，但检索结果还是旧的**
正常情况会自动重建（比对条数和内容指纹）。如果没生效，删掉 `chroma_db/` 文件夹重启，
或点侧边栏的「🔄 强制重建向量库」。

**Q：扫描版 PDF 抽不出文字**
`extract_text()` 对图片型 PDF 无效，需要先做 OCR。