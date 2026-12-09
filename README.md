# 机械知识 AI 助手（简易 RAG）

一个用 **Streamlit + PyPDF2 + OpenAI SDK（DeepSeek）** 写的极简 RAG 网页应用：
把一本机械手册 PDF 切块后在本地做关键词检索，再把命中的原文片段交给大模型回答。

不需要 LangChain、不需要向量数据库，检索部分（`retriever.py`）只用 Python 标准库。

## 功能

- 读取 PDF → 按 500 字切块 → 缓存到内存（首次约 1 分钟，之后秒开）
- **关键词检索**：中文按“双字组合”切词 + BM25 式打分排序，解决“雷诺数公式”匹配不到“雷诺数的计算公式”的问题
- 回答严格基于检索到的原文，找不到就说“资料中未提及”
- 自动把 AI 回答里的 LaTeX 公式转成普通文本，避免页面显示乱码
- 页面上可以展开查看命中的原文块和分数，方便调试检索效果

## 文件说明

| 文件 | 作用 |
| --- | --- |
| `app.py` | Streamlit 网页主程序 |
| `retriever.py` | 检索模块（切词 + 打分），可单独运行看演示 |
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

复制模板文件，把你的 key 填进去：

```bash
cp .streamlit/secrets.toml.example .streamlit/secrets.toml
```

`.streamlit/secrets.toml`：

```toml
DEEPSEEK_API_KEY = "sk-你的key"
```

也可以改用环境变量：

```powershell
# Windows PowerShell
$env:DEEPSEEK_API_KEY = "sk-你的key"
```

```bash
# macOS / Linux
export DEEPSEEK_API_KEY="sk-你的key"
```

### 3. 准备 PDF

把你的 PDF 命名为 `manual.pdf`（或 `manual.PDF`）放到项目根目录。
程序启动时会自动查找，找不到会在页面上提示。

> 本仓库不包含该 PDF：体积大（68 MB），且属于有版权的出版物。

### 4. 启动

```bash
streamlit run app.py
```

浏览器打开 http://localhost:8501 。首次启动需要解析 PDF，大约等 1 分钟。

## 部署到 Streamlit Cloud

1. 把仓库推到 GitHub（确认 `secrets.toml` 没有被一起推上去）
2. 在 Streamlit Cloud 新建 App，选中这个仓库和 `app.py`
3. 在 **App settings → Secrets** 里填入 `DEEPSEEK_API_KEY = "sk-你的key"`
4. 如果要让线上也能用，需要自己想办法提供 PDF（比如私有的对象存储），**不要**把有版权的书传上去

## 已知限制

- 检索是纯关键词匹配，不理解语义；问题措辞和书上差太远时可能命中不准
- 500 字硬切会把句子和表格切断，命中块前后相邻的内容不会自动带上
- 扫描版（图片型）PDF 没有文字层，`extract_text()` 抽不出内容，需要先做 OCR