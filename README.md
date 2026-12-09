# ⚙️ 机械知识 AI 助手 (Mechanical RAG Demo)

这是一个基于 **DeepSeek 大模型** 和 **Streamlit** 搭建的私有知识库问答应用。作为机械专业学生转行 AI 应用开发的第一个练手项目。

## ✨ 功能特点
- **网页交互界面**：使用 Streamlit 搭建，提供类似 ChatGPT 的输入体验。
- **私有数据接入**：读取本地 `notes.txt` 资料，让大模型严格基于该资料回答问题，避免胡编乱造。
- **安全调用**：通过系统环境变量读取 API Key，保障密钥安全。

## 🛠️ 技术栈
- Python
- Streamlit (前端网页框架)
- OpenAI SDK (调用 DeepSeek API)

## 🚀 本地运行指南
1. 克隆本项目到本地。
2. 安装依赖：`pip install openai streamlit`
3. 配置环境变量：`set DEEPSEEK_API_KEY=你的API_KEY`
4. 启动应用：`streamlit run app.py`
