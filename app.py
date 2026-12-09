import os
import streamlit as st
from openai import OpenAI

# 1. 网页头部设置
st.set_page_config(page_title="机械 AI 助手", page_icon="⚙️")
st.title("⚙️ 机械知识 AI 助手")
st.markdown("这是一个基于 DeepSeek 大模型的私有知识库问答工具。")

# 2. 初始化客户端
client = OpenAI(
    api_key=os.getenv("DEEPSEEK_API_KEY"),
    base_url="https://api.deepseek.com"
)
# 3. 读取本地资料
try:
    with open("notes.txt", "r", encoding="utf-8") as f:
        notes_content = f.read()
except FileNotFoundError:
    st.error("❌ 找不到 notes.txt 文件，请检查文件是否在同级目录下。")
    notes_content = ""

# 4. 网页交互输入框
question = st.text_input("请输入你的问题：", placeholder="例如：齿轮失效有哪几种形式？")

# 5. 点击按钮触发逻辑
if st.button("发送问题", type="primary"):
    if question:
        with st.spinner("AI 正在查阅资料..."):
            prompt = f"""
            请你作为机械专业助手，只根据以下提供的资料回答问题。如果资料中没有答案，请直接回答“资料中未提及”，不要自己编造。
            
            【资料】：
            {notes_content}
            
            【问题】：
            {question}
            """
            
            try:
                response = client.chat.completions.create(
                    model="deepseek-flash",
                    messages=[{"role": "user", "content": prompt}]
                )
                st.success("AI 回答完毕：")
                st.info(response.choices[0].message.content)
            except Exception as e:
                st.error(f"调用 API 出错啦，请检查环境变量设置：{e}")
    else:
        st.warning("请先输入问题哦！")