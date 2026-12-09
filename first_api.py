import os
from openai import OpenAI

client = OpenAI(
    api_key=os.getenv("DEEPSEEK_API_KEY"),
    base_url="https://api.deepseek.com"
)

# 1. 读取你的笔记文件
with open("notes.txt", "r", encoding="utf-8") as f:
    notes_content = f.read()

# 2. 设置你的问题
question = "根据笔记，齿轮失效有哪几种形式？" # 换成你想问的问题

# 3. 拼接提示词（让AI只根据资料回答）
prompt = f"""
请你作为机械专业助手，只根据以下提供的资料回答问题。如果资料中没有答案，请直接回答“资料中未提及”，不要自己编造。

【资料】：
{notes_content}

【问题】：
{question}
"""

# 4. 发送请求
response = client.chat.completions.create(
    model="deepseek-flash",
    messages=[
        {"role": "user", "content": prompt}
    ]
)

print("\n--- AI 的回答 ---")
print(response.choices[0].message.content)