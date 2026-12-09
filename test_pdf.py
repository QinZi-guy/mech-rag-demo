import PyPDF2

# 注意：仓库里没有这个 PDF（体积大 + 有版权），需要你自己放到同级目录
PDF_FILE = "manual.PDF"

with open(PDF_FILE, "rb") as file:
    
    # 2. 创建 PDF 阅读器对象
    reader = PyPDF2.PdfReader(file)
    
    # 3. 准备一个空字符串，用来把每一页的文字都拼起来
    full_text = ""
    
    # 4. 遍历 PDF 里的每一页
    for page in reader.pages:
        # 提取当前页的文字
        text = page.extract_text()
        
        # 把这一页的字加到全文里，加个换行符防止连在一起
        if text:
            full_text += text + "\n"
            
    # 5. 打印结果（为了防止刷屏，我们只打印前 500 个字看看效果）
    print("--- PDF 内容提取成功，以下是前 500 个字 ---")
    print(full_text[:500])
# --- 接在你之前打印前500字的代码下面 ---

chunk_size = 500  # 我们设定每 500 个字切一刀
chunks = []       # 准备一个空列表装碎块

# 用一个 for 循环，每次跳过 500 个字
for i in range(0, len(full_text), chunk_size):
    # 切片截取 500 个字
    chunk = full_text[i : i + chunk_size]
    chunks.append(chunk)

# 打印结果看看
print("\n==============================")
print(f"✅ 切块成功！总共切成了 {len(chunks)} 块！")
print(f"👉 第 10 块的内容是：\n{chunks[10]}")
# --- 接在切块代码的下面 ---

# 1. 模拟用户在网页上问的问题
question = "液压系统的组成是什么？" 
print(f"\n用户提问：{question}")

# 2. 准备一个空列表，用来装找到的相关资料
found_chunks = []

# 3. 遍历所有的 3429 个块
for chunk in chunks:
    # 如果“液压系统”这几个字在这个块里，我们就认为它相关，把它存起来
    # （这是最简陋的做法，但最容易理解）
    if "液压系统" in chunk:
        found_chunks.append(chunk)

# 4. 看看我们找到了几个相关的块
print(f"✅ 检索完毕！找到了 {len(found_chunks)} 个相关的文本块。")

# 5. 如果我们找到了，就把它们拼成一大段长文本，准备喂给大模型
if len(found_chunks) > 0:
    context = "\n\n".join(found_chunks) # 把找到的块用换行符连起来
    
    print("\n--- 以下是要发给大模型的参考资料 ---")
    print(context[:1000]) # 为了防止刷屏，只打印前 1000 个字看看
else:
    print("❌ 资料库中没找到相关内容。")