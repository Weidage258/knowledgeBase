"""
本地知识库 RAG Demo
基于 LangChain + Ollama + Chroma 实现文档上传、向量化、检索问答（SSE 流式输出）
"""

import os
import json
import asyncio
from pathlib import Path
from typing import AsyncGenerator

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from sse_starlette.sse import EventSourceResponse

from langchain_text_splitters import RecursiveCharacterTextSplitter, MarkdownTextSplitter
from langchain_community.embeddings import OllamaEmbeddings
from langchain_community.llms import Ollama
from langchain_community.vectorstores import Chroma
from langchain_core.documents import Document

# ============================================================
# 核心配置 —— Ollama 服务地址、模型名称、持久化路径
# ============================================================
OLLAMA_BASE_URL = "http://172.16.170.16:11434"  # Ollama 服务地址
LLM_MODEL = "qwen3.5:27b"                       # 对话大模型
EMBEDDING_MODEL = "qwen3-embedding:4b"           # 向量嵌入模型

CHROMA_PERSIST_DIR = "./chroma_db"   # Chroma 本地持久化目录
UPLOAD_DIR = "./uploads"             # 上传文件存储目录

# 确保目录存在
os.makedirs(CHROMA_PERSIST_DIR, exist_ok=True)
os.makedirs(UPLOAD_DIR, exist_ok=True)

# ============================================================
# 初始化 Embedding 模型（用于文本向量化）
# ============================================================
embedding_model = OllamaEmbeddings(
    model=EMBEDDING_MODEL,
    base_url=OLLAMA_BASE_URL,
)

# ============================================================
# 初始化 Chroma 向量数据库（本地持久化）
# ============================================================
vector_store = Chroma(
    persist_directory=CHROMA_PERSIST_DIR,
    embedding_function=embedding_model,
)

# ============================================================
# 初始化 LLM（用于基于检索上下文生成回答）
# ============================================================
llm = Ollama(
    model=LLM_MODEL,
    base_url=OLLAMA_BASE_URL,
    temperature=0.7,
)

# ============================================================
# 文本切片器配置
# chunk_size=500: 每个文本块最大 500 字符
# chunk_overlap=50: 相邻块之间重叠 50 字符，保证语义连续性
# ============================================================
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=50,
    separators=["\n\n", "\n", "。", "！", "？", ".", "!", "?", " ", ""],
)

# ============================================================
# RAG 提示词模板（中文）
# ============================================================
RAG_PROMPT_TEMPLATE = """你是一个专业的知识库问答助手。请严格根据下方提供的参考资料来回答用户的问题。

要求：
1. 只基于参考资料中的内容进行回答，不要编造信息
2. 如果参考资料中没有相关信息，请如实说明"根据现有知识库内容，未找到相关信息"
3. 回答要简洁、准确、条理清晰
4. 适当引用参考资料中的关键内容

参考资料：
{context}

用户问题：{question}

请基于以上参考资料回答："""

# ============================================================
# FastAPI 应用实例
# ============================================================
app = FastAPI(title="本地知识库 RAG Demo", version="1.0.0")

# CORS 中间件 —— 允许前端跨域访问
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ============================================================
# 根路由 —— 返回前端页面
# ============================================================
@app.get("/", response_class=HTMLResponse)
async def root():
    """返回前端 index.html 页面"""
    html_path = Path(__file__).parent / "index.html"
    return HTMLResponse(content=html_path.read_text(encoding="utf-8"))


# ============================================================
# 文档上传接口：接收 TXT/PDF 文件 → 文本切片 → 向量化 → 存入 Chroma
# ============================================================
@app.post("/upload")
async def upload_document(file: UploadFile = File(...)):
    """
    文档上传与向量化流程：
    1. 校验文件类型（支持 TXT / PDF / MD）
    2. 读取文件内容
    3. 使用合适的切片器切片（MD 使用 MarkdownTextSplitter，其他使用 RecursiveCharacterTextSplitter）
    4. 通过 OllamaEmbeddings 向量化
    5. 存入 Chroma 本地持久化数据库
    """
    # 校验文件扩展名
    filename = file.filename or ""
    ext = os.path.splitext(filename)[1].lower()
    if ext not in (".txt", ".pdf", ".md"):
        raise HTTPException(status_code=400, detail="仅支持 .txt、.pdf 和 .md 格式文件")

    # 保存上传文件到本地
    file_path = os.path.join(UPLOAD_DIR, filename)
    content = await file.read()
    with open(file_path, "wb") as f:
        f.write(content)

    # 根据文件类型提取文本内容
    if ext in (".txt", ".md"):
        text = content.decode("utf-8", errors="ignore")
    elif ext == ".pdf":
        # 使用 pypdf 提取 PDF 文本
        from pypdf import PdfReader
        import io
        reader = PdfReader(io.BytesIO(content))
        text = "\n".join(page.extract_text() or "" for page in reader.pages)
    else:
        raise HTTPException(status_code=400, detail="不支持的文件格式")

    if not text.strip():
        raise HTTPException(status_code=400, detail="文件内容为空，无法处理")

    # 文本切片 —— 根据文件类型选择切片器
    # .md 文件使用 MarkdownTextSplitter，按标题和 Markdown 语法结构切分，保留语义完整性
    # 其他文件使用 RecursiveCharacterTextSplitter，按通用语义边界切分
    if ext == ".md":
        md_splitter = MarkdownTextSplitter(
            chunk_size=500,
            chunk_overlap=50,
        )
        chunks = md_splitter.split_text(text)
    else:
        chunks = text_splitter.split_text(text)

    # 构造 LangChain Document 对象（附带元数据）
    documents = [
        Document(
            page_content=chunk,
            metadata={"source": filename, "chunk_index": i},
        )
        for i, chunk in enumerate(chunks)
    ]

    # 向量化并存入 Chroma
    vector_store.add_documents(documents)

    return {
        "message": f"文件 '{filename}' 上传成功",
        "chunks": len(chunks),
        "filename": filename,
    }


# ============================================================
# SSE 流式问答接口：检索 Chroma → 组装 Prompt → 流式调用 LLM
# ============================================================
@app.post("/chat")
async def chat(request: dict):
    """
    RAG 问答流程（SSE 流式输出）：
    1. 接收用户问题
    2. 基于 Chroma 向量数据库进行相似度检索（Top-K）
    3. 将检索到的上下文与问题组装成 Prompt
    4. 调用 Ollama LLM 流式生成回答
    5. 通过 SSE 逐 token 返回给前端
    """
    question = request.get("question", "").strip()
    if not question:
        raise HTTPException(status_code=400, detail="问题不能为空")

    # 相似度检索 —— 从 Chroma 中取 Top 4 相关文档片段
    docs = vector_store.similarity_search(question, k=4)

    # 拼接检索到的上下文
    context = "\n\n".join([doc.page_content for doc in docs]) if docs else "（未检索到相关内容）"

    # 组装最终 Prompt
    prompt = RAG_PROMPT_TEMPLATE.format(context=context, question=question)

    async def event_generator() -> AsyncGenerator:
        """SSE 异步生成器 —— 逐 chunk 流式输出 LLM 回答"""
        try:
            # Ollama 的 stream 模式：逐 token 返回
            for chunk in llm.stream(prompt):
                if chunk:
                    yield {
                        "event": "message",
                        "data": json.dumps({"content": chunk}, ensure_ascii=False),
                    }
                # 让出控制权，避免阻塞事件循环
                await asyncio.sleep(0)

            # 发送完成信号
            yield {
                "event": "done",
                "data": json.dumps({"content": "", "sources": [doc.page_content[:100] for doc in docs]}, ensure_ascii=False),
            }
        except Exception as e:
            yield {
                "event": "error",
                "data": json.dumps({"content": f"生成回答时出错: {str(e)}"}, ensure_ascii=False),
            }

    return EventSourceResponse(event_generator())


# ============================================================
# 获取知识库统计信息
# ============================================================
@app.get("/stats")
async def get_stats():
    """返回当前知识库的基本统计信息"""
    collection = vector_store._collection
    count = collection.count()
    uploaded_files = os.listdir(UPLOAD_DIR) if os.path.exists(UPLOAD_DIR) else []
    return {
        "total_chunks": count,
        "uploaded_files": uploaded_files,
    }


# ============================================================
# 启动入口
# ============================================================
if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8001)
