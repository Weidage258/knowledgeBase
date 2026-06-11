# 本地知识库 RAG Demo

基于 LangChain + Ollama + Chroma 实现的本地化 RAG（检索增强生成）知识库系统。

## 技术栈

| 组件 | 技术选型 | 说明 |
|------|----------|------|
| 后端框架 | FastAPI | 高性能异步 Web 框架 |
| LLM 应用框架 | LangChain | 文档处理、向量化、RAG 链 |
| 向量数据库 | Chroma | 本地持久化存储 |
| 大模型服务 | Ollama | 本地部署，数据不出域 |
| 前端 | Vue 3 + TailwindCSS | 单文件 CDN 引入，无需编译 |

## 核心配置

```python
OLLAMA_BASE_URL = "http://172.16.170.16:11434"  # Ollama 服务地址
LLM_MODEL = "qwen3.5:27b"                       # 对话大模型
EMBEDDING_MODEL = "qwen3-embedding:4b"           # 向量嵌入模型
```

## 项目结构

```
knowledgeBase/
├── main.py            # 后端主程序（FastAPI + LangChain RAG）
├── index.html         # 前端单文件（Vue 3 + TailwindCSS）
├── requirements.txt   # Python 依赖
├── README.md          # 项目说明文档
├── uploads/           # 上传文件存储目录（自动创建）
└── chroma_db/         # Chroma 向量数据库持久化目录（自动创建）
```

## 快速开始

### 1. 环境要求

- Python 3.10+
- Ollama 服务（需提前部署并拉取模型）

### 2. 安装依赖

```bash
pip install -r requirements.txt
```

### 3. 启动服务

```bash
python main.py
```

服务启动后访问 http://localhost:8001 即可使用。

## API 接口

### 上传文档

```
POST /upload
Content-Type: multipart/form-data
```

- **参数**: `file` - 支持 `.txt`、`.pdf`、`.md` 格式
- **功能**: 文件上传 → 文本提取 → 智能切片 → 向量化 → 存入 Chroma
- **响应**:
```json
{
  "message": "文件 'example.md' 上传成功",
  "chunks": 12,
  "filename": "example.md"
}
```

### 知识问答

```
POST /chat
Content-Type: application/json
```

- **参数**: `{"question": "你的问题"}`
- **功能**: 相似度检索 Top-4 片段 → 组装 Prompt → LLM 流式生成
- **响应**: SSE 流式返回（Server-Sent Events）

### 统计信息

```
GET /stats
```

- **响应**:
```json
{
  "total_chunks": 128,
  "uploaded_files": ["doc1.txt", "doc2.pdf", "notes.md"]
}
```

## 架构流程

```
┌─────────────┐     ┌─────────────┐     ┌─────────────┐
│   用户上传   │────▶│  文本切片    │────▶│  向量化     │
│  TXT/PDF/MD │     │  Splitter   │     │  Embedding  │
└─────────────┘     └─────────────┘     └──────┬──────┘
                                               │
                                               ▼
┌─────────────┐     ┌─────────────┐     ┌─────────────┐
│  流式回答   │◀────│  LLM 生成   │◀────│  Chroma     │
│   SSE       │     │  Ollama     │     │  向量检索   │
└─────────────┘     └─────────────┘     └─────────────┘
```

## 文本切片策略

| 文件类型 | 切片器 | 说明 |
|----------|--------|------|
| `.txt` | RecursiveCharacterTextSplitter | 按通用语义边界切分 |
| `.pdf` | RecursiveCharacterTextSplitter | 按通用语义边界切分 |
| `.md` | MarkdownTextSplitter | 按 Markdown 标题和语法结构切分，保留文档层级 |

切片参数：
- `chunk_size`: 500 字符
- `chunk_overlap`: 50 字符（保证语义连续性）

## 前端功能

- 深色主题 Vercel/Stripe 工业风格 UI
- 左侧面板：拖拽/点击上传文件、数据概览卡片、已上传文件列表
- 右侧对话区：类 ChatGPT 消息窗口，SSE 流式渲染、Markdown 渲染
- Toast 通知提示上传状态

## 常见问题

### Ollama 连接失败

确保 Ollama 服务已启动，并检查 `OLLAMA_BASE_URL` 配置是否正确。

### 模型未找到

需要提前拉取所需模型：

```bash
ollama pull qwen3.5:27b
ollama pull qwen3-embedding:4b
```

### 端口被占用

修改 `main.py` 最后一行的端口号：

```python
uvicorn.run(app, host="0.0.0.0", port=8002)  # 改为其他端口
```
