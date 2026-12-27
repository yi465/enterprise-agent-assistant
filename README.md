# 企业多轮 Agent 助手（LangGraph）

一个**个人项目**：在已有“企业文档 RAG 后端”之上，用 **LangGraph** 做上层多轮 Agent 编排——模型自己决定要不要调用 `search_docs` 工具（复用 RAG 后端的 `/retrieve`），支持多轮会话（按 `session_id/thread_id` 保存历史）、步数上限、引用返回。

> 当前进度：Day 1（状态图 + 多轮会话 + `search_docs` 工具 + 接口 + 7 条测试）。
> Day 2 计划：`create_ticket` 写操作 + 人工确认（human-in-the-loop）、Agent 评测集、测试。
> Day 3 计划：持久化 checkpointer（SQLite/Postgres）、Docker/README 完善、开源。

## 架构

```
POST /api/v1/agent/chat（session_id + message）
        │
        ▼
    LangGraph（thread_id = session_id，checkpointer 存历史）
START → agent（DeepSeek + 工具清单）
          ├─ 模型返回 tool_calls → tools（执行 search_docs → 调 RAG 后端 /api/v1/retrieve）
          │                          └──────────────→ 回到 agent
          ├─ 模型给最终答案 → END
          └─ 达到 agent_max_steps → END
```

- **State**：`messages`（对话历史，`add_messages` 追加）、`steps`（本轮调模型次数）、`citations`（引用片段）
- **节点（Node）**：`agent`（调模型）、`tools`（执行工具、回传 `ToolMessage`）
- **条件边**：模型是否要调工具 + 步数上限
- **checkpointer**：Day 1 用 `MemorySaver`（内存，重启会丢）；后续换 SQLite/Postgres
- **工具**：`search_docs(query, top_k=5)` —— 调用现有 RAG 项目的 `/retrieve`（需要 RAG 服务在 `RAG_BASE_URL` 运行）
- **模型**：DeepSeek `deepseek-flash`（`langchain-openai` 的 `ChatOpenAI`）

## 目录

```
enterprise-agent-assistant/
├── app/
│   ├── main.py                 # FastAPI 入口、/healthz
│   ├── config.py               # .env 配置
│   ├── api/agent.py            # POST /api/v1/agent/chat
│   └── services/
│       ├── llm.py              # ChatOpenAI（DeepSeek）
│       ├── tools.py            # search_rag（调 RAG 后端）+ @tool search_docs
│       └── graph.py            # LangGraph 状态图 + run_turn
├── tests/                      # pytest（假模型/假检索，不花 API 钱）
├── docker-compose.yml          # 容器映射 8010→8000，RAG_BASE_URL 指向宿主机 8000
├── Dockerfile
├── requirements.txt
├── .env.example
└── README.md
```

## 快速开始

前提：现有 RAG 后端已启动（`http://localhost:8000`，`/healthz` ok），`.env` 填好 `DEEPSEEK_API_KEY`（可从 RAG 项目复制）。

```powershell
cd D:\AI后端\项目\企业多轮Agent助手\enterprise-agent-assistant
docker compose up -d --build
curl.exe http://localhost:8010/healthz
```

问一轮：

```powershell
curl.exe -X POST http://localhost:8010/api/v1/agent/chat `
  -H "Content-Type: application/json" `
  -d '{\"message\":\"在福州分公司，新员工试用期一般为几个月？\"}'
```

返回示例：

```json
{
  "session_id": "a1b2c3...",
  "answer": "在福州分公司，新员工试用期为 1 个月 [1]。",
  "citations": [{"chunk_id": 1, "filename": "employee_handbook_23.md", "chunk_index": 1, "content": "...", "score": 0.78}],
  "steps": 2,
  "max_steps": 4
}
```

多轮：把上次返回的 `session_id` 带上：

```powershell
curl.exe -X POST http://localhost:8010/api/v1/agent/chat `
  -H "Content-Type: application/json" `
  -d '{\"session_id\":\"上一步的id\",\"message\":\"那密码多久换一次？\"}'
```

## 测试

```powershell
docker compose exec -T agent pytest -q   # 预期 7 passed
```

- `tests/test_graph.py`：工具调用→回答（假 LLM/假检索）、多轮历史记忆、步数上限
- `tests/test_api.py`：`/healthz`、`/agent/chat` 路由、`session_id` 透传、空消息 400

## 设计说明 / 已知局限

- 检索能力复用现有 RAG 项目（不重复造 pgvector），Agent 只做上层编排；
- Day 1 的 `MemorySaver` 是进程内存储：多 worker/重启会丢会话，后续换持久化 checkpointer；
- 还没做写操作工具（`create_ticket`）和人工确认、Agent 评测集、SSE 流式；
- 模型/工具失败的处理：工具调用失败会返回“检索服务暂时不可用”文字给模型；模型调用失败由 `ChatOpenAI(max_retries=2, timeout=20)` 重试。
