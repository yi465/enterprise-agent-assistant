# 企业多轮 Agent 助手（LangGraph）

一个**个人项目**：在已有“企业文档 RAG 后端”之上，用 **LangGraph** 做上层多轮 Agent 编排——模型自己决定是否调用工具、支持多轮会话、写操作（创建工单）必须**人工确认**、会话与中断状态持久化到 SQLite，并配有 30 条 Agent 评测集。

> 当前进度：Day 2 完成。
> Day 1：状态图 + 多轮会话 + `search_docs` 工具 + 接口 + 7 tests。
> Day 2：`create_ticket` 写操作 + `interrupt` 人工确认 + `tool_calls` 日志 + `SqliteSaver` 持久化 + 30 条 Agent 评测（30/30）+ 16 tests。
> Day 3 计划：GitHub 开源仓库、README 完善、可选 SSE 流式/多 worker 验证；完成后再替换简历里的金融项目。

## 功能

1. **多轮 Agent（LangGraph StateGraph）**：`START → agent → (tools → agent) → END`；条件边按“模型是否返回 tool_calls + 步数上限（默认 4）”决定走向。
2. **工具调用**：
   - `search_docs(query, top_k=5)`：**只读**，调用现有企业文档 RAG 后端的 `POST /api/v1/retrieve`，把命中片段编号为 `[1][2]…` 回传给模型；
   - `create_ticket(title, description?, priority?)`：**写操作**，不会直接执行——先由 `interrupt()` 暂停等用户确认，同意后才写入 SQLite 工单表；拒绝则不写；
   - 工具层兜底：模型改写/补充检索的 query 若丢了“XX分公司/中心”，自动从对话历史继承最近的分公司名并拼成“在XX分公司，query”，避免引用混入别家制度。
3. **多轮会话（checkpointer + thread_id）**：`session_id` 作为 `thread_id`，对话历史与中断状态用 `SqliteSaver` 持久化；实测重启容器后同一 `session_id` 追问仍记得上一轮语境。
4. **人工确认（human-in-the-loop）**：`POST /api/v1/agent/chat` 遇到 `create_ticket` 会返回 `status="awaiting_approval"` + `pending`；调用 `POST /api/v1/agent/approve {session_id, approved}` 恢复图（`Command(resume=...)`），同意才落库。
5. **可观测字段**：响应带 `status`、`steps`、`tool_calls`（`step/name/args/status`）、`pending`、`citations`。
6. **评测**：`eval/agent_eval.jsonl` 30 条任务；`scripts/eval_agent.py` 自动跑并汇总工具调用/关键词/引用实体/拒答/审批流/步数指标。
7. **测试**：pytest 16 条（假模型/假检索/临时 SQLite，不调真实 API、不污染正式库）。

## 架构

```
POST /api/v1/agent/chat（message, session_id?）
        │
        ▼
LangGraph（thread_id = session_id，SqliteSaver 存历史/中断）
START → agent（DeepSeek + 工具清单：search_docs / create_ticket）
          │
          ├─ 模型返回 search_docs → tools：调 RAG 后端 /retrieve → ToolMessage → 回到 agent
          │
          ├─ 模型返回 create_ticket → tools：先 interrupt() 暂停
          │        │
          │       的 HTTP 返回 status=awaiting_approval + pending
          │        │
          │   POST /agent/approve {session_id, approved}
          │        → Command(resume={"approved": true/false})
          │        → 同意：tickets.create_ticket 写 SQLite → ToolMessage → 回到 agent
          │        → 拒绝：ToolMessage("用户拒绝，未创建") → 回到 agent
          │
          ├─ 模型给最终答案 → END
          └─ 达到 agent_max_steps(4) → END
```

**State**：`messages`（`add_messages` 追加历史）、`steps`（本轮调模型次数）、`citations`（引用片段）、`session_id`、`tool_calls`（工具调用日志）。

**关键设计**：`tools_node` 里先扫描 tool_calls，把所有合法的 `create_ticket` 收集起来→`interrupt()` 之前**不执行任何有副作用的操作**（因为 resume 时节点会从头重跑）→恢复后再一起执行。

## 目录

```
enterprise-agent-assistant/
├── app/
│   ├── main.py                 # FastAPI 入口、/healthz
│   ├── config.py               # .env 配置 + SQLite 路径
│   ├── api/agent.py            # /agent/chat、/agent/approve、/agent/tickets
│   └── services/
│       ├── llm.py              # ChatOpenAI（DeepSeek）
│       ├── tools.py            # search_rag、@tool search_docs / create_ticket
│       ├── graph.py            # LangGraph 状态图 + interrupt + run_turn/approve
│       ├── tickets.py          # SQLite 工单表（create_ticket/list_tickets）
│       └── entity.py           # 从对话历史抽取分公司/中心（检索兜底）
├── scripts/eval_agent.py       # 30 条 Agent 评测
├── eval/agent_eval.jsonl       # 30 条评测任务
├── eval/agent_eval_report.json # 评测报告（30/30）
├── docs/Day2-计划.md           # Day 2 设计/接口/测试清单（实现与它一致）
├── tests/                      # 16 条 pytest
├── docker-compose.yml          # 容器 8010→8000，RAG_BASE_URL 指向宿主机 8000
├── Dockerfile / requirements.txt / .env.example / pytest.ini
└── README.md
```

## 快速开始

前提：现有 RAG 后端已启动（`http://localhost:8000`，`/healthz` ok），`.env` 填好 `DEEPSEEK_API_KEY`（可从 RAG 项目复制，不要提交 git）。

```powershell
cd D:\AI后端\项目\企业多轮Agent助手\enterprise-agent-assistant
docker compose up -d --build
curl.exe http://localhost:8010/healthz
```

### 1）普通问答（会自动调 search_docs）

```powershell
curl.exe -X POST http://localhost:8010/api/v1/agent/chat `
  -H "Content-Type: application/json" `
  -d '{\"message\":\"在福州分公司，新员工试用期一般为几个月？\"}'
```

多轮把返回的 `session_id` 带上，例如追问 `\"那密码多久更换一次？\"`。

### 2）创建工单（需要人工确认）

```powershell
# 第一步：发消息 → 返回 status=awaiting_approval + pending，此时工单表还没有数据
curl.exe -X POST http://localhost:8010/api/v1/agent/chat `
  -H "Content-Type: application/json" `
  -d '{\"message\":\"帮我给行政提个工单：三楼会议室投影仪坏了，请安排人检查。\"}'

# 第二步：同意/拒绝（session_id 用上一步返回的；approved=true 才会写库）
curl.exe -X POST http://localhost:8010/api/v1/agent/approve `
  -H "Content-Type: application/json" `
  -d '{\"session_id\":\"上一步的id\",\"approved\":true}'

# 查看工单（可按 session_id 过滤）
curl.exe \"http://localhost:8010/api/v1/agent/tickets?session_id=上一步的id\"
```

响应字段（`/agent/chat`、`/agent/approve` 一致）：

```json
{
  "session_id": "...",
  "status": "completed | awaiting_approval",
  "answer": "...",
  "citations": [...],
  "steps": 2,
  "max_steps": 4,
  "tool_calls": [{"step": 1, "name": "create_ticket", "args": {...}, "status": "pending_approval"}],
  "pending": {"type": "approval", "tool": "create_ticket", "pending": [...]}
}
```

没有待确认动作却调 `/approve` → **409**。

## 评测

**数据**：`eval/agent_eval.jsonl`（30 条，自建合成 + 来自 RAG 中规模评测集）：

| 类型 | 数量 | 说明 |
|---|---|---|
| search | 14 | simple 8 / complex 2 / multihop 2 / long_context 2；期望调 `search_docs`、答案含关键词、引用全为期望分公司后缀 |
| followup | 6 | 同一分公司的两轮对话，第二问省略“在XX分公司”，测多轮记忆 |
| no_answer | 4 | 必须回答“无法回答” |
| ticket | 6 | 3 同意 / 3 拒绝；验证审批流、工单数量与关键词 |

**指标**：`success_rate`（每条任务是否全过）、按类型通过率、`avg_steps`、bad cases；search/followup 校验 tool_ok / keyword_ok / citation_entity_ok；ticket 校验 tool_ok / approval_seen / 工单数量与关键词。

**运行**：

```powershell
docker compose exec -T agent python scripts/eval_agent.py
docker compose exec -T agent python scripts/eval_agent.py --limit 5 --out eval/report_agent_smoke.json
```

**结果（2026-12-29 实测，`eval/agent_eval_report.json`）**：

| 类型 | 通过 | 说明 |
|---|---|---|
| search | **14 / 14** | 首轮 28/30 时两条 multihop/long_context 因“补充检索 query 丢分公司名”被引用校验判失败；加工具层实体继承后通过 |
| followup | **6 / 6** | 第二问不带分公司仍能把引用限定在该分公司 |
| no_answer | **4 / 4** | 全部拒答 |
| ticket | **6 / 6** | 同意 3 条各创建 1 张工单、拒绝 3 条 0 张；无确认前不落库 |
| 合计 | **30 / 30**（100%），平均 2.5 步 | 自建 30 条小样本评测，**不代表线上真实效果**；真实场景需要更多样/更难的任务与人工抽检 |
| tests | **16 passed** | 7（Day1）+ 8（审批/持久化/接口）+ 1（历史实体继承） |

## 设计说明 / 已知局限

- 检索能力复用现有 RAG 项目（不重复造 pgvector），Agent 只做上层编排；RAG 不可用时 `search_docs` 返回“检索服务暂时不可用”文字给模型，不崩接口；
- 写操作默认不执行：即使模型传了参数，也要先过 `interrupt` + `/approve`；`create_ticket` 的工具 schema 函数本身直接抛错，真正写库只在 `tools_node` 确认后调用；
- 同一轮里如果有多个合法 `create_ticket` 会合并成一次确认（一批）；参数不合法（空标题/非法优先级）不进确认、直接回错误给模型；
- 持久化用 SQLite（单机/单 worker 够用；多 worker 并发的正式方案可换 Postgres checkpointer）；`data/` 不进 git；重建镜像会清空容器内 `data/`（正式部署可挂 volume）；
- 评测数据是自建小样本；RAG 合成数据里“员工手册试用期 1 个月 vs 入职指南固定 3 个月”的冲突仍存在，Agent 会如实提示“两处不一致”，RAG 的 keyword 指标测不出冲突；
- 还缺：GitHub 远程仓库（当前本地 git 提交）、SSE 流式、多 worker 压测、用户鉴权/角色、工单查询鉴权；
- 下一阶段：推 GitHub / 完善 README；之后把简历里的金融项目替换为这个 Agent 项目（按约定，简历要等用户说改时再改）。
