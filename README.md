# 企业多轮 Agent 助手（LangGraph）

一个**个人项目**：在已有“企业文档 RAG 后端”之上，用 **LangGraph** 做上层多轮 Agent 编排——模型自己决定是否调用工具、支持多轮会话、写操作（创建工单）必须**人工确认**、会话与中断状态持久化到 SQLite，并配有 **500 条 Agent 评测集**。

> 进度：Day 3 完成，已开源：https://github.com/yi465/enterprise-agent-assistant 。
> Day 1：状态图 + 多轮会话 + `search_docs` 工具 + 接口 + 7 tests。
> Day 2：`create_ticket` 写操作 + `interrupt` 人工确认 + `tool_calls` 日志 + `SqliteSaver` 持久化 + 30 条 Agent 评测 + 16 tests。
> Day 3：500 条 Agent 评测集（旧 300 + 新 200）生成与校验 + 5 worker 并发评测 **500/500** + 开发/学习文档双版本 + 简历同步（Agent 项目替换原金融项目）。

## 功能

1. **多轮 Agent（LangGraph StateGraph）**：`START → agent → (tools → agent) → END`；条件边按“模型是否返回 tool_calls + 步数上限（默认 4）”决定走向。
2. **工具调用**：
   - `search_docs(query, top_k=5)`：**只读**，调用现有企业文档 RAG 后端的 `POST /api/v1/retrieve`，把命中片段编号为 `[1][2]…` 回传给模型；
   - `create_ticket(title, description?, priority?)`：**写操作**，不会直接执行——先由 `interrupt()` 暂停等用户确认，同意后才写入 SQLite 工单表；拒绝则不写；
   - 工具层兜底：模型改写/补充检索的 query 若丢了“XX分公司/中心”，自动从对话历史继承最近的分公司名并拼成“在XX分公司，query”，避免引用混入别家制度；`search_docs` 的 `top_k` 做 try/except 与 1~5 夹取，非法值回错误 ToolMessage 不抛 500。
3. **多轮会话（checkpointer + thread_id）**：`session_id` 作为 `thread_id`，对话历史与中断状态用 `SqliteSaver` 持久化；实测重启容器后同一 `session_id` 追问仍记得上一轮语境。
4. **人工确认（human-in-the-loop）**：`POST /api/v1/agent/chat` 遇到 `create_ticket` 会返回 `status="awaiting_approval"` + `pending`；调用 `POST /api/v1/agent/approve {session_id, approved}` 恢复图（`Command(resume=...)`），同意才落库。
5. **可观测字段**：响应带 `status`、`steps`、`tool_calls`（`step/name/args/status`）、`pending`、`citations`。
6. **评测**：`eval/agent_eval_500.jsonl` 500 条；`scripts/gen_agent_eval_500.py` 生成+校验；`scripts/eval_agent.py` 支持 `--workers` 并发跑并汇总工具调用/关键词/引用实体/拒答/审批流/边界/步数指标。
7. **测试**：pytest 18 条（假模型/假检索/临时 SQLite，不调真实 API、不污染正式库；含 `search_docs` 的 `top_k` 非法值/夹取 1~5 校验）。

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
├── scripts/
│   ├── eval_agent.py           # 评测脚本（支持 --workers 并发）
│   └── gen_agent_eval_500.py   # 500 条评测集生成 + 校验器
├── eval/
│   ├── agent_eval.jsonl        # 30 条 smoke（快速冒烟）
│   ├── agent_eval_500.jsonl    # 500 条正式评测集
│   ├── agent_eval_500_validation.json  # 生成校验报告（0 错误）
│   ├── agent_eval_report.json          # 30 条 smoke 报告
│   ├── agent_eval_500_report.json      # 500 条报告（500/500）
│   └── source/                 # 评测集来源：RAG 中规模 300 题 + 1200 条事实元数据
├── docs/Day2-计划.md           # Day 2 设计/接口/测试清单
├── tests/                      # 18 条 pytest
├── docker-compose.yml          # 容器 8010→8000，RAG_BASE_URL 指向宿主机 8000
├── Dockerfile / requirements.txt / .env.example / pytest.ini
└── README.md
```

## 快速开始

前提：现有 RAG 后端已启动（`http://localhost:8000`，`/healthz` ok），`.env` 填好 `DEEPSEEK_API_KEY`（可从 RAG 项目复制，不要提交 git）。

```powershell
cd D:\AI后端\项目\企业多轮Agent助手\enterprise-agent-assistant
docker compose up -d --build
docker compose exec -T agent pytest -q          # 18 passed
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

### 数据集构成（`eval/agent_eval_500.jsonl`，共 500 条）

| 类型 | 数量 | 说明 |
|---|---|---|
| search（旧对比集） | 260 | RAG 中规模 300 题里的可答题（simple 150 / complex 60 / multihop 30 / long_context 20），原样纳入、可与 RAG 评测对齐 |
| no_answer（旧对比集） | 40 | 旧题中的无答案题（要求“无法回答”） |
| search（新题） | 80 | 从 1200 条事实里挑旧题没问过的：40 单跳 `new_simple` + 20 同文档双条件 `new_complex` + 20 跨文档双跳 `new_multihop`（同一批 300 份制度，新问法/新组合） |
| followup（多轮追问） | 60 | 同分公司两轮；第一问带“在XX分公司”，第二问省略实体（“那…”），测上下文记忆 |
| ticket（工单审批） | 40 | 20 同意 + 20 拒绝；验证调 `create_ticket`、先暂停再确认、只建 1 张/0 张、关键词 |
| boundary（边界） | 20 | 只问工单流程 8 + 闲聊 6 + 制度问题但不该开单 6；验证不误调写工具、不产生工单 |
| **合计** | **500** | 其中旧对比 300 + 新题 80 + 多轮 60 + 工单 40 + 边界 20 |

**保留 30 条** `eval/agent_eval.jsonl` 作 smoke 冒烟集。

**生成与校验**：`scripts/gen_agent_eval_500.py` 会自动校验——总数 500、类型数量、旧 300 题全部原样纳入、id/单轮题/多轮 pair 不重复、关键词确实在对应实体文档里、`cited_suffix` 与实体一致、多轮第二问已省略实体、工单同意/拒绝 20/20、边界都禁止 `create_ticket`。
> 生成时校验器实际拦下 3 个疏漏并修复：新跨文档双跳题因 base 映射写错漏生成 20 条；2 条工单关键词“电梯”在 prompt 里写成“货梯”；1 条边界题与旧题重复。最终校验 **0 错误**（`eval/agent_eval_500_validation.json`）。

### 指标

- **search / followup**：`tool_ok`（调了 `search_docs`）+ `kw_ok`（最终答案包含全部 required_keywords）+ `citation_entity_ok`（引用非空且全部是期望分公司后缀）
- **no_answer**：回答含“无法回答”
- **ticket**：调了 `create_ticket`；`approval_seen`（先暂停）；同意→恰好 1 张且含关键词；拒绝→ 0 张
- **boundary**：没有调用 `create_ticket`、没有工单（允许调 `search_docs`）
- 汇总：`success_rate`、按 type/sub_type 通过数、`avg_steps`（多轮按各轮步数累计）、bad cases

### 运行

```powershell
# 30 条冒烟
docker compose exec -T agent python scripts/eval_agent.py
# 500 条（5 worker 并发）
docker compose exec -T agent python scripts/eval_agent.py --dataset eval/agent_eval_500.jsonl --workers 5 --out eval/report_agent_500.json
```

### 结果（2026-12-29 实测）

**500 条：500 / 500 通过（100%），平均 2.32 步，5 worker 并行**（`eval/agent_eval_500_report.json`）

| 类型 | 通过 | 细项 |
|---|---|---|
| search | **340 / 340** | 旧 260（simple 150 / complex 60 / multihop 30 / long_context 20）+ 新 80（单跳 40 / 同文档双条件 20 / 跨文档双跳 20）全部通过，平均 2.0~2.07 步 |
| no_answer | **40 / 40** | 全部拒答，平均 2.88 步 |
| followup | **60 / 60** | 两轮共平均 4.00 步；第二问省略实体后仍引用同一分公司 |
| ticket | **40 / 40** | 同意 20 条各恰好 1 张（20/20）；拒绝 20 条各 0 张（20/20）；全部先 `awaiting_approval` |
| boundary | **20 / 20** | 14 条调了 `search_docs`、6 条没调工具；都没有调 `create_ticket`、没有工单 |
| 合计 | **500 / 500** | 平均 2.32 步；bad cases 0 |

**30 条 smoke**：30/30（100%），平均 2.5 步（`eval/agent_eval_report.json`）。

**重要说明**：这是**自建合成数据上的评测**（50 个分公司 × 6 种制度模板生成；旧题来自 RAG 中规模评测集，新题来自事实元数据组合），**100% 不代表线上真实效果**；它证明的是“在当前 500 条任务上工具选择、审批流、多轮、拒答、边界行为都符合预期”，真实场景仍需更多样问法、真实文档和人工抽检。另：500 条里 300 条与 RAG 旧题一致，可与 RAG 的 hit/keyword/refusal 指标做口径对照。

## 设计说明 / 已知局限

- 检索能力复用现有 RAG 项目（不重复造 pgvector），Agent 只做上层编排；RAG 不可用时 `search_docs` 返回“检索服务暂时不可用”文字给模型，不崩接口；
- 写操作默认不执行：即使模型传了参数，也要先过 `interrupt` + `/approve`；`create_ticket` 的工具 schema 函数本身直接抛错，真正写库只在 `tools_node` 确认后调用；
- 同一轮里如果有多个合法 `create_ticket` 会合并成一次确认（一批）；参数不合法（空标题/非法优先级）不进确认、直接回错误给模型；
- 持久化用 SQLite（单机/单 worker 够用；多 worker 并发的正式方案可换 Postgres checkpointer）；`data/` 不进 git；重建镜像会清空容器内 `data/`（正式部署可挂 volume）；
- 评测脚本 `--workers` 并发依赖 `SqliteSaver` 内部锁 + 工单连接 `timeout=15`；500 条实测并发 5 通过；正式高并发评测/线上多 worker 应换 Postgres/独立评测库；
- 知识边界：Agent **没有自己的知识库、也不上网**；`search_docs` 调的是旧 RAG 项目的 `/retrieve`（本地 pgvector 300 文档/900 chunks）；模型（DeepSeek）只负责生成与选择工具，不负责记忆/查库/开单，这些由 LangGraph + 工具 + SQLite 提供；
- 还缺：SSE 流式、多 worker 压测、用户鉴权/角色、工单查询鉴权；
- RAG 合成数据里“员工手册试用期 1 个月 vs 入职指南固定 3 个月”的冲突仍存在，Agent 会如实提示“两处不一致”，RAG 的 keyword 指标测不出冲突。
