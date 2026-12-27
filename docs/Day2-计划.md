# Day 2 准备：写操作 + 人工确认 + Agent 评测 + 持久化

> 日期：2026-12-28 · 项目：企业多轮 Agent 助手（Day 1 已完成：状态图 + 多轮 + search_docs + 7 tests）
> 目标：把“模型能不能自己乱写数据”这个问题用 **人类确认（human-in-the-loop）** 解掉，并让 Agent 可评测、会话可持久化。

---

## 0. 今天已经准备好的东西（不需要重新弄）

| 东西 | 状态 |
|---|---|
| `langgraph-checkpoint-sqlite` 依赖 | 已加到 `requirements.txt` 并重建镜像，`SqliteSaver` import OK |
| `interrupt` / `Command` | 已验证可用：`MemorySaver` 和 `SqliteSaver` 都能“中断 → `Command(resume=...)` 恢复” |
| Agent 评测集 `eval/agent_eval.jsonl` | **30 条**：search 14（simple 8 / complex 2 / multihop 2 / long_context 2）+ no_answer 4 + followup 6 + ticket 6（3 同意 / 3 拒绝） |
| RAG 后端 + Agent 服务 | 都已启动：RAG `:8000` / Agent `:8010`，`/healthz` ok |
| Day 1 代码 | `graph.py`、`tools.py`、`llm.py`、`api/agent.py`、7 tests；本地提交 `1f1632f` |

> Day 1 联调遗留（不阻塞 Day 2 主线，记入后续）：
> - RAG 合成数据里“员工手册试用期 1 个月 vs 入职指南固定 3 个月”冲突 → Agent 会如实提示“两处不一致”；RAG keyword 指标测不出。
> - 已在 RAG 项目修复实体抽取兼容“不带在的实体名”（提交 `75ae82d`，39 tests 通过）。

---

## 1. 功能设计

### 1.1 新增工具 `create_ticket`（写操作，需人工确认）

```python
@tool
def create_ticket(title: str, description: str = "", priority: str = "normal") -> str:
    """创建一个行政/IT 工单。仅在用户明确要求创建工单时使用；
    标题要简短概括问题，priority 只能是 low / normal / high。"""
```

- `search_docs`：只读，直接执行；
- `create_ticket`：写操作，**模型请求后不能直接执行**，必须先让用户确认（approve / reject）；
- 工单存储：SQLite `data/tickets.sqlite`，字段：`id / session_id / title / description / priority / created_at`；
- 工具失败/参数错：返回文字给模型，不抛 500；`title` 为空或 `priority` 非法 → 返回“工具参数错误” ToolMessage。

### 1.2 人工确认流程（LangGraph `interrupt` + `Command`）

```
model 返回 tool_calls=[create_ticket(...)]
        │
        ▼
tools_node 先不执行 → interrupt({"type":"approval", "tool":"create_ticket", "pending":[...]})
        │
        ├─ 图暂停，HTTP 返回 status="awaiting_approval" + pending（待确认动作）
        │
用户调用 POST /api/v1/agent/approve {session_id, approved: true/false}
        │
        ▼
graph.invoke(Command(resume={"approved": true/false}), config)
        │
        ├─ approved=true  → 校验参数 → 写 tickets 表 → ToolMessage("工单已创建…") → 回到 agent 生成最终回答
        └─ approved=false → ToolMessage("用户拒绝，未创建") → 回到 agent 回复“已取消，未创建工单”
```

**关键点**：
- `tools_node` 里**先扫描所有 tool_calls 判断有没有写操作**；只要有待确认的，就先 `interrupt()`，**在 interrupt 之前不执行任何有副作用的操作**（因为 resume 时节点会从头重新执行，副作用要幂等/后置）；
- 一次请求最多确认一批写工具；Day 2 的 30 条评测里每条最多一个 `create_ticket`；
- `interrupt` 依赖 checkpointer（有状态才能暂停/恢复）；
- 只有 pending 状态才能 approve；没有待确认动作 → 返回 **409**；
- 不确认 = 永远不写库（测试要断言 approve 前 tickets 表为空）。

### 1.3 API 约定（Day 2 新增/修改）

**`POST /api/v1/agent/chat`** — 请求 `{message, session_id?}`

响应增加字段（旧字段保留）：

```json
{
  "session_id": "...",
  "status": "completed | awaiting_approval",
  "answer": "...",
  "citations": [...],
  "steps": 2,
  "max_steps": 4,
  "tool_calls": [{"step": 1, "name": "search_docs", "args": {"query": "..."}, "status": "ok"}],
  "pending": null
}
```

- `awaiting_approval` 时：`answer` 可为一句提示（如“创建工单需要你确认”），`pending` = `{"type":"approval","tool":"create_ticket","pending":[{"id":"call_x","args":{...}}]}`；
- `completed` 时：`pending=null`；`answer` 来自最后一条 AI 消息（若空给兜底文案）。

**`POST /api/v1/agent/approve`** — 请求 `{session_id, approved: bool}`

- 通过 `Graph(Command(resume={"approved": ...}))` 恢复被中断的图；
- 返回结构与 `/agent/chat` 一致（`status=completed`）；
- 没有 pending 的 session → 409 `{"detail": "没有待确认的操作"}`。

**`GET /api/v1/tickets?session_id=`**（可选但方便验证）

- 返回工单列表（可用于评测/演示确认“真的只创建了一次”）。

### 1.4 State & graph 改动

- `AgentState` 增加字段：
  - `session_id: str`（给 `create_ticket` 记录归属会话，也方便过滤）
  - `tool_calls: list`（本轮所有工具调用日志：`step/name/args/status`）
- `agent_node`：模型返回带 tool_calls 时也记录（或由 tools_node 汇总）；`steps+1` 逻辑不变。
- `tools_node`：
  1. 遍历 `last.tool_calls`，若 name == `create_ticket` 且参数合法 → 收集到 `pending`（先不执行）；若参数不合法 → 记一条错误 ToolMessage（不进入确认）；
  2. 有合法 pending → `decision = interrupt({"type": "approval", "tool": "create_ticket", "pending": pending})`；
  3. 恢复后（或没有 pending 时）：循环执行所有 tool_calls：
     - `search_docs` → `search_rag()` → citations + ToolMessage；
     - `create_ticket` → 已批准则 `tickets.create_ticket(...)` → ToolMessage(“工单已创建：ID…”)；否则 ToolMessage("用户拒绝了该操作，工单未创建。")；
     - `tool_calls` 日志记录 status：`ok / rejected / error / pending_approval`；
  4. 返回 `{"messages": out, "citations": citations, "tool_calls": logs}`。
- `should_continue`：逻辑不变（模型无 tool_calls → end；steps >= max → end；否则 tools）。
- `run_turn`：
  - 输入带 `session_id`、`steps=0`、`citations=[]`、`tool_calls=[]`；
  - `graph.invoke(input, config)`；
  - 若结果里有 `__interrupt__`（或检测到暂停）→ 返回 `status="awaiting_approval"`、`pending`、从最后一条 AIMessage 的 tool_calls 生成 `tool_calls` 列表；
  - 否则返回 `status="completed"`、answer、citations（去重）、tool_calls（state 里的日志）、steps。
- `approve(session_id, approved)`：
  - 先 `graph.get_state(config)` 检查有没有 pending（`state.interrupts` 或等效 API，实现时打印确认一次）；没有 → 抛 ValueError/自定义异常给 API 转 409；
  - `graph.invoke(Command(resume={"approved": approved}), config)` → 格式化返回。
- `tools.py`：新增 `@tool create_ticket` schema；`TOOLS = [search_docs, create_ticket]`；`tickets.py`：SQLite 建表/创建/列表；`graph.py` 里用 `tickets.create_ticket`，**不要在 tool schema 函数里直接写库**（执行都在 tools_node 里做，便于 interrupt/测试 mock）。

### 1.5 持久化 checkpointer

- 改用 `SqliteSaver`（`data/checkpoints.sqlite`）；`settings` 增加：
  - `checkpoint_db_path: str = "data/checkpoints.sqlite"`
  - `tickets_db_path: str = "data/tickets.sqlite"`
- `get_graph()` 用全局 `SqliteSaver`；`tests` 继续用 `MemorySaver`（build_graph 可注入）；
- 注意：`sqlite3.connect(..., check_same_thread=False)` 且保留连接；确认 `SqliteSaver` 自身线程安全/必要时加锁（多线程 sync 路由/2 worker → 正式可换 Postgres saver，Day 2 先用 SQLite + 单 worker 验证；多 worker 时同库文件 SQLite 并发写会锁，文档里写清楚）。
- `.gitignore` 加 `data/`（数据库文件不进 git）。

---

## 2. Agent 评测

### 2.1 数据集 `eval/agent_eval.jsonl`（30 条）

字段：

```json
{
  "id": "si106",
  "type": "search | followup | no_answer | ticket",
  "sub_type": "simple / complex / multihop / long_context / multi_turn / ticket_approve / ticket_reject / no_answer",
  "turns": ["第一轮用户消息", "第二轮用户消息（多轮才有）"],
  "expect": {
    "tool": "search_docs | create_ticket",
    "answerable": true,
    "keywords": ["1"],            // 最终回答里必须出现的关键词
    "cited_suffix": "_23.md",     // 引用文件名应以该后缀结尾（同分公司）
    "expected_doc": "employee_handbook_23.md",
    "approval": true,
    "ticket_created": true,
    "ticket_keyword": "会议室"
  }
}
```

数量：search 14（simple 8 / complex 2 / multihop 2 / long_context 2）、followup 6（同一分公司，第二问省略“在XX分公司”测试记忆）、no_answer 4、ticket 6（3 同意 / 3 拒绝）。

### 2.2 脚本 `scripts/eval_agent.py`（Day 2 写）

- 逐条跑：新 `session_id`；按 `turns` 调 `run_turn`；
- 若返回 `awaiting_approval`：按 `expect.approval` 调 `approve(sid, approved)`（同意/拒绝都自动走一遍）；
- 记录每条结果（answer、citations、steps、tool_calls、status）；
- 指标：
  - `tool_call_ok`：期望工具在 tool_calls 里出现；
  - `keyword_ok`：最终 answer 包含全部 `keywords`（ticket 用 `ticket_keyword` 检查工单内容/回答，视实现）；
  - `citation_entity_ok`：有 cited_suffix 时，citations 全部以该后缀结尾（且非空）；
  - `refusal_ok`：no_answer 类，answer 含“无法回答”；
  - `approval_flow_ok`：ticket 类：同意时先 `awaiting_approval` 再成功创建 1 张工单；拒绝时没有创建工单；
  - `steps` 平均、总数/成功率、按 type 分组汇总、bad_cases；
- 输出 `eval/report_agent.json` + 控制台打印汇总；测试用临时 tickets/checkpoint 文件（环境变量或脚本参数）避免污染正式库。

### 2.3 需要新增的测试（Day 2）

- `tests/test_approval.py`（假 LLM/假检索/临时 tickets db）：
  1. 模型请求 `create_ticket` → 图暂停：返回 pending、**工单表为空**；
  2. approve(true) → 工单创建 1 张、最终回答包含创建结果、状态 completed；
  3. approve(false) → 工单 0 张、回答“已取消/未创建”；
  4. 无 pending 的 approve → 抛错/API 409；
  5. SQLite checkpointer：用同一 db 文件重建 graph 后同 thread_id 历史还在（多轮/中断恢复）。
- `tests/test_api.py`：approve 路由（成功/无 pending 409）；响应新增字段。
- 现有 7 条测试保持通过（build_graph 接口兼容、run_turn 返回结构扩展）。

---

## 3. Day 2 执行顺序（约 2~2.5 小时）

1. `tickets.py` + 配置/`.gitignore`（15 分钟）
2. `tools.py` 加 `create_ticket` + `graph.py` 加 interrupt/approval/tool_calls + `run_turn/approve`（45 分钟）
3. `api/agent.py` 加 approve、tickets 接口 + 响应字段（20 分钟）
4. 单元测试（approval/checkpointer/API）+ 跑通（30 分钟）
5. `scripts/eval_agent.py` + 跑 30 条评测（约 20~40 分钟；记录数字、bad cases）（30 分钟）
6. 更新 README / 速记 / 项目记录（10 分钟）→（可选）GitHub 新仓库、开源 README/Docker
7. 若时间够：SSE 流式 / 或修 RAG 合成数据试用期冲突（另议）

---

## 4. 明天开场要讲的新知识（已写进前面 LangGraph 速记）

- `interrupt()` / `Command(resume=...)`：人类确认（human-in-the-loop）怎么让图“暂停—恢复”；
- `SqliteSaver`：持久化 checkpointer，为什么需要 `thread_id`；
- 评测指标：工具选对率、参数正确、步数、审批流成功率；
- 写操作安全：默认不执行、先确认、幂等、参数校验、日志可追溯。
