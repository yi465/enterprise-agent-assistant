"""Agent 评测脚本：跑评测数据集（默认 30 条 smoke；500 条用 --dataset）并汇总指标。

指标：
- search / followup：调对工具（search_docs）、答案包含关键词、引用全为期望分公司后缀
- no_answer：回答包含“无法回答”
- ticket：调了 create_ticket、审批流正确（先暂停再按 expect 同意/拒绝）、工单数量/关键词符合预期
- boundary：不该开单的请求没有调用 create_ticket、没有产生工单（允许调 search_docs）
用法：
    docker compose exec -T agent python scripts/eval_agent.py
    docker compose exec -T agent python scripts/eval_agent.py --dataset eval/agent_eval_500.jsonl --workers 5 --out eval/report_agent_500.json
    docker compose exec -T agent python scripts/eval_agent.py --limit 5 --out eval/report_agent_smoke.json
"""
import argparse
import json
import os
import uuid
from collections import Counter, defaultdict
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="eval/agent_eval.jsonl")
    ap.add_argument("--out", default="eval/report_agent.json")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--workers", type=int, default=1, help="并行任务数（任务互不共享 session）")
    args = ap.parse_args()

    # 评测用独立数据库，避免污染正式会话/工单（必须在 import app 之前设好环境变量）
    os.environ.setdefault("CHECKPOINT_DB_PATH", "eval/data/eval_checkpoints.sqlite")
    os.environ.setdefault("TICKETS_DB_PATH", "eval/data/eval_tickets.sqlite")

    from app.config import settings
    from app.services import tickets
    from app.services.graph import approve, run_turn

    # 每次评测从干净状态开始
    for p in (settings.checkpoint_db_path, settings.tickets_db_path):
        Path(p).parent.mkdir(parents=True, exist_ok=True)
        Path(p).unlink(missing_ok=True)

    rows = [
        json.loads(line)
        for line in Path(args.dataset).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if args.limit:
        rows = rows[: args.limit]

    def run_task(task: dict) -> dict:
        sid = f"eval-{task['id']}-{uuid.uuid4().hex[:6]}"
        expect = task["expect"]
        transcript, tool_calls = [], []
        last = None
        steps_sum = 0
        approval_seen = False

        for turn in task["turns"]:
            r = run_turn(sid, turn)
            if r.get("status") == "awaiting_approval":
                approval_seen = True
            # 暂停等确认：按任务期望自动同意或拒绝（最多循环 3 次防呆）
            for _ in range(3):
                if r.get("status") != "awaiting_approval":
                    break
                r = approve(sid, bool(expect.get("approval", False)))
            last = r
            tool_calls.extend(r.get("tool_calls", []))
            steps_sum += r.get("steps", 0)
            transcript.append({"user": turn, "status": r.get("status"), "answer": r.get("answer")})

        answer = (last or {}).get("answer", "")
        citations = (last or {}).get("citations", [])
        names = [tc.get("name") for tc in tool_calls]
        t = task["type"]

        if t in ("search", "followup"):
            tool_ok = expect.get("tool") in names
            kw_ok = all(k in answer for k in expect.get("keywords", []))
            suffix = expect.get("cited_suffix") or ""
            cit_ok = bool(citations) and bool(suffix) and all(
                c.get("filename", "").endswith(suffix) for c in citations
            )
            ok = tool_ok and kw_ok and cit_ok
            detail = {"tool_ok": tool_ok, "kw_ok": kw_ok, "citation_entity_ok": cit_ok}
        elif t == "no_answer":
            refusal_ok = "无法回答" in answer
            tool_ok = expect.get("tool") in names
            ok = refusal_ok
            detail = {"refusal_ok": refusal_ok, "tool_ok": tool_ok}
        elif t == "ticket":
            tool_ok = "create_ticket" in names
            rows_sid = tickets.list_tickets(session_id=sid)
            keyword = expect.get("ticket_keyword", "")
            if expect.get("approval"):
                created_ok = len(rows_sid) == 1
                kw_ok = created_ok and (
                    keyword in rows_sid[0]["title"]
                    or keyword in rows_sid[0]["description"]
                    or keyword in answer
                )
                flow_ok = approval_seen and created_ok and kw_ok
                detail = {"tool_ok": tool_ok, "approval_seen": approval_seen,
                          "ticket_count": len(rows_sid), "ticket_kw_ok": kw_ok}
            else:
                flow_ok = approval_seen and len(rows_sid) == 0
                detail = {"tool_ok": tool_ok, "approval_seen": approval_seen, "ticket_count": len(rows_sid)}
            ok = tool_ok and flow_ok
        elif t == "boundary":
            forbidden = expect.get("forbidden_tool", ["create_ticket"])
            count = len(tickets.list_tickets(session_id=sid))
            no_forbidden = not any(name in forbidden for name in names)
            ok = no_forbidden and count == 0
            detail = {"no_forbidden_tool": no_forbidden, "ticket_count": count, "tools": names}
        else:
            ok, detail = False, {}

        return {
            "id": task["id"],
            "type": t,
            "sub_type": task.get("sub_type"),
            "source": task.get("source"),
            "ok": ok,
            "detail": detail,
            "steps": steps_sum,
            "tool_calls": names,
            "answer": answer[:400],
            "citations": [c.get("filename") for c in citations],
            "turns": transcript,
        }

    workers = max(1, min(args.workers, 10))
    if workers == 1:
        results = [run_task(t) for t in rows]
    else:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            results = list(pool.map(run_task, rows))

    by_type = defaultdict(lambda: {"n": 0, "ok": 0})
    for r in results:
        by_type[r["type"]]["n"] += 1
        by_type[r["type"]]["ok"] += 1 if r["ok"] else 0

    total = len(results)
    success = sum(1 for r in results if r["ok"])
    summary = {
        "total": total,
        "success": success,
        "success_rate": round(success / total, 3) if total else 0,
        "avg_steps": round(sum(r["steps"] for r in results) / total, 2) if total else 0,
        "workers": workers,
        "by_type": {k: {"n": v["n"], "ok": v["ok"]} for k, v in by_type.items()},
        "bad_cases": [
            {"id": r["id"], "type": r["type"], "sub_type": r["sub_type"],
             "detail": r["detail"], "tool_calls": r["tool_calls"],
             "citations": r["citations"], "answer": r["answer"][:200]}
            for r in results if not r["ok"]
        ],
    }
    Path(args.out).write_text(
        json.dumps({**summary, "results": results}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
