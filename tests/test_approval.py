"""Day 2 单测：工单人工确认（interrupt/Command）、拒绝/参数错误、SqliteSaver 持久化。"""
import sqlite3

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.checkpoint.memory import MemorySaver
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.types import Command

from app.config import settings
from app.services import graph as graph_mod
from app.services import tickets


class FakeLLM:
    def __init__(self, replies):
        self.replies = list(replies)
        self.seen = []

    def bind_tools(self, tools):
        return self

    def invoke(self, messages):
        self.seen.append(list(messages))
        return self.replies.pop(0)


def _ticket_call(args, call_id="call_1"):
    return AIMessage(
        content="",
        tool_calls=[
            {"name": "create_ticket", "args": args, "id": call_id, "type": "tool_call"}
        ],
    )


def _state(sid, message):
    return {
        "messages": [HumanMessage(content=message)],
        "steps": 0,
        "citations": [],
        "session_id": sid,
        "tool_calls": [],
    }


@pytest.fixture(autouse=True)
def temp_tickets_db(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "tickets_db_path", str(tmp_path / "tickets.sqlite"))
    yield


def test_ticket_pauses_then_approved_creates_once():
    fake = FakeLLM(
        [
            _ticket_call({"title": "会议室投影仪坏了", "description": "投影仪无法开机", "priority": "high"}),
            AIMessage(content="已为你创建工单，行政会跟进。"),
        ]
    )
    graph = graph_mod.build_graph(llm=fake, checkpointer=MemorySaver())
    cfg = {"configurable": {"thread_id": "s-approve"}}

    paused = graph.invoke(_state("s-approve", "帮我给行政提个工单：三楼会议室投影仪坏了"), cfg)
    assert "__interrupt__" in paused            # 图停在 interrupt 等确认
    assert tickets.list_tickets() == []         # 确认前绝对不能写库
    payload = paused["__interrupt__"][0].value
    assert payload["tool"] == "create_ticket"

    done = graph.invoke(Command(resume={"approved": True}), cfg)
    rows = tickets.list_tickets()
    assert len(rows) == 1                       # 只创建一次
    assert rows[0]["title"] == "会议室投影仪坏了"
    assert rows[0]["priority"] == "high"
    assert rows[0]["session_id"] == "s-approve"
    assert done["steps"] == 2
    assert done["tool_calls"][0]["status"] == "ok"
    assert any(isinstance(m, ToolMessage) for m in fake.seen[1])


def test_ticket_rejected_does_not_write():
    fake = FakeLLM(
        [
            _ticket_call({"title": "申请更换显示器"}),
            AIMessage(content="好的，已取消，未创建工单。"),
        ]
    )
    graph = graph_mod.build_graph(llm=fake, checkpointer=MemorySaver())
    cfg = {"configurable": {"thread_id": "s-reject"}}
    graph.invoke(_state("s-reject", "帮我提一个工单：申请更换显示器"), cfg)
    done = graph.invoke(Command(resume={"approved": False}), cfg)
    assert tickets.list_tickets() == []         # 拒绝 → 不写库
    assert done["tool_calls"][0]["status"] == "rejected"
    assert "取消" in done["messages"][-1].content


def test_bad_ticket_args_no_approval_needed():
    fake = FakeLLM(
        [
            _ticket_call({"title": "", "priority": "urgent"}),
            AIMessage(content="参数不对，请补充工单标题。"),
        ]
    )
    graph = graph_mod.build_graph(llm=fake, checkpointer=MemorySaver())
    result = graph.invoke(_state("s-bad", "帮我提工单"), {"configurable": {"thread_id": "s-bad"}})
    assert "__interrupt__" not in result        # 参数不合法，不进入人工确认
    assert tickets.list_tickets() == []
    assert result["tool_calls"][0]["status"] == "error"
    assert result["steps"] == 2


def test_approve_without_pending_raises(monkeypatch):
    fake = FakeLLM([AIMessage(content="你好")])
    graph = graph_mod.build_graph(llm=fake, checkpointer=MemorySaver())
    monkeypatch.setattr(graph_mod, "get_graph", lambda: graph)
    with pytest.raises(graph_mod.NoPendingApproval):
        graph_mod.approve("no-such-session", True)


def test_sqlite_checkpointer_persists_history(tmp_path):
    db = str(tmp_path / "cp.sqlite")
    saver1 = SqliteSaver(sqlite3.connect(db, check_same_thread=False))
    g1 = graph_mod.build_graph(llm=FakeLLM([AIMessage(content="第一轮回答")]), checkpointer=saver1)
    cfg = {"configurable": {"thread_id": "persist-1"}}
    g1.invoke(_state("persist-1", "第一轮问题"), cfg)

    # 模拟进程重启：换新连接、新 saver、新编译的图，同一 thread_id 历史还在
    saver2 = SqliteSaver(sqlite3.connect(db, check_same_thread=False))
    fake2 = FakeLLM([AIMessage(content="第二轮回答")])
    g2 = graph_mod.build_graph(llm=fake2, checkpointer=saver2)
    r2 = g2.invoke(_state("persist-1", "第二轮问题"), cfg)
    contents = [getattr(m, "content", "") for m in fake2.seen[0]]
    assert "第一轮问题" in contents
    assert "第一轮回答" in contents
    assert "第二轮问题" in contents
    assert r2["messages"][-1].content == "第二轮回答"
