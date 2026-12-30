"""LangGraph 状态图单测（假模型 / 假检索，不调真实 API）。"""
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.checkpoint.memory import MemorySaver

from app.services import graph as graph_mod


def _hit():
    return {
        "chunk_id": 1,
        "document_id": "doc-1",
        "filename": "employee_handbook_23.md",
        "chunk_index": 1,
        "content": "在福州分公司，新员工试用期为 1 个月。",
        "score": 0.88,
    }


class FakeLLM:
    """假 ChatOpenAI：bind_tools 返回自己；invoke 按顺序返回预设消息，并记录看到的消息。"""

    def __init__(self, replies):
        self.replies = list(replies)
        self.seen = []
        self.tools = None

    def bind_tools(self, tools):
        self.tools = tools
        return self

    def invoke(self, messages):
        self.seen.append(list(messages))
        return self.replies.pop(0)


def test_graph_calls_tool_then_answers(monkeypatch):
    # 假检索：返回一段福州分公司的资料
    def fake_search(query, top_k=None):
        return {
            "context": "[1] (employee_handbook_23.md 第2段)\n在福州分公司，新员工试用期为 1 个月。",
            "hits": [_hit()],
            "error": False,
        }

    monkeypatch.setattr(graph_mod, "search_rag", fake_search)
    fake = FakeLLM(
        [
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "search_docs",
                        "args": {"query": "在福州分公司，新员工试用期一般为几个月？"},
                        "id": "call_1",
                        "type": "tool_call",
                    }
                ],
            ),
            AIMessage(content="在福州分公司，新员工试用期为 1 个月 [1]。"),
        ]
    )
    graph = graph_mod.build_graph(llm=fake, checkpointer=MemorySaver())
    result = graph.invoke(
        {
            "messages": [HumanMessage(content="在福州分公司，新员工试用期一般为几个月？")],
            "steps": 0,
            "citations": [],
        },
        {"configurable": {"thread_id": "t-1"}},
    )
    assert result["steps"] == 2
    assert len(result["citations"]) == 1
    assert "1 个月" in result["messages"][-1].content
    # 第二次调模型时，模型应该能看到 ToolMessage（工具返回的资料）
    assert any(isinstance(m, ToolMessage) for m in fake.seen[1])


def test_graph_multi_turn_memory(monkeypatch):
    monkeypatch.setattr(
        graph_mod,
        "search_rag",
        lambda q, k=None: {"context": "未检索到相关资料。", "hits": [], "error": False},
    )
    fake = FakeLLM([AIMessage(content="第一轮回答"), AIMessage(content="第二轮回答")])
    graph = graph_mod.build_graph(llm=fake, checkpointer=MemorySaver())
    cfg = {"configurable": {"thread_id": "t-2"}}

    graph.invoke(
        {"messages": [HumanMessage(content="第一轮问题")], "steps": 0, "citations": []},
        cfg,
    )
    r2 = graph.invoke(
        {"messages": [HumanMessage(content="第二轮问题")], "steps": 0, "citations": []},
        cfg,
    )
    # 第二轮调模型时，历史里应该有第一轮的问题、回答和本轮问题
    contents = [getattr(m, "content", "") for m in fake.seen[1]]
    assert "第一轮问题" in contents
    assert "第一轮回答" in contents
    assert "第二轮问题" in contents
    assert r2["steps"] == 1
    assert r2["citations"] == []


def test_search_invalid_top_k_returns_tool_error(monkeypatch):
    # 模型传了非数字 top_k：不能抛异常，应回错误 ToolMessage 且不调用检索
    called = []
    monkeypatch.setattr(
        graph_mod,
        "search_rag",
        lambda q, k=None: called.append((q, k)) or {"context": "", "hits": [], "error": False},
    )
    fake = FakeLLM(
        [
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "search_docs",
                        "args": {"query": "在福州分公司，试用期几个月？", "top_k": "abc"},
                        "id": "c-bad-topk",
                        "type": "tool_call",
                    }
                ],
            ),
            AIMessage(content="参数有误，无法完成检索。"),
        ]
    )
    graph = graph_mod.build_graph(llm=fake, checkpointer=MemorySaver())
    result = graph.invoke(
        {
            "messages": [HumanMessage(content="试用期几个月？")],
            "steps": 0,
            "citations": [],
            "session_id": "t-bad-topk",
            "tool_calls": [],
        },
        {"configurable": {"thread_id": "t-bad-topk"}},
    )
    assert called == []
    assert result["tool_calls"][0]["status"] == "error"
    tool_messages = [m for m in result["messages"] if isinstance(m, ToolMessage)]
    assert tool_messages and "top_k" in tool_messages[0].content
    assert result["steps"] == 2


def test_search_top_k_is_clamped(monkeypatch):
    # top_k 超过上限 → clamp 到 5；负数/0 → clamp 到 1
    captured = []
    monkeypatch.setattr(
        graph_mod,
        "search_rag",
        lambda q, k=None: captured.append(k) or {"context": "[1] 资料", "hits": [_hit()], "error": False},
    )
    fake = FakeLLM(
        [
            AIMessage(
                content="",
                tool_calls=[
                    {"name": "search_docs", "args": {"query": "q", "top_k": 99}, "id": "c1", "type": "tool_call"},
                    {"name": "search_docs", "args": {"query": "q", "top_k": -3}, "id": "c2", "type": "tool_call"},
                ],
            ),
            AIMessage(content="答案 [1]"),
        ]
    )
    graph = graph_mod.build_graph(llm=fake, checkpointer=MemorySaver())
    graph.invoke(
        {
            "messages": [HumanMessage(content="q")],
            "steps": 0,
            "citations": [],
            "session_id": "t-clamp",
            "tool_calls": [],
        },
        {"configurable": {"thread_id": "t-clamp"}},
    )
    assert captured == [5, 1]


def test_search_inherits_entity_from_history(monkeypatch):
    # 模型补充检索时 query 没带“福州分公司”，工具层应从历史里补上
    captured = {}

    def fake_search(query, top_k=None):
        captured["query"] = query
        return {"context": "[1] 福州资料", "hits": [_hit()], "error": False}

    monkeypatch.setattr(graph_mod, "search_rag", fake_search)
    fake = FakeLLM(
        [
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "search_docs",
                        "args": {"query": "密码多久更换一次"},
                        "id": "c1",
                        "type": "tool_call",
                    }
                ],
            ),
            AIMessage(content="密码每 60 天更换一次 [1]。"),
        ]
    )
    graph = graph_mod.build_graph(llm=fake, checkpointer=MemorySaver())
    graph.invoke(
        {
            "messages": [
                HumanMessage(content="在福州分公司，新员工试用期一般为几个月？"),
                AIMessage(content="在福州分公司，新员工试用期为 1 个月 [1]。"),
                HumanMessage(content="那密码多久更换一次？"),
            ],
            "steps": 0,
            "citations": [],
            "session_id": "t-ent",
            "tool_calls": [],
        },
        {"configurable": {"thread_id": "t-ent"}},
    )
    assert "在福州分公司" in captured["query"]
    assert "密码多久更换一次" in captured["query"]


def test_graph_max_steps(monkeypatch):
    monkeypatch.setattr(
        graph_mod,
        "search_rag",
        lambda q, k=None: {"context": "[1] 资料", "hits": [_hit()], "error": False},
    )
    max_steps = graph_mod.settings.agent_max_steps
    fake = FakeLLM(
        [
            AIMessage(
                content="",
                tool_calls=[
                    {"name": "search_docs", "args": {"query": "q"}, "id": f"c{i}", "type": "tool_call"}
                ],
            )
            for i in range(max_steps)
        ]
    )
    graph = graph_mod.build_graph(llm=fake, checkpointer=MemorySaver())
    result = graph.invoke(
        {"messages": [HumanMessage(content="一直搜")], "steps": 0, "citations": []},
        {"configurable": {"thread_id": "t-3"}},
    )
    assert result["steps"] == max_steps
    assert len(fake.seen) == max_steps
    assert result["citations"]
