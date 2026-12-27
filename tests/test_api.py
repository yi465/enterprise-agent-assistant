"""接口测试：健康检查、/agent/chat 路由与 session_id 透传（假 run_turn，不调真实 API）。"""
from fastapi.testclient import TestClient

from app.api import agent as agent_api
from app.main import app

client = TestClient(app)


def test_healthz():
    r = client.get("/healthz")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"


def test_chat_ok(monkeypatch):
    monkeypatch.setattr(
        agent_api,
        "run_turn",
        lambda sid, msg: {
            "session_id": sid,
            "answer": "答案 [1]",
            "citations": [],
            "steps": 2,
            "max_steps": 4,
        },
    )
    r = client.post("/api/v1/agent/chat", json={"message": "你好"})
    assert r.status_code == 200
    body = r.json()
    assert body["answer"] == "答案 [1]"
    assert body["session_id"]
    assert body["steps"] == 2


def test_chat_passes_session_id(monkeypatch):
    seen = {}

    def fake_run(sid, msg):
        seen["sid"] = sid
        return {
            "session_id": sid,
            "answer": "继续 [1]",
            "citations": [],
            "steps": 1,
            "max_steps": 4,
        }

    monkeypatch.setattr(agent_api, "run_turn", fake_run)
    r = client.post("/api/v1/agent/chat", json={"message": "继续", "session_id": "sess-123"})
    assert r.status_code == 200
    assert seen["sid"] == "sess-123"
    assert r.json()["session_id"] == "sess-123"


def test_chat_empty_message_400(monkeypatch):
    monkeypatch.setattr(agent_api, "run_turn", lambda sid, msg: {})  # 不应被调用到
    r = client.post("/api/v1/agent/chat", json={"message": "   "})
    assert r.status_code == 400
