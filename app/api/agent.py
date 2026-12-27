import uuid

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from app.services.graph import run_turn

router = APIRouter(prefix="/api/v1", tags=["agent"])


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=2000)
    session_id: str | None = Field(default=None, max_length=80)


class ChatResponse(BaseModel):
    session_id: str
    answer: str
    citations: list[dict] = []
    steps: int = 0
    max_steps: int = 0


@router.post("/agent/chat", response_model=ChatResponse)
def agent_chat(body: ChatRequest):
    """一轮 Agent 对话：session_id 相同 → 多轮共享历史；不传则自动生成新会话。"""
    message = body.message.strip()
    if not message:
        raise HTTPException(status_code=400, detail="message 不能为空")
    session_id = body.session_id or uuid.uuid4().hex
    try:
        return run_turn(session_id, message)
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"Agent 处理失败: {type(e).__name__}")
