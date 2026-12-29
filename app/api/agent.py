import uuid

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from app.services import tickets
from app.services.graph import NoPendingApproval, approve, run_turn

router = APIRouter(prefix="/api/v1", tags=["agent"])


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=2000)
    session_id: str | None = Field(default=None, max_length=80)


class ChatResponse(BaseModel):
    session_id: str
    status: str = "completed"          # completed | awaiting_approval
    answer: str
    citations: list[dict] = []
    steps: int = 0
    max_steps: int = 0
    tool_calls: list[dict] = []
    pending: dict | None = None


class ApproveRequest(BaseModel):
    session_id: str = Field(min_length=1, max_length=80)
    approved: bool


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


@router.post("/agent/approve", response_model=ChatResponse)
def agent_approve(body: ApproveRequest):
    """对 Agent 暂停等待的写操作（创建工单）做确认：同意才真的写库。"""
    try:
        return approve(body.session_id, body.approved)
    except NoPendingApproval as e:
        raise HTTPException(status_code=409, detail=str(e))
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"Agent 处理失败: {type(e).__name__}")


@router.get("/agent/tickets")
def agent_tickets(session_id: str | None = None):
    """查看工单列表（可按 session_id 过滤），方便验证“确认后才创建”。"""
    return {"tickets": tickets.list_tickets(session_id)}
