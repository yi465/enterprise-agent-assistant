"""给 Agent 用的工具（Tool）。

Day 1 只有只读工具 search_docs：调用现有 RAG 后端的 /retrieve。
（Day 2 会加写操作 create_ticket，需要人工确认。）
"""
import httpx
from langchain_core.tools import tool

from app.config import settings


def search_rag(query: str, top_k: int | None = None) -> dict:
    """调 RAG 后端 /retrieve，返回 {"context": 给模型看的编号片段, "hits": 原始命中, "error": bool}。"""
    k = top_k or settings.agent_top_k
    try:
        resp = httpx.post(
            settings.rag_base_url.rstrip("/") + "/api/v1/retrieve",  # 现有 RAG 项目的检索接口
            headers={"X-API-Key": settings.rag_api_key},             # RAG 接口需要 API Key
            json={"question": query, "top_k": k, "min_score": settings.agent_min_score},
            timeout=settings.rag_timeout_seconds,
        )
        resp.raise_for_status()              # 非 2xx 抛异常
        hits = resp.json().get("hits", [])   # 命中片段列表
    except Exception as e:
        # 工具失败不要直接崩：把错误变成一句话回给模型，让它拒答/重试
        return {
            "context": f"检索服务暂时不可用（{type(e).__name__}），无法获取资料。",
            "hits": [],
            "error": True,
        }

    if not hits:                             # RAG 没检索到
        return {"context": "未检索到相关资料。", "hits": [], "error": False}

    # 给片段编号 [1][2]…，和 RAG 项目的引用格式一致
    context = "\n\n".join(
        f"[{i + 1}] ({h['filename']} 第{h['chunk_index'] + 1}段)\n{h['content']}"
        for i, h in enumerate(hits)
    )
    return {"context": context, "hits": hits, "error": False}


@tool
def search_docs(query: str, top_k: int = 5) -> str:
    """在企业制度文档库里检索与 query 相关的片段。
    适用于差旅报销、请假、信息安全、IT 支持、员工手册、入职等问题。
    问题里出现“XX分公司/XX中心”时，query 里要原样保留这些名称。
    """
    # 函数名 = 工具名（name）
    # 三引号 = 给模型看的描述（description）：决定它什么时候调这个工具
    # 参数签名（query: str, top_k: int = 5）= 给模型看的参数格式（parameters）
    # 真实的工具执行在 graph.py 的 tools_node 里用 search_rag 完成并收集 citations；
    # 这里返回 context 是为了让 @tool 生成的 schema 完整、也可单独测试。
    return search_rag(query, top_k)["context"]


@tool
def create_ticket(title: str, description: str = "", priority: str = "normal") -> str:
    """创建一个行政/IT 工单。只在用户明确要求“创建工单/报修/提工单”时使用。
    title 简短概括问题；description 补充细节；priority 只能是 low / normal / high。
    """
    # 这是“写操作”：模型请求后不会直接执行！
    # graph.py 的 tools_node 会先 interrupt() 让用户确认，同意后才调用 tickets.create_ticket 写库。
    raise RuntimeError("create_ticket 必须经过人工确认，由 graph 的 tools_node 执行")


TOOLS = [search_docs, create_ticket]   # 交给 model.bind_tools 的工具清单
