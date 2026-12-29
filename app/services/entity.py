"""从文本/对话历史里抽取“XX分公司/中心”实体（检索时继承会话上下文）。"""
import re

_SUFFIX = r"(?:分公司|研发中心|交付中心|销售中心|运营中心|服务中心)"
# 优先匹配“在 XX 分公司/中心”，其次匹配开头或标点后的“XX 分公司/中心”
_IN_RE = re.compile(r"在\s*([\u4e00-\u9fa5]{2,10}?" + _SUFFIX + r")")
_BARE_RE = re.compile(r"(?:^|[\s，。！？、；：,.;:!?])([\u4e00-\u9fa5]{2,10}?" + _SUFFIX + r")")


def extract_entity(text: str) -> str | None:
    text = text or ""
    m = _IN_RE.search(text) or _BARE_RE.search(text)
    return m.group(1) if m else None


def latest_entity(messages) -> str | None:
    """从最近的消息往前找第一个提到的分公司/中心。"""
    for message in reversed(messages or []):
        content = getattr(message, "content", None)
        if isinstance(content, str):
            entity = extract_entity(content)
            if entity:
                return entity
    return None
