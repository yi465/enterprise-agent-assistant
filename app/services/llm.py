"""DeepSeek 对话模型封装（LangChain 的 ChatOpenAI）。"""
from functools import lru_cache

from langchain_openai import ChatOpenAI

from app.config import settings


@lru_cache
def get_llm() -> ChatOpenAI:
    """返回一个带超时/重试的 ChatOpenAI；base_url 指向 DeepSeek（OpenAI 兼容协议）。"""
    return ChatOpenAI(
        model=settings.deepseek_model,        # 模型名：deepseek-flash
        api_key=settings.deepseek_api_key,    # key 只从服务端 .env 读，不写死
        base_url=settings.deepseek_base_url,  # https://api.deepseek.com
        temperature=0.2,                      # 低温度：稳定、少自由发挥
        max_tokens=1024,                      # 输出上限
        timeout=settings.llm_timeout_seconds, # 超时 20 秒
        max_retries=2,                        # 失败重试 2 次
    )
