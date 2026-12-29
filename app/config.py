from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # 对话模型（DeepSeek，OpenAI 兼容）
    deepseek_api_key: str = ""
    deepseek_base_url: str = "https://api.deepseek.com"
    deepseek_model: str = "deepseek-flash"
    llm_timeout_seconds: float = 20

    # 现有 RAG 后端（企业文档 RAG 项目）——search_docs 工具调用它
    rag_base_url: str = "http://localhost:8000"
    rag_api_key: str = "local-dev-key"
    rag_timeout_seconds: float = 20

    # Agent 参数
    agent_max_steps: int = 4       # 一轮最多调模型几次（防死循环）
    agent_top_k: int = 5           # search_docs 默认取回几条片段
    agent_min_score: float = 0.35  # RAG 检索的相似度阈值

    # 持久化存储（Day 2）
    checkpoint_db_path: str = "data/checkpoints.sqlite"  # LangGraph 会话/中断状态
    tickets_db_path: str = "data/tickets.sqlite"         # 工单表


settings = Settings()
