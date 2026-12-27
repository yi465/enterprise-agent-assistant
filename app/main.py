from fastapi import FastAPI

from app.api import agent

app = FastAPI(title="企业多轮 Agent 助手", version="0.1.0")
app.include_router(agent.router)


@app.get("/healthz")
def healthz():
    return {"status": "ok"}
