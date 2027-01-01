"""Web page and API. It only accepts connections from this computer.

python api.py     then open http://127.0.0.1:8000   (API docs: /docs)
"""
from contextlib import asynccontextmanager
from pathlib import Path
from threading import Lock
from typing import Literal

from fastapi import FastAPI
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from schema import ServiceResponse
from service import Service

state = {}
one_at_a_time = Lock()    # the service counts tokens per question, so do not mix two questions


@asynccontextmanager
async def lifespan(app):
    state["service"] = Service()     # load the documents and search model once, at start
    yield


app = FastAPI(title="Grounded Clinical Document Q&A", lifespan=lifespan)


class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=500)
    simulate: Literal["", "tool_timeout", "bad_json"] = ""


@app.get("/", include_in_schema=False)
def page():
    return FileResponse(Path(__file__).with_name("page.html"))


@app.get("/health")
def health():
    return {"status": "ok", "chunks": len(state["service"].retriever.chunks)}


@app.post("/ask")
def ask(request: AskRequest) -> ServiceResponse:
    with one_at_a_time:
        return state["service"].ask(request.question, simulate=request.simulate)


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000)
