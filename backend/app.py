"""FastAPI server between the Chrome extension and the Qwen-Agent code."""

import json
from typing import Iterator, Literal

import requests
from fastapi import FastAPI
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from backend import agent

app = FastAPI()


class SummaryRequest(BaseModel):
    content: str
    model: str = agent.DEFAULT_MODEL


class Turn(BaseModel):
    role: Literal["user", "assistant"]
    content: str


class QuestionRequest(SummaryRequest):
    question: str
    history: list[Turn] = []


def stream(events: Iterator[dict]) -> StreamingResponse:
    """Send events as one JSON object per line."""

    def lines():
        try:
            for event in events:
                yield json.dumps(event) + "\n"
        except Exception as error:  # the 200 status is already sent, so report it in the stream
            yield json.dumps({"type": "error", "text": str(error)}) + "\n"

    return StreamingResponse(lines(), media_type="application/x-ndjson")


@app.get("/models")
def models():
    tags = requests.get(f"{agent.OLLAMA_URL}/api/tags", timeout=5).json()
    return {"default": agent.DEFAULT_MODEL, "models": [m["name"] for m in tags["models"]]}


@app.post("/summarize")
def summarize(request: SummaryRequest):
    return stream(agent.summarize(request.content, request.model))


@app.post("/ask")
def ask(request: QuestionRequest):
    history = [turn.model_dump() for turn in request.history]
    return stream(agent.answer(request.content, request.question, history, request.model))
