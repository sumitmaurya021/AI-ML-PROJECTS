"""
FastAPI server — model aur agent ke liye REST API.
OpenAI-compatible /v1/chat/completions endpoint.

Run:
    uvicorn deploy.api:app --host 0.0.0.0 --port 8000 --reload

Free deployment options:
  - HuggingFace Spaces (static + Gradio)
  - Railway.app (free tier)
  - Render.com (free tier)
  - Cloudflare Workers (edge, free)
"""

import os
import sys
import time
import uuid
from typing import Optional, List
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Depends
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# ── Pydantic schemas ──────────────────────────────────────────────────────────

class ChatMessage(BaseModel):
    role: str
    content: str


class ChatCompletionRequest(BaseModel):
    model: str = "default"
    messages: List[ChatMessage]
    temperature: float = Field(default=0.7, ge=0.0, le=2.0)
    max_tokens: int = Field(default=512, ge=1, le=4096)
    stream: bool = False


class ChatCompletionChoice(BaseModel):
    index: int
    message: ChatMessage
    finish_reason: str = "stop"


class ChatCompletionResponse(BaseModel):
    id: str
    object: str = "chat.completion"
    created: int
    model: str
    choices: List[ChatCompletionChoice]
    usage: dict


class AgentRequest(BaseModel):
    message: str
    session_id: Optional[str] = None


# ── App state ────────────────────────────────────────────────────────────────

app_state = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load model on startup"""
    provider = os.getenv("LLM_PROVIDER", "groq")
    model = os.getenv("MODEL_NAME", None)

    try:
        from agent.agent import Agent
        app_state["agent"] = Agent(provider=provider, model=model)
        app_state["sessions"] = {}
        print(f"Agent loaded | provider: {provider}")
    except Exception as e:
        print(f"Warning: Agent not loaded: {e}")
        app_state["agent"] = None

    yield
    app_state.clear()


app = FastAPI(
    title="AI Model API",
    description="Self-hosted LLM API — OpenAI compatible",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── Routes ───────────────────────────────────────────────────────────────────

@app.get("/health")
async def health():
    return {
        "status": "ok",
        "agent_loaded": app_state.get("agent") is not None,
        "timestamp": int(time.time()),
    }


@app.get("/v1/models")
async def list_models():
    return {
        "object": "list",
        "data": [{"id": "default", "object": "model", "owned_by": "self-hosted"}],
    }


@app.post("/v1/chat/completions", response_model=ChatCompletionResponse)
async def chat_completions(request: ChatCompletionRequest):
    """OpenAI-compatible chat endpoint"""
    agent = app_state.get("agent")
    if not agent:
        raise HTTPException(status_code=503, detail="Model not loaded")

    # Last user message extract karo
    user_messages = [m for m in request.messages if m.role == "user"]
    if not user_messages:
        raise HTTPException(status_code=400, detail="No user message found")

    last_user_msg = user_messages[-1].content

    try:
        response_text = agent.chat(last_user_msg, verbose=False)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

    return ChatCompletionResponse(
        id=f"chatcmpl-{uuid.uuid4().hex[:8]}",
        created=int(time.time()),
        model=request.model,
        choices=[
            ChatCompletionChoice(
                index=0,
                message=ChatMessage(role="assistant", content=response_text),
            )
        ],
        usage={
            "prompt_tokens": sum(len(m.content.split()) for m in request.messages),
            "completion_tokens": len(response_text.split()),
            "total_tokens": 0,
        },
    )


@app.post("/agent/chat")
async def agent_chat(request: AgentRequest):
    """Stateful agent chat with session support"""
    agent = app_state.get("agent")
    if not agent:
        raise HTTPException(status_code=503, detail="Agent not loaded")

    session_id = request.session_id or str(uuid.uuid4())

    # Session-specific agent maintain karo
    if session_id not in app_state["sessions"]:
        from agent.agent import Agent
        app_state["sessions"][session_id] = Agent(
            provider=os.getenv("LLM_PROVIDER", "groq"),
        )

    session_agent = app_state["sessions"][session_id]

    try:
        response = session_agent.chat(request.message, verbose=False)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

    return {
        "session_id": session_id,
        "response": response,
        "iterations": session_agent.iteration,
    }


@app.delete("/agent/session/{session_id}")
async def clear_session(session_id: str):
    """Session clear karo"""
    if session_id in app_state.get("sessions", {}):
        del app_state["sessions"][session_id]
        return {"status": "cleared", "session_id": session_id}
    raise HTTPException(status_code=404, detail="Session not found")
