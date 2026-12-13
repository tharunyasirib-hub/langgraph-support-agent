"""HTTP API: customers send messages; support reps answer escalated conversations."""

import os
from typing import Literal

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from .graph import build_graph, resume_with_human, run_turn


class MessageIn(BaseModel):
    text: str = Field(min_length=1, max_length=4000)
    customer_id: str | None = None  # in production this comes from the auth session, not the body


class HumanReplyIn(BaseModel):
    action: Literal["approve", "reply"]
    text: str | None = None


def _default_graph():
    if os.getenv("OPENAI_API_KEY"):
        from .llm import OpenAILLM

        return build_graph(llm=OpenAILLM())
    return build_graph()


def create_app(graph=None) -> FastAPI:
    app = FastAPI(title="LangGraph support agent", version="0.1.0")
    app.state.graph = graph or _default_graph()

    @app.post("/conversations/{thread_id}/messages")
    def send_message(thread_id: str, body: MessageIn) -> dict:
        return run_turn(app.state.graph, thread_id, body.text, body.customer_id)

    @app.get("/conversations/{thread_id}")
    def get_conversation(thread_id: str) -> dict:
        snapshot = app.state.graph.get_state({"configurable": {"thread_id": thread_id}})
        if not snapshot.values:
            raise HTTPException(404, "conversation not found")
        return {
            "messages": [
                {"role": m.type, "name": getattr(m, "name", None), "content": m.content}
                for m in snapshot.values.get("messages", [])
            ],
            "pending_human": bool(snapshot.interrupts),
        }

    @app.post("/conversations/{thread_id}/human-reply")
    def human_reply(thread_id: str, body: HumanReplyIn) -> dict:
        snapshot = app.state.graph.get_state({"configurable": {"thread_id": thread_id}})
        if not snapshot.interrupts:
            raise HTTPException(409, "this conversation is not waiting for a human")
        if body.action == "reply" and not body.text:
            raise HTTPException(422, "text is required when action is 'reply'")
        return resume_with_human(app.state.graph, thread_id, body.action, body.text)

    return app


app = create_app()
