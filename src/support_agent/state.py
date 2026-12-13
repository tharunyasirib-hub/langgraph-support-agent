from typing import Annotated, Literal, TypedDict

from langgraph.graph.message import add_messages

Route = Literal["retrieval", "account", "draft", "human", "finish"]


def merge_visited(old: list[str] | None, new: list[str] | None) -> list[str]:
    """Agents append their name; a new customer turn sends ``None`` to reset the list."""
    return [] if new is None else (old or []) + new


class KBDoc(TypedDict):
    id: str
    title: str
    text: str
    score: float


class SupportState(TypedDict, total=False):
    """Shared graph state. Every agent reads it and returns only the keys it changes."""

    messages: Annotated[list, add_messages]
    customer_id: str | None
    question: str
    next: Route
    route_reason: str
    steps: int
    visited: Annotated[list[str], merge_visited]
    kb_docs: list[KBDoc]
    account: dict | None
    draft: str
    confidence: float
    escalation_reason: str | None
    resolved_by: Literal["agent", "human"] | None
