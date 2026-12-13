"""Human-in-the-loop handoff and the final step."""

from langchain_core.messages import AIMessage
from langgraph.types import interrupt

from ..state import SupportState


def human_review(state: SupportState) -> dict:
    """Pause the graph until a support rep responds.

    The checkpointer saves the full state, so the rep can answer minutes or days later and the
    graph resumes exactly here. The rep can approve the draft, edit it, or write a new reply.
    """
    decision = interrupt(
        {
            "question": state["question"],
            "draft": state.get("draft"),
            "confidence": state.get("confidence"),
            "reason": state.get("escalation_reason"),
            "kb_docs": [d["id"] for d in state.get("kb_docs", [])],
        }
    )
    action = (decision or {}).get("action", "reply")
    if action == "approve" and state.get("draft"):
        reply = state["draft"]
    else:
        reply = (decision or {}).get("text") or "A teammate will follow up with you by email."
    return {"messages": [AIMessage(content=reply, name="human_agent")], "resolved_by": "human"}


def finish(state: SupportState) -> dict:
    return {
        "messages": [AIMessage(content=state["draft"], name="support_agent")],
        "resolved_by": "agent",
    }
