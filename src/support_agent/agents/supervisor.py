"""The supervisor: asks the LLM for the next step, then enforces rules the LLM can't break."""

import logging

from ..llm import SupportLLM
from ..state import SupportState

log = logging.getLogger(__name__)
CONFIDENCE_THRESHOLD = 0.6
MAX_STEPS = 6


def allowed_routes(state: SupportState) -> list[str]:
    visited = state.get("visited", [])
    if state.get("draft"):
        return ["finish", "human"]
    allowed = ["draft", "human"]
    if "retrieval" not in visited:
        allowed.insert(0, "retrieval")
    if "account" not in visited and state.get("customer_id"):
        allowed.insert(0, "account")
    return allowed


def make_supervisor(
    llm: SupportLLM, threshold: float = CONFIDENCE_THRESHOLD, max_steps: int = MAX_STEPS
):
    def supervisor(state: SupportState) -> dict:
        steps = state.get("steps", 0) + 1
        allowed = allowed_routes(state)

        # Hard rules first: these never depend on the model.
        if steps > max_steps:
            return {
                "next": "human",
                "route_reason": "step budget exhausted",
                "steps": steps,
                "escalation_reason": "the agents could not resolve this within the step budget",
            }
        if state.get("draft") and state.get("confidence", 0) < threshold:
            return {
                "next": "human",
                "route_reason": "low confidence draft",
                "steps": steps,
                "escalation_reason": f"draft confidence {state.get('confidence', 0):.2f} < {threshold}",
            }

        context = {
            "visited": state.get("visited", []),
            "kb_titles": [d["title"] for d in state.get("kb_docs", [])],
            "account_found": bool(state.get("account")),
            "has_draft": bool(state.get("draft")),
        }
        decision = llm.route(state["question"], context, allowed)
        nxt = decision.next if decision.next in allowed else allowed[0]
        if nxt != decision.next:
            log.warning(
                "router chose a disallowed step", extra={"chosen": decision.next, "used": nxt}
            )
        update = {"next": nxt, "route_reason": decision.reason, "steps": steps}
        if nxt == "human" and not state.get("escalation_reason"):
            update["escalation_reason"] = decision.reason
        return update

    return supervisor
