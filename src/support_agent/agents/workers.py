"""Worker agents. Each does one job and reports back to the supervisor."""

import re

from ..accounts import AccountService, make_tools
from ..knowledge import KnowledgeBase
from ..llm import SupportLLM
from ..state import SupportState

_ORDER_ID = re.compile(r"\bORD-\d+\b", re.I)


def make_retrieval_agent(kb: KnowledgeBase, k: int = 3):
    def retrieval(state: SupportState) -> dict:
        return {"kb_docs": kb.search(state["question"], k), "visited": ["retrieval"]}

    return retrieval


def make_account_agent(service: AccountService):
    lookup_account, get_order_status = make_tools(service)

    def account(state: SupportState) -> dict:
        customer_id = state.get("customer_id")
        if not customer_id:
            return {"account": None, "visited": ["account"]}
        info = lookup_account.invoke({"customer_id": customer_id})
        if "error" in info:
            return {"account": None, "visited": ["account"]}
        match = _ORDER_ID.search(state["question"])
        if match:
            order = get_order_status.invoke(
                {"customer_id": customer_id, "order_id": match.group(0)}
            )
            info = info | {"order": None if "error" in order else order}
        return {"account": info, "visited": ["account"]}

    return account


def make_drafting_agent(llm: SupportLLM):
    def drafting(state: SupportState) -> dict:
        draft = llm.draft(state["question"], state.get("kb_docs", []), state.get("account"))
        return {"draft": draft.reply, "confidence": draft.confidence, "visited": ["draft"]}

    return drafting
