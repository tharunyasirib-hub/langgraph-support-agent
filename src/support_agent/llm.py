"""The model calls the graph makes: routing decisions and reply drafts.

``OpenAILLM`` uses structured outputs (JSON schema) so the supervisor's decision is always a
valid route. ``RuleBasedLLM`` is a deterministic stand-in for tests, CI and offline demos.
"""

import json
import os
import re
from typing import Protocol

import httpx
from pydantic import BaseModel, Field

from .state import KBDoc, Route


class RouteDecision(BaseModel):
    next: Route
    reason: str = Field(description="one short sentence explaining the choice")


class Draft(BaseModel):
    reply: str
    confidence: float = Field(ge=0, le=1, description="how well the sources support the reply")


class SupportLLM(Protocol):
    def route(self, question: str, context: dict, allowed: list[str]) -> RouteDecision: ...
    def draft(self, question: str, kb_docs: list[KBDoc], account: dict | None) -> Draft: ...


ROUTER_PROMPT = """You are the supervisor of a customer support team of agents.
Pick the single next step for the customer's question.
- retrieval: search help-center articles (policies, how-to questions)
- account: look up the signed-in customer's plan, billing or orders
- draft: write the reply once enough information has been gathered
- human: hand off to a human (customer asks for one, is angry, or it is a legal/security issue)
- finish: only after a reply has been drafted
Allowed next steps right now: {allowed}"""

DRAFT_PROMPT = """You write replies for customer support. Use only the help-center articles and
account data provided. If they don't answer the question, say a teammate will follow up, and set
confidence low. Be concise and friendly. Never invent policies, dates or order details."""


class OpenAILLM:
    def __init__(
        self,
        model: str = "gpt-4o",
        base_url: str = "https://api.openai.com/v1",
        api_key: str | None = None,
    ):
        self.model = model
        self._client = httpx.Client(
            base_url=base_url,
            headers={"Authorization": f"Bearer {api_key or os.environ['OPENAI_API_KEY']}"},
            timeout=60,
        )

    def _structured(self, system: str, user: str, schema: type[BaseModel]) -> BaseModel:
        json_schema = schema.model_json_schema()
        json_schema["additionalProperties"] = False
        resp = self._client.post(
            "/chat/completions",
            json={
                "model": self.model,
                "temperature": 0,
                "messages": [
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
                "response_format": {
                    "type": "json_schema",
                    "json_schema": {"name": schema.__name__, "schema": json_schema, "strict": True},
                },
            },
        )
        resp.raise_for_status()
        return schema.model_validate_json(resp.json()["choices"][0]["message"]["content"])

    def route(self, question: str, context: dict, allowed: list[str]) -> RouteDecision:
        user = f"Question: {question}\n\nWhat we know so far:\n{json.dumps(context, indent=2)}"
        return self._structured(
            ROUTER_PROMPT.format(allowed=", ".join(allowed)), user, RouteDecision
        )

    def draft(self, question: str, kb_docs: list[KBDoc], account: dict | None) -> Draft:
        articles = "\n\n".join(f"[{d['id']}] {d['title']}\n{d['text']}" for d in kb_docs) or "none"
        user = (
            f"Question: {question}\n\nHelp-center articles:\n{articles}\n\n"
            f"Account data:\n{json.dumps(account) if account else 'none'}"
        )
        return self._structured(DRAFT_PROMPT, user, Draft)


_ACCOUNT_WORDS = re.compile(
    r"\b(order|ord-\d+|billing|payment|charged|invoice|my plan|renew|subscription|account)\b", re.I
)
_HUMAN_WORDS = re.compile(
    r"\b(human|person|agent|representative|manager|lawyer|legal|sue|fraud|hacked)\b", re.I
)
_ORDER_ID = re.compile(r"\bORD-\d+\b", re.I)


class RuleBasedLLM:
    """Keyword routing and template replies: deterministic, so graph behavior is testable."""

    def route(self, question: str, context: dict, allowed: list[str]) -> RouteDecision:
        visited = context.get("visited", [])
        if "human" in allowed and _HUMAN_WORDS.search(question):
            return RouteDecision(
                next="human", reason="customer asked for a person or raised a sensitive issue"
            )
        if "account" in allowed and "account" not in visited and _ACCOUNT_WORDS.search(question):
            return RouteDecision(
                next="account", reason="question is about the customer's own account"
            )
        if "retrieval" in allowed and "retrieval" not in visited and not _ORDER_ID.search(question):
            return RouteDecision(next="retrieval", reason="check help-center articles")
        if "draft" in allowed:
            return RouteDecision(next="draft", reason="enough information to reply")
        return RouteDecision(next="finish", reason="reply drafted")

    def draft(self, question: str, kb_docs: list[KBDoc], account: dict | None) -> Draft:
        if account and account.get("order"):
            o = account["order"]
            eta = f", expected {o['eta']}" if o.get("eta") else ""
            carrier = f" via {o['carrier']}" if o.get("carrier") else ""
            return Draft(
                reply=f"Your order {o['id']} ({o['item']}) is {o['status']}{carrier}{eta}.",
                confidence=0.9,
            )
        if account and account.get("billing_status") == "payment_failed":
            return Draft(
                reply="Your last payment didn't go through. Please update your card under "
                "Settings, then Billing, and we'll retry it automatically.",
                confidence=0.8,
            )
        if kb_docs and kb_docs[0]["score"] >= 0.5:
            top = kb_docs[0]
            return Draft(reply=f"{top['text']} (Source: {top['title']})", confidence=0.8)
        return Draft(
            reply="Thanks for reaching out. A teammate will follow up shortly.", confidence=0.2
        )
