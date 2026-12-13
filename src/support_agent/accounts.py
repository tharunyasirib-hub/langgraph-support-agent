"""Account and order lookups, exposed to the account agent as LangChain tools."""

import json
from importlib import resources
from typing import Protocol

from langchain_core.tools import StructuredTool


class AccountService(Protocol):
    def get_account(self, customer_id: str) -> dict | None: ...
    def get_order(self, customer_id: str, order_id: str) -> dict | None: ...


class FakeAccountService:
    """Fictional customers for demos and tests. Replace with your CRM / billing API client."""

    def __init__(self, customers: dict[str, dict] | None = None):
        if customers is None:
            raw = resources.files("support_agent").joinpath("data/customers.json").read_text()
            customers = json.loads(raw)
        self._customers = customers

    def get_account(self, customer_id: str) -> dict | None:
        c = self._customers.get(customer_id)
        if c is None:
            return None
        return {k: v for k, v in c.items() if k != "orders"} | {
            "open_orders": len(c.get("orders", []))
        }

    def get_order(self, customer_id: str, order_id: str) -> dict | None:
        for order in self._customers.get(customer_id, {}).get("orders", []):
            if order["id"].lower() == order_id.lower():
                return order
        return None


def make_tools(service: AccountService) -> list[StructuredTool]:
    """Tools an LLM can call. The customer ID always comes from the authenticated session,
    never from the model, so one customer can't look up another's account."""

    def lookup_account(customer_id: str) -> dict:
        """Get plan, billing status and open order count for the signed-in customer."""
        return service.get_account(customer_id) or {"error": "account not found"}

    def get_order_status(customer_id: str, order_id: str) -> dict:
        """Get the status of one order, such as ORD-1001, for the signed-in customer."""
        return service.get_order(customer_id, order_id) or {"error": f"order {order_id} not found"}

    return [
        StructuredTool.from_function(lookup_account),
        StructuredTool.from_function(get_order_status),
    ]
