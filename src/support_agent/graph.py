"""Graph wiring: a supervisor routes between worker agents until a reply is ready.

START → supervisor ─┬─▶ retrieval ─┐
                    ├─▶ account ───┤ (back to supervisor)
                    ├─▶ draft ─────┘
                    ├─▶ human (interrupt; resumes with the rep's reply) → END
                    └─▶ finish → END
"""

from langchain_core.messages import HumanMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command

from .accounts import AccountService, FakeAccountService
from .agents import (
    finish,
    human_review,
    make_account_agent,
    make_drafting_agent,
    make_retrieval_agent,
    make_supervisor,
)
from .knowledge import InMemoryKB, KnowledgeBase
from .llm import RuleBasedLLM, SupportLLM
from .state import SupportState


def build_graph(
    llm: SupportLLM | None = None,
    kb: KnowledgeBase | None = None,
    accounts: AccountService | None = None,
    checkpointer=None,
):
    llm = llm or RuleBasedLLM()
    kb = kb or InMemoryKB.from_package_data()
    accounts = accounts or FakeAccountService()

    g = StateGraph(SupportState)
    g.add_node("supervisor", make_supervisor(llm))
    g.add_node("retrieval", make_retrieval_agent(kb))
    g.add_node("account", make_account_agent(accounts))
    g.add_node("draft", make_drafting_agent(llm))
    g.add_node("human", human_review)
    g.add_node("finish", finish)

    g.add_edge(START, "supervisor")
    g.add_conditional_edges(
        "supervisor", lambda s: s["next"], ["retrieval", "account", "draft", "human", "finish"]
    )
    for worker in ("retrieval", "account", "draft"):
        g.add_edge(worker, "supervisor")
    g.add_edge("human", END)
    g.add_edge("finish", END)
    return g.compile(checkpointer=checkpointer or InMemorySaver())


def new_turn(question: str, customer_id: str | None = None) -> dict:
    """Input for a new customer message: resets per-turn fields, keeps the conversation history."""
    return {
        "messages": [HumanMessage(content=question)],
        "question": question,
        "customer_id": customer_id,
        "steps": 0,
        "visited": None,
        "kb_docs": [],
        "account": None,
        "draft": "",
        "confidence": 0.0,
        "escalation_reason": None,
        "resolved_by": None,
    }


def run_turn(graph, thread_id: str, question: str, customer_id: str | None = None) -> dict:
    """Run one customer message. Returns the reply, or the pending handoff if a human is needed."""
    config = {"configurable": {"thread_id": thread_id}}
    result = graph.invoke(new_turn(question, customer_id), config)
    return summarize(result)


def resume_with_human(graph, thread_id: str, action: str, text: str | None = None) -> dict:
    config = {"configurable": {"thread_id": thread_id}}
    result = graph.invoke(Command(resume={"action": action, "text": text}), config)
    return summarize(result)


def summarize(result: dict) -> dict:
    if result.get("__interrupt__"):
        return {
            "status": "pending_human",
            "handoff": result["__interrupt__"][0].value,
            "path": result.get("visited", []),
        }
    return {
        "status": "resolved",
        "reply": result["messages"][-1].content,
        "resolved_by": result.get("resolved_by"),
        "confidence": result.get("confidence"),
        "path": result.get("visited", []),
    }
