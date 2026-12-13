from fastapi.testclient import TestClient

from support_agent import build_graph
from support_agent.agents.supervisor import allowed_routes
from support_agent.app import create_app
from support_agent.graph import resume_with_human, run_turn
from support_agent.knowledge import InMemoryKB
from support_agent.llm import RouteDecision, RuleBasedLLM


def test_kb_search_ranks_relevant_article():
    kb = InMemoryKB.from_package_data()
    assert kb.search("how do I reset my password")[0]["id"] == "kb-001"
    assert kb.search("zzzz qqqq") == []


def test_policy_question_goes_through_retrieval():
    graph = build_graph()
    out = run_turn(graph, "t1", "What is your refund policy for annual plans?")
    assert out["status"] == "resolved"
    assert out["resolved_by"] == "agent"
    assert "30 days" in out["reply"]
    assert out["path"] == ["retrieval", "draft"]


def test_order_question_uses_account_tools():
    graph = build_graph()
    out = run_turn(graph, "t2", "Where is my order ORD-1001?", customer_id="cus_100")
    assert out["status"] == "resolved"
    assert "shipped via UPS" in out["reply"]
    assert out["path"][0] == "account"


def test_billing_issue_for_failed_payment():
    out = run_turn(
        build_graph(), "t3", "Why did my payment fail on my subscription?", customer_id="cus_200"
    )
    assert "update your card" in out["reply"]


def test_low_confidence_escalates_and_human_can_reply():
    graph = build_graph()
    out = run_turn(graph, "t4", "Can you integrate with my spaceship telemetry?")
    assert out["status"] == "pending_human"
    assert "confidence" in out["handoff"]["reason"]

    final = resume_with_human(
        graph, "t4", "reply", "We don't support that yet, but I've logged it."
    )
    assert final["status"] == "resolved"
    assert final["resolved_by"] == "human"
    assert final["reply"].startswith("We don't support that yet")


def test_human_can_approve_the_draft():
    graph = build_graph()
    out = run_turn(graph, "t5", "I want to talk to a human about the refund policy")
    assert out["status"] == "pending_human"
    final = resume_with_human(graph, "t5", "approve")
    assert final["resolved_by"] == "human"


def test_conversation_history_persists_across_turns():
    graph = build_graph()
    run_turn(graph, "t6", "How do I reset my password?")
    out = run_turn(graph, "t6", "And how do I export my data?")
    assert "export" in out["reply"].lower()
    state = graph.get_state({"configurable": {"thread_id": "t6"}}).values
    assert len(state["messages"]) == 4  # two customer turns, two replies
    assert state["visited"] == ["retrieval", "draft"]  # reset per turn


def test_supervisor_overrides_disallowed_route():
    class StubbornLLM(RuleBasedLLM):
        def route(self, question, context, allowed):
            return RouteDecision(next="account", reason="always account")

    graph = build_graph(llm=StubbornLLM())
    out = run_turn(
        graph, "t7", "How long does shipping take?"
    )  # no customer_id: account not allowed
    assert out["status"] == "resolved"
    assert "account" not in out["path"]


def test_allowed_routes():
    assert allowed_routes({"customer_id": "c", "visited": []}) == [
        "account",
        "retrieval",
        "draft",
        "human",
    ]
    assert allowed_routes({"draft": "x"}) == ["finish", "human"]


def test_api_flow():
    client = TestClient(create_app(build_graph()))
    r = client.post("/conversations/c1/messages", json={"text": "How long does shipping take?"})
    assert r.json()["status"] == "resolved"
    assert (
        client.post("/conversations/c1/human-reply", json={"action": "approve"}).status_code == 409
    )

    r = client.post("/conversations/c2/messages", json={"text": "I need a manager, now."})
    assert r.json()["status"] == "pending_human"
    assert client.get("/conversations/c2").json()["pending_human"] is True
    r = client.post(
        "/conversations/c2/human-reply", json={"action": "reply", "text": "Hi, I'm Dana."}
    )
    assert r.json()["reply"] == "Hi, I'm Dana."
    assert client.get("/conversations/missing").status_code == 404
