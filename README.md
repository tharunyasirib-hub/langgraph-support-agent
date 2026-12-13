# Multi-Agent Customer Support Assistant (LangGraph)

A supervisor graph that routes each customer question to specialist agents (help-center retrieval, account lookup, reply drafting) and hands off to a human when the agents can't answer confidently.

> **About this repo.** This is an open-source reference build of the agent patterns I use at work. The production assistant belongs to my employer, so this version was written from scratch for the public, and it contains no proprietary code, data or production metrics. All customers and articles in `src/support_agent/data/` are fictional.

## The graph

```mermaid
graph TD;
    START([start]) --> supervisor
    supervisor -.-> retrieval
    supervisor -.-> account
    supervisor -.-> draft
    supervisor -.-> human
    supervisor -.-> finish
    retrieval --> supervisor
    account --> supervisor
    draft --> supervisor
    human --> END([end])
    finish --> END
```

- **supervisor**: asks the LLM for the next step using structured outputs, then applies rules the model can't override: only allowed steps, a step budget, and escalation when the draft's confidence is below a threshold.
- **retrieval**: searches the knowledge base (Pinecone in production, an in-memory TF-IDF index offline).
- **account**: calls LangChain tools for plan, billing and order status. The customer ID comes from the session, never from the model, so one customer can't read another's account.
- **draft**: writes the reply from the gathered sources and scores its own confidence.
- **human**: pauses the graph with `interrupt()`. A support rep can approve the draft or write a new reply, minutes or days later; the checkpointer restores the exact state.
- **finish**: sends the agent's reply.

## Key ideas

| Concern | How it's handled |
| --- | --- |
| Shared state | One `SupportState` TypedDict; agents return only the keys they change; per-turn fields reset on each new message, chat history persists |
| Reliability | Structured-output routing, allowed-step validation, step budget, low-confidence escalation |
| Memory | LangGraph checkpointer keyed by `thread_id` (in memory here; SQLite/Postgres savers in production) |
| Human-in-the-loop | `interrupt()` + `Command(resume=...)`, exposed through a REST endpoint for reps |
| Testability | `RuleBasedLLM` makes routing deterministic, so every path is covered by tests without an API key |

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
uvicorn support_agent.app:app --reload        # offline mode; set OPENAI_API_KEY to use GPT-4o
```

```bash
# a policy question, answered from the knowledge base
curl -s localhost:8000/conversations/demo/messages -H 'Content-Type: application/json' \
  -d '{"text": "What is your refund policy?"}' | jq

# an order question, answered with account tools
curl -s localhost:8000/conversations/demo2/messages -H 'Content-Type: application/json' \
  -d '{"text": "Where is my order ORD-1001?", "customer_id": "cus_100"}' | jq

# an escalation, then the rep's reply
curl -s localhost:8000/conversations/demo3/messages -H 'Content-Type: application/json' \
  -d '{"text": "I want to speak to a manager"}' | jq
curl -s localhost:8000/conversations/demo3/human-reply -H 'Content-Type: application/json' \
  -d '{"action": "reply", "text": "Hi, this is Dana from support."}' | jq
```

## Use it in code

```python
from support_agent import build_graph
from support_agent.graph import run_turn, resume_with_human
from support_agent.llm import OpenAILLM

graph = build_graph(llm=OpenAILLM("gpt-4o"))
print(run_turn(graph, "thread-1", "Can I get a refund on my annual plan?"))
```

To use Pinecone, `pip install -e ".[pinecone]"` and pass `kb=PineconeKB("support-kb", embed=my_embed_fn)`.

## Tests

```bash
pytest -q
```

Covers every route (retrieval, account tools, billing, escalation), human approve and reply, multi-turn memory, a router that picks a forbidden step, and the API.

## Project layout

```
src/support_agent/
  graph.py         graph wiring, run_turn / resume_with_human
  state.py         shared state and reducers
  agents/          supervisor, workers (retrieval, account, draft), human handoff
  llm.py           OpenAI structured outputs + deterministic rule-based LLM
  knowledge.py     in-memory KB and Pinecone KB
  accounts.py      account service and LangChain tools
  app.py           FastAPI endpoints for customers and reps
```

## License

MIT
