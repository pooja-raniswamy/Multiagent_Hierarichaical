# Multi-Agent Underwriting — Hierarchical Pattern

A LangGraph-based multi-agent system for insurance underwriting (UW) triage using a **hierarchical pattern**. A top-level supervisor launches two independent teams in parallel via the LangGraph `Send` API, then generates a consolidated final decision.

## Architecture

```
START → Top Supervisor
           ├── Analysis Team (parallel)
           │     Analysis Supervisor → Doc Analyst → Risk Assessor
           └── Compliance Team (parallel)
                 Compliance Supervisor → IRDAI Checker → Sanctions Agent
        → Generate Final Decision → END
```

### Teams

| Team | Supervisor | Agents |
|---|---|---|
| Analysis | `analysis_supervisor` | `doc_analyst`, `risk_assessor` |
| Compliance | `compliance_supervisor` | `irdai_checker`, `sanctions_agent` |

Both teams run **simultaneously** using LangGraph's `Send` API (fan-out). After both complete, a `recommendation_agent` synthesizes a final UW decision. All agents use `claude-haiku-4-5`.

## Setup

```bash
pip install -r requirements.txt
```

Create a `.env` file:
```
ANTHROPIC_API_KEY=your_key
LANGCHAIN_API_KEY=your_key          # optional, for LangSmith tracing
LANGCHAIN_TRACING_V2=true
LANGCHAIN_PROJECT=langgraph-hierachy
```

## Run

```bash
python main.py
```

The system processes a sample UW submission (chemical storage facility, Ankleshwar GIDC, Rs 8 crore, PESO licence pending) across both teams in parallel, then prints all agent outputs and a comparison table.

## Files

| File | Purpose |
|---|---|
| `main.py` | Entry point and architecture comparison table |
| `supervisor.py` | Top supervisor, team subgraphs, fan-out logic |
| `agents.py` | ReAct agent definitions (5 agents) |
| `tools.py` | Underwriting domain tools |

## Architecture Comparison

| Pattern | Messages | Tokens | Cost | Latency |
|---|---|---|---|---|
| Supervisor | 4 | 8,958 | $0.0167 | 21.87s |
| Swarm | 12 | 6,353 | $0.0094 | 10.03s |
| **Hierarchical** | — | — | — | — |

Hierarchical uses parallel teams — best suited for enterprise workloads where analysis and compliance pipelines are independent.

## Related Projects

- [Multiagent](../Multiagent) — central supervisor pattern (audit trail, sequential)
- [Multiagent_Swarm](../Multiagent_Swarm) — peer-to-peer handoff pattern (fastest, cheapest)
