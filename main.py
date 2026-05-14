import time
from dotenv import load_dotenv
from langchain_core.messages import HumanMessage
from langgraph.checkpoint.memory import MemorySaver
from langsmith import Client
from supervisor import build_hierarchical_graph

load_dotenv()


# ── LANGSMITH HELPER ──────────────────────────────────────────
def get_last_run_stats(project_name: str):
    try:
        client = Client()
        time.sleep(3)
        runs = list(client.list_runs(
            project_name=project_name,
            limit=1,
            is_root=True
        ))
        if not runs:
            print("  No runs found in LangSmith")
            return
        run = runs[0]
        latency = (run.end_time - run.start_time).total_seconds() \
                  if run.end_time and run.start_time else None
        print(f"\n  LANGSMITH TRACE")
        print(f"  {'─'*40}")
        print(f"  Total tokens:  {run.total_tokens or 'N/A'}")
        print(f"  Total cost:    ${run.total_cost:.4f}" if run.total_cost else "  Total cost:    N/A")
        print(f"  Latency:       {latency:.2f}s" if latency else "  Latency:       N/A")
        print(f"  Trace URL:     https://smith.langchain.com/runs/{run.id}")
    except Exception as e:
        print(f"  LangSmith error: {e}")


# ── BUILD AND RUN ─────────────────────────────────────────────
if __name__ == "__main__":
    print("\n" + "="*55)
    print("HIERARCHICAL MULTI-AGENT — UW TRIAGE")
    print("Two teams running in parallel")
    print("  Team 1: Analysis Supervisor → [Doc + Risk]")
    print("  Team 2: Compliance Supervisor → [IRDAI + Sanctions]")
    print("="*55)

    graph = build_hierarchical_graph(checkpointer=MemorySaver())

    submission = (
        "Chemical storage facility in Ankleshwar GIDC. "
        "Petroleum derivatives stored in underground tanks. "
        "Sum insured Rs 8 crore. PESO licence pending renewal. "
        "15 years in business. No sanctions history."
    )

    try:
        result = graph.invoke({
            "messages": [HumanMessage(content=f"Analyse this UW submission:\n{submission}")],
            "submission_text": submission,
            "analysis_complete": False,
            "compliance_complete": False,
            "final_decision": "",
            "step_count": 0
        }, {"configurable": {"thread_id": "hierarchical-001"}})

        print("\n" + "="*55)
        print("RESULTS")
        print("="*55)
        print(f"Total messages: {len(result['messages'])}")
        print(f"Final decision: {result.get('final_decision', 'N/A')[:150]}")
        print()
        print("All agent outputs:")
        for msg in result["messages"]:
            name = getattr(msg, "name", None)
            if name:
                content = msg.content
                if isinstance(content, list):
                    text_parts = [c["text"] for c in content
                                  if isinstance(c, dict) and c.get("type") == "text"]
                    content = " ".join(text_parts)
                if content:
                    print(f"  [{name.upper()}]: {content[:120]}")

        # Pull LangSmith stats
        get_last_run_stats("langgraph-hierachy")

    except Exception as e:
        import traceback
        print(f"\nERROR: {e}")
        traceback.print_exc()

    # ── FINAL COMPARISON TABLE ─────────────────────────────────
    print("\n" + "="*60)
    print("  MULTI-AGENT ARCHITECTURE COMPARISON")
    print("  Same submission. Same agents. Different wiring.")
    print("="*60)
    print(f"  {'Pattern':<15} {'Messages':<10} {'Tokens':<10} {'Cost':<12} {'Latency'}")
    print(f"  {'-'*58}")
    print(f"  {'Supervisor':<15} {'4':<10} {'8,958':<10} {'$0.0167':<12} {'21.87s'}")
    print(f"  {'Swarm':<15} {'12':<10} {'6,353':<10} {'$0.0094':<12} {'10.03s'}")
    print(f"  {'Hierarchical':<15} {'?':<10} {'?':<10} {'?':<12} {'?'}")
    print(f"  {'-'*58}")
    print(f"\n  Fill in Hierarchical numbers from LangSmith above.")
    print(f"\n  Supervisor:    central control, audit trail, slower")
    print(f"  Swarm:         peer-to-peer, cheaper, faster")
    print(f"  Hierarchical:  parallel teams, scales to enterprise")