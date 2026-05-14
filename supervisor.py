from typing import Literal
from pydantic import BaseModel
from langchain_anthropic import ChatAnthropic
from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.graph import MessagesState, StateGraph, START, END
from langgraph.types import Command, Send
from langgraph.checkpoint.memory import MemorySaver
from agents import (
    doc_analyst_agent,
    risk_assessor_agent,
    irdai_checker_agent,
    sanctions_agent,
    recommendation_agent
)
from dotenv import load_dotenv

load_dotenv()

llm = ChatAnthropic(model="claude-haiku-4-5", temperature=0)


# ══════════════════════════════════════════════════════════════
# LEVEL 2 — UW ANALYSIS SUBGRAPH
# Supervisor → [Doc Analyst, Risk Assessor]
# ══════════════════════════════════════════════════════════════

class AnalysisState(MessagesState):
    doc_complete: bool
    risk_complete: bool
    step_count: int


def analysis_supervisor(state: AnalysisState) -> Command:
    if state.get("step_count", 0) >= 6:
        return Command(goto=END)
    if not state.get("doc_complete"):
        print("    [Analysis Supervisor] → doc_analyst")
        return Command(
            update={"step_count": state.get("step_count", 0) + 1},
            goto="doc_analyst"
        )
    if not state.get("risk_complete"):
        print("    [Analysis Supervisor] → risk_assessor")
        return Command(
            update={"step_count": state.get("step_count", 0) + 1},
            goto="risk_assessor"
        )
    print("    [Analysis Supervisor] → analysis complete")
    return Command(goto=END)


def doc_analyst_node(state: AnalysisState) -> Command:
    result = doc_analyst_agent.invoke({"messages": state["messages"]})
    last = result["messages"][-1]
    print(f"      [Doc Analyst] {last.content[:60]}...")
    return Command(
        update={
            "messages": [HumanMessage(content=last.content, name="doc_analyst")],
            "doc_complete": True,
        },
        goto="analysis_supervisor"
    )


def risk_assessor_node(state: AnalysisState) -> Command:
    result = risk_assessor_agent.invoke({"messages": state["messages"]})
    last = result["messages"][-1]
    print(f"      [Risk Assessor] {last.content[:60]}...")
    return Command(
        update={
            "messages": [HumanMessage(content=last.content, name="risk_assessor")],
            "risk_complete": True,
        },
        goto="analysis_supervisor"
    )


analysis_subgraph = (
    StateGraph(AnalysisState)
    .add_node("analysis_supervisor", analysis_supervisor)
    .add_node("doc_analyst", doc_analyst_node)
    .add_node("risk_assessor", risk_assessor_node)
    .add_edge(START, "analysis_supervisor")
    .compile()
)


# ══════════════════════════════════════════════════════════════
# LEVEL 2 — COMPLIANCE SUBGRAPH
# Supervisor → [IRDAI Checker, Sanctions Agent]
# ══════════════════════════════════════════════════════════════

class ComplianceTeamState(MessagesState):
    irdai_complete: bool
    sanctions_complete: bool
    step_count: int


def compliance_supervisor(state: ComplianceTeamState) -> Command:
    if state.get("step_count", 0) >= 6:
        return Command(goto=END)
    if not state.get("irdai_complete"):
        print("    [Compliance Supervisor] → irdai_checker")
        return Command(
            update={"step_count": state.get("step_count", 0) + 1},
            goto="irdai_checker"
        )
    if not state.get("sanctions_complete"):
        print("    [Compliance Supervisor] → sanctions_agent")
        return Command(
            update={"step_count": state.get("step_count", 0) + 1},
            goto="sanctions_agent"
        )
    print("    [Compliance Supervisor] → compliance complete")
    return Command(goto=END)


def irdai_checker_node(state: ComplianceTeamState) -> Command:
    result = irdai_checker_agent.invoke({"messages": state["messages"]})
    last = result["messages"][-1]
    print(f"      [IRDAI Checker] {last.content[:60]}...")
    return Command(
        update={
            "messages": [HumanMessage(content=last.content, name="irdai_checker")],
            "irdai_complete": True,
        },
        goto="compliance_supervisor"
    )


def sanctions_node(state: ComplianceTeamState) -> Command:
    result = sanctions_agent.invoke({"messages": state["messages"]})
    last = result["messages"][-1]
    print(f"      [Sanctions Agent] {last.content[:60]}...")
    return Command(
        update={
            "messages": [HumanMessage(content=last.content, name="sanctions_agent")],
            "sanctions_complete": True,
        },
        goto="compliance_supervisor"
    )


compliance_subgraph = (
    StateGraph(ComplianceTeamState)
    .add_node("compliance_supervisor", compliance_supervisor)
    .add_node("irdai_checker", irdai_checker_node)
    .add_node("sanctions_agent", sanctions_node)
    .add_edge(START, "compliance_supervisor")
    .compile()
)


# ══════════════════════════════════════════════════════════════
# LEVEL 1 — TOP SUPERVISOR
# Routes to both subgraphs in parallel via Send API
# Then generates final recommendation
# ══════════════════════════════════════════════════════════════

class TopState(MessagesState):
    submission_text: str
    analysis_complete: bool
    compliance_complete: bool
    final_decision: str
    step_count: int


def top_supervisor(state: TopState) -> Command:
    """Top level supervisor — routes to both teams in parallel."""
    if state.get("step_count", 0) >= 10:
        return Command(goto=END)

    if not state.get("analysis_complete") and not state.get("compliance_complete"):
        print("\n  [Top Supervisor] → launching both teams in parallel")
        return Command(
            update={"step_count": state.get("step_count", 0) + 1},
            goto="fan_out"
        )

    if state.get("analysis_complete") and state.get("compliance_complete"):
        print("\n  [Top Supervisor] → both teams done → generating final decision")
        return Command(
            update={"step_count": state.get("step_count", 0) + 1},
            goto="generate_final"
        )

    return Command(goto=END)


def fan_out_teams(state: TopState) -> list:
    """Send API — launches both subgraphs simultaneously."""
    return [
        Send("run_analysis_team", {"messages": state["messages"], "submission_text": state["submission_text"]}),
        Send("run_compliance_team", {"messages": state["messages"], "submission_text": state["submission_text"]})
    ]


def run_analysis_team(state: dict) -> dict:
    """Wrapper node — invokes analysis subgraph."""
    print("\n  [Analysis Team] Starting...")
    result = analysis_subgraph.invoke({
        "messages": state["messages"],
        "doc_complete": False,
        "risk_complete": False,
        "step_count": 0
    })
    last_messages = [m for m in result["messages"] if hasattr(m, "name") and m.name]
    return {
        "messages": last_messages,
        "analysis_complete": True
    }


def run_compliance_team(state: dict) -> dict:
    """Wrapper node — invokes compliance subgraph."""
    print("\n  [Compliance Team] Starting...")
    result = compliance_subgraph.invoke({
        "messages": state["messages"],
        "irdai_complete": False,
        "sanctions_complete": False,
        "step_count": 0
    })
    last_messages = [m for m in result["messages"] if hasattr(m, "name") and m.name]
    return {
        "messages": last_messages,
        "compliance_complete": True
    }


def generate_final(state: TopState) -> dict:
    """Generate final UW decision from all team results."""
    context = "\n".join([
        f"[{getattr(m, 'name', 'unknown').upper()}]: {m.content}"
        for m in state["messages"]
        if hasattr(m, "name") and m.name
    ])
    result = recommendation_agent.invoke({
        "messages": [HumanMessage(content=f"Full analysis:\n{context}\nGive final UW decision.")]
    })
    decision = result["messages"][-1].content
    print(f"\n  [Final Decision] {decision[:100]}...")
    return {
        "final_decision": decision,
        "messages": [HumanMessage(content=decision, name="final_decision")]
    }


def route_after_fanout(state: TopState) -> str:
    if state.get("analysis_complete") and state.get("compliance_complete"):
        return "top_supervisor"
    return "top_supervisor"


# ── BUILD TOP GRAPH ───────────────────────────────────────────
from typing import Annotated
import operator

class HierarchicalState(MessagesState):
    submission_text: str
    analysis_complete: bool
    compliance_complete: bool
    final_decision: str
    step_count: int


def build_hierarchical_graph(checkpointer=None):
    graph = (
        StateGraph(HierarchicalState)
        .add_node("top_supervisor", top_supervisor)
        .add_node("run_analysis_team", run_analysis_team)
        .add_node("run_compliance_team", run_compliance_team)
        .add_node("generate_final", generate_final)
        .add_edge(START, "top_supervisor")
        .add_node("fan_out", lambda s: s)
        .add_conditional_edges("fan_out", fan_out_teams)
        .add_edge("run_analysis_team", "top_supervisor")
        .add_edge("run_compliance_team", "top_supervisor")
        .add_edge("generate_final", END)
        .compile(checkpointer=checkpointer)
    )
    return graph