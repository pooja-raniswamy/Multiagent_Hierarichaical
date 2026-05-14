from langchain_anthropic import ChatAnthropic
from langgraph.prebuilt import create_react_agent
from tools import (
    extract_submission_details,
    assess_risk_level,
    check_sanctions,
    check_irdai_compliance,
    generate_recommendation
)
from dotenv import load_dotenv

load_dotenv()

llm = ChatAnthropic(model="claude-haiku-4-5", temperature=0)

# ── ANALYSIS TEAM AGENTS ──────────────────────────────────────
# These sit under the UW Analysis Supervisor

doc_analyst_agent = create_react_agent(
    llm,
    tools=[extract_submission_details],
    prompt="You are a document analyst for insurance underwriting. "
           "Use extract_submission_details to extract key details. "
           "Report occupation, location, sum insured clearly."
)

risk_assessor_agent = create_react_agent(
    llm,
    tools=[assess_risk_level],
    prompt="You are a risk assessor for insurance underwriting. "
           "Use assess_risk_level to score the submission. "
           "Report occupancy risk, risk score, claims history clearly."
)

# ── COMPLIANCE TEAM AGENTS ────────────────────────────────────
# These sit under the Compliance Supervisor

irdai_checker_agent = create_react_agent(
    llm,
    tools=[check_irdai_compliance],
    prompt="You are an IRDAI compliance specialist. "
           "Use check_irdai_compliance to check regulatory requirements. "
           "Report all IRDAI issues clearly."
)

sanctions_agent = create_react_agent(
    llm,
    tools=[check_sanctions],
    prompt="You are a sanctions and export control specialist. "
           "Use check_sanctions to check for any flags. "
           "Report sanctions status clearly."
)

# ── FINAL RECOMMENDATION AGENT ────────────────────────────────
# Used by top supervisor to generate final decision

recommendation_agent = create_react_agent(
    llm,
    tools=[generate_recommendation],
    prompt="You are a senior underwriter making the final decision. "
           "Use generate_recommendation with the full analysis context. "
           "Synthesise all findings into one clear UW decision."
)