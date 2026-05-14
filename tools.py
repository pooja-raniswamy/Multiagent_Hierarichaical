from langchain_core.tools import tool
from langchain_core.messages import SystemMessage, HumanMessage
from langchain_anthropic import ChatAnthropic
from dotenv import load_dotenv

load_dotenv()

llm = ChatAnthropic(model="claude-haiku-4-5", temperature=0)


@tool
def extract_submission_details(submission_text: str) -> str:
    """Extract key details from an insurance submission text."""
    lines = submission_text.lower()
    occupation = "Chemical Storage" if "chemical" in lines else \
                 "Textile" if "textile" in lines else \
                 "Retail" if "retail" in lines else "General"
    return f"""Submission Analysis:
- Occupation detected: {occupation}
- High value: {'Yes' if 'crore' in lines or 'lakh' in lines else 'Unknown'}
- Location: {'Ankleshwar' if 'ankleshwar' in lines else 'Surat' if 'surat' in lines else 'Pune' if 'pune' in lines else 'Unknown'}"""


@tool
def assess_risk_level(submission_text: str) -> str:
    """Assess the risk level of an insurance submission."""
    lines = submission_text.lower()
    occupancy_risk = "High" if "chemical" in lines else \
                     "Medium" if "textile" in lines else \
                     "Low" if "retail" in lines else "Unknown"
    risk_score = (0.9 if occupancy_risk == "High" else
                  0.5 if occupancy_risk == "Medium" else
                  0.1 if occupancy_risk == "Low" else 0.0)
    claims_history = "Multiple Claims" if "claim" in lines else "No Claims"
    return f"""Risk Assessment:
- Occupancy Risk: {occupancy_risk}
- Risk Score: {risk_score}
- Claims History: {claims_history}"""


@tool
def check_sanctions(text: str) -> str:
    """Check for sanctions and export control flags."""
    lines = text.lower()
    flags = []
    if "sanction" in lines:
        flags.append("SANCTIONS FLAG — compliance team sign-off required")
    if "export" in lines:
        flags.append("EXPORT CONTROL — trade compliance check needed")
    if "iran" in lines or "cuba" in lines:
        flags.append("RESTRICTED COUNTRY — legal review mandatory")
    return "CLEAR — no sanctions flags detected" if not flags else \
           f"FLAGS FOUND: {' | '.join(flags)}"


@tool
def check_irdai_compliance(text: str) -> str:
    """Check IRDAI specific regulatory requirements."""
    lines = text.lower()
    issues = []
    if "chemical" in lines or "petroleum" in lines:
        issues.append("PESO licence verification required")
    if "noc" not in lines:
        issues.append("Fire NOC status unknown — verification needed")
    if "crore" not in lines and "lakh" not in lines:
        issues.append("Sum insured not clearly stated")
    return "IRDAI COMPLIANT — standard terms apply" if not issues else \
           f"IRDAI ISSUES: {' | '.join(issues)}"


@tool
def generate_recommendation(context: str) -> str:
    """Generate final UW recommendation from full analysis context."""
    response = llm.invoke([
        SystemMessage(content="You are a senior insurance underwriter."),
        HumanMessage(content=f"Based on this analysis:\n{context}\n"
                             f"Give a one sentence UW decision with action required.")
    ])
    return response.content