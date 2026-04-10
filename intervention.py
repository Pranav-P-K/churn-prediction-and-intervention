"""
intervention.py
Rule-based intervention recommendation engine.

Given a churn probability score and key customer signals, it returns
a prioritised list of retention actions.
"""

from dataclasses import dataclass, field
from typing import List, Dict, Any


# ── Data structures ───────────────────────────────────────────────────────────

@dataclass
class Intervention:
    action: str
    category: str          # discount | outreach | education | upgrade | support
    urgency: str           # critical | high | medium | low
    rationale: str
    expected_impact: str   # short phrase
    owner: str             # CRM team label


@dataclass
class InterventionPlan:
    churn_probability: float
    risk_tier: str         # Critical | High | Medium | Low
    primary_driver: str
    interventions: List[Intervention] = field(default_factory=list)
    summary: str = ""


# ── Risk tiers ────────────────────────────────────────────────────────────────

def _risk_tier(prob: float) -> str:
    if prob >= 0.75:
        return "Critical"
    elif prob >= 0.50:
        return "High"
    elif prob >= 0.25:
        return "Medium"
    else:
        return "Low"


# ── Rule sets ─────────────────────────────────────────────────────────────────

def _interventions_for(prob: float, features: Dict[str, Any]) -> List[Intervention]:
    """
    features dict keys (all optional, defaults assumed):
        tenure          – int months
        contract        – "Month-to-month" | "One year" | "Two year"
        monthly_charges – float
        num_add_ons     – int 0-6
        has_internet    – bool
        payment_method  – str
        senior_citizen  – bool
        tech_support    – "Yes"/"No"/"No internet service"
        online_security – "Yes"/"No"/"No internet service"
        num_complaints  – int (optional synthetic feature)
    """
    actions: List[Intervention] = []
    tier = _risk_tier(prob)

    tenure          = features.get("tenure", 12)
    contract        = features.get("contract", "Month-to-month")
    monthly_charges = features.get("monthly_charges", 50.0)
    num_add_ons     = features.get("num_add_ons", 0)
    has_internet    = features.get("has_internet", True)
    tech_support    = features.get("tech_support", "No")
    online_security = features.get("online_security", "No")
    senior          = features.get("senior_citizen", False)

    # ── Rule 1: Month-to-month contract → push annual upgrade ────────────────
    if contract == "Month-to-month":
        actions.append(Intervention(
            action="Offer 15–20% discount to switch to Annual/Two-Year plan",
            category="discount",
            urgency="critical" if prob >= 0.75 else "high",
            rationale="Month-to-month customers have the lowest switching cost. Long-term contracts significantly reduce churn.",
            expected_impact="↓ churn likelihood by ~40%",
            owner="Account Management",
        ))

    # ── Rule 2: High monthly charges → personalised discount ─────────────────
    if monthly_charges > 70:
        actions.append(Intervention(
            action=f"Send personalised loyalty discount offer (10–15% off ≈ ${monthly_charges * 0.125:.0f}/mo savings)",
            category="discount",
            urgency="high" if prob >= 0.5 else "medium",
            rationale="Customer is in a high-spend bracket relative to median. Price sensitivity is a top churn driver.",
            expected_impact="↓ price-driven churn by ~25%",
            owner="Billing Team",
        ))

    # ── Rule 3: Low add-ons + has internet → feature upsell ──────────────────
    if has_internet and num_add_ons <= 1:
        actions.append(Intervention(
            action="Educate customer on underused features: Online Security, Device Protection, Tech Support (offer 1-month free trial)",
            category="education",
            urgency="medium",
            rationale="Customers using more services show 2–3× higher retention. Stickiness increases with product depth.",
            expected_impact="↑ engagement and ↓ cancellation intent",
            owner="Customer Success",
        ))

    # ── Rule 4: No tech support → proactive support outreach ─────────────────
    if tech_support == "No" and prob >= 0.4:
        actions.append(Intervention(
            action="Proactive outreach call from technical support team to assess pain points",
            category="support",
            urgency="high",
            rationale="Unresolved technical issues often go unreported. Proactive contact reduces silent churn.",
            expected_impact="↓ undetected dissatisfaction churn by ~20%",
            owner="Technical Support",
        ))

    # ── Rule 5: No online security → security upsell ─────────────────────────
    if online_security == "No" and has_internet:
        actions.append(Intervention(
            action="Offer a bundled security package (Online Security + Online Backup) at a promotional price",
            category="upgrade",
            urgency="medium",
            rationale="Security products increase perceived value and subscription lock-in.",
            expected_impact="↑ product stickiness",
            owner="Sales Team",
        ))

    # ── Rule 6: Senior citizen → simplified onboarding re-engagement ─────────
    if senior:
        actions.append(Intervention(
            action="Assign a dedicated support representative; send simplified user guide and offer in-home setup assistance",
            category="outreach",
            urgency="high" if prob >= 0.5 else "medium",
            rationale="Senior customers often underutilise services due to complexity, leading to low perceived value.",
            expected_impact="↑ satisfaction score and retention",
            owner="Customer Success",
        ))

    # ── Rule 7: Short tenure → early-life nurture ─────────────────────────────
    if tenure <= 6:
        actions.append(Intervention(
            action="Trigger early-life nurture email sequence: welcome tips, feature walkthroughs, and check-in call at day 30",
            category="education",
            urgency="medium",
            rationale="The first 6 months are the highest-risk window. Early engagement triples long-term retention.",
            expected_impact="↓ early-life churn by ~30%",
            owner="Onboarding Team",
        ))

    # ── Rule 8: High risk, no specific trigger → generic retention ───────────
    if prob >= 0.75 and len(actions) < 2:
        actions.append(Intervention(
            action="Escalate to Retention Specialist for personal outreach within 48 hours",
            category="outreach",
            urgency="critical",
            rationale="High churn probability without clear signal warrants immediate human intervention.",
            expected_impact="↓ churn conversion significantly",
            owner="Retention Team",
        ))

    # Sort by urgency
    urgency_order = {"critical": 0, "high": 1, "medium": 2, "low": 3}
    actions.sort(key=lambda a: urgency_order.get(a.urgency, 3))

    return actions[:5]  # return top 5


# ── Primary driver heuristic ──────────────────────────────────────────────────

def _primary_driver(features: Dict[str, Any]) -> str:
    contract = features.get("contract", "Month-to-month")
    charges  = features.get("monthly_charges", 50.0)
    tenure   = features.get("tenure", 12)
    add_ons  = features.get("num_add_ons", 0)

    if contract == "Month-to-month":
        return "No long-term contract commitment"
    if charges > 70:
        return "High monthly charges / price sensitivity"
    if tenure <= 6:
        return "Low tenure – early-life customer at risk"
    if add_ons <= 1:
        return "Low product engagement / few add-ons"
    return "Combined behavioural signals"


# ── Public API ────────────────────────────────────────────────────────────────

def generate_plan(churn_probability: float, features: Dict[str, Any]) -> InterventionPlan:
    """
    Generate a complete intervention plan for a customer.

    Args:
        churn_probability: float in [0, 1] from the model
        features: dict of customer signals (see _interventions_for for keys)

    Returns:
        InterventionPlan dataclass
    """
    tier   = _risk_tier(churn_probability)
    driver = _primary_driver(features)
    acts   = _interventions_for(churn_probability, features)

    tier_summaries = {
        "Critical": "⚠️  CRITICAL RISK – Immediate multi-channel intervention required. Escalate within 24 hours.",
        "High":     "🔴 HIGH RISK – Schedule personalised outreach within 72 hours. Apply discount/upgrade offer.",
        "Medium":   "🟡 MEDIUM RISK – Enrol in automated nurture campaign; monitor engagement weekly.",
        "Low":      "🟢 LOW RISK – Standard engagement touchpoints sufficient; focus on product education.",
    }

    plan = InterventionPlan(
        churn_probability=round(churn_probability, 4),
        risk_tier=tier,
        primary_driver=driver,
        interventions=acts,
        summary=tier_summaries[tier],
    )
    return plan


def plan_to_dict(plan: InterventionPlan) -> dict:
    return {
        "churn_probability": plan.churn_probability,
        "risk_tier": plan.risk_tier,
        "primary_driver": plan.primary_driver,
        "summary": plan.summary,
        "interventions": [
            {
                "action":          i.action,
                "category":        i.category,
                "urgency":         i.urgency,
                "rationale":       i.rationale,
                "expected_impact": i.expected_impact,
                "owner":           i.owner,
            }
            for i in plan.interventions
        ],
    }