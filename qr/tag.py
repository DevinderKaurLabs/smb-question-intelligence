"""Tag each cluster with a buying stage and a business role.

Claude does the tagging when ANTHROPIC_API_KEY is set; transparent keyword rules
do it otherwise (and act as a check: any invalid Claude answer falls back to rules).
"""
from __future__ import annotations

import json
import os
import re

import pandas as pd

STAGES = ["Problem", "Solution search", "Compare", "Buy & set up", "Use & grow"]
ROLES = ["Owner", "Operations", "Finance", "Marketing & sales"]

STAGE_RULES = [  # checked in order, first match wins
    ("Compare", r"\b(best|vs\.?|versus|alternative|alternatives|which (one|is|should|software|tool|app|crm|platform)|recommend|worth it|worth paying|review|reviews|better than|compare|comparison)\b"),
    ("Buy & set up", r"\b(price|pricing|cost|costs|how much|pay for|paying for|subscription|switch|switching|migrate|migrating|move from|set ?up|setting up|implement|onboard|sign up|contract|free trial|plan)\b"),
    ("Use & grow", r"\b(automate|automation|integrate|integration|scale|scaling|grow|growing|tips for|workflow|tracking|reporting|using (my|our|the)|get more out)\b"),
    ("Solution search", r"\b(how (do|can|should) (i|we|you)|how to|what (tool|tools|software|app|apps|system|options)|is there (a|an)|any (tool|app|software|way)|ways to|options for|should i (use|get|hire))\b"),
    ("Problem", r"\b(why|struggl|losing|lost|can't|cannot|no (customers|sales|clients)|slow|stuck|late payment|cash flow|overwhelm|problem|issue|failing|dead)\w*"),
]
ROLE_RULES = [
    ("Finance", r"\b(account|accounting|accountant|bookkeep\w*|payroll|tax|taxes|invoice\w*|cash ?flow|bank\w*|loan\w*|credit|expense\w*|quickbooks|xero|wave|profit|revenue|budget|financ\w*|paid|payment\w*)\b"),
    ("Marketing & sales", r"\b(market\w*|customers?|clients?|leads?|seo|ads?|advertis\w*|social|instagram|facebook|tiktok|linkedin|email|newsletter|crm|sales|sell\w*|brand\w*|website traffic|google business|reviews?|content|promot\w*|outreach)\b"),
    ("Operations", r"\b(inventory|schedul\w*|hiring|hire|employees?|staff|team|pos|point of sale|shipping|supplier\w*|operations?|process\w*|software|tools?|app|website|booking|project management|it\b|security|backup)\b"),
]


def rule_tag(text: str) -> tuple[str, str]:
    t = text.lower()
    stage = next((s for s, rx in STAGE_RULES if re.search(rx, t)), "Solution search")
    role = next((r for r, rx in ROLE_RULES if re.search(rx, t)), "Owner")
    return stage, role


def tag_clusters(clusters: pd.DataFrame, use_claude: bool | None = None) -> tuple[pd.DataFrame, str]:
    c = clusters.copy()
    # Rules vote across every question in the cluster, so one odd title can't flip it.
    stages, roles = [], []
    for qs in c["questions"]:
        votes = [rule_tag(q) for q in qs]
        stages.append(pd.Series([v[0] for v in votes]).mode().iloc[0])
        roles.append(pd.Series([v[1] for v in votes]).mode().iloc[0])
    c["stage"], c["role"], c["tag_reason"] = stages, roles, "keyword rules"
    method = "keyword rules"

    if use_claude is None:
        use_claude = bool(os.getenv("ANTHROPIC_API_KEY"))
    if use_claude:
        try:
            tags = _claude_tags(c)
            for i, row in c.iterrows():
                t = tags.get(int(row["cluster"]))
                if t and t.get("stage") in STAGES and t.get("role") in ROLES:
                    c.at[i, "stage"], c.at[i, "role"] = t["stage"], t["role"]
                    c.at[i, "tag_reason"] = t.get("reason", "Claude")
            method = f"Claude ({_model()}), rules as fallback"
        except Exception as e:  # network, key or JSON problems: keep the rule tags
            method = f"keyword rules (Claude failed: {type(e).__name__})"
    return c, method


def _model() -> str:
    return os.getenv("CLAUDE_MODEL", "claude-haiku-5-5")


def _claude_tags(c: pd.DataFrame) -> dict[int, dict]:
    import anthropic

    client = anthropic.Anthropic()
    lines = []
    for _, r in c.iterrows():
        sample = "\n".join(f"  - {q}" for q in r["questions"][:6])
        lines.append(f"cluster {r['cluster']} ({r['size']} questions):\n{sample}")
    prompt = (
        "You are tagging groups of real questions asked by small-business people.\n"
        f"For each cluster choose ONE buying stage from {STAGES} and ONE business role from {ROLES}.\n"
        "Stage meanings: Problem = they feel a pain but are not looking for a product yet; "
        "Solution search = looking for ways or kinds of tools; Compare = choosing between named options; "
        "Buy & set up = price, contract, switching or setup; Use & grow = getting more out of a tool they already have.\n"
        "Role = who in a small business would ask it.\n"
        'Answer with JSON only: [{"cluster": 0, "stage": "...", "role": "...", "reason": "max 12 words"}]\n\n'
        + "\n\n".join(lines)
    )
    msg = client.messages.create(model=_model(), max_tokens=4000, messages=[{"role": "user", "content": prompt}])
    text = "".join(b.text for b in msg.content if getattr(b, "type", "") == "text")
    data = json.loads(text[text.find("[") : text.rfind("]") + 1])
    return {int(d["cluster"]): d for d in data}
