"""Turn the top clusters into content briefs.

With ANTHROPIC_API_KEY set, Claude writes the target question, short answer and outline
from the real questions in the cluster. Without it, a structured template brief is made
and the parts that need a writer are marked [WRITE].
"""
from __future__ import annotations

import json
import os

import pandas as pd

PAGE_TYPE = {
    "Problem": "Explainer guide",
    "Solution search": "How-to guide or checklist",
    "Compare": "Comparison page (X vs Y, or best options for a use case)",
    "Buy & set up": "Pricing explainer or switching / setup guide",
    "Use & grow": "Tutorial with a template",
}
PROOF = {
    "Problem": "A real example or small dataset showing the cost of the problem",
    "Solution search": "Step-by-step screenshots from actually doing it",
    "Compare": "Hands-on test of each option, a dated pricing table, who each one suits",
    "Buy & set up": "Current prices with the date checked, real setup time, a migration checklist",
    "Use & grow": "Before/after numbers from your own use, the template itself",
}


def template_brief(row: pd.Series) -> dict:
    q = row["example"].rstrip("?.! ") + "?"
    return {
        "target_question": q,
        "short_answer": "[WRITE: a 2-3 sentence answer that stands on its own]",
        "outline": [
            "The situation in the reader's words",
            "The answer in short",
            "Step by step / the options compared",
            "What it costs and how long it takes",
            "FAQ from the other questions in this cluster",
        ],
        "faq": row["questions"][1:4],
        "proof_needed": PROOF.get(row["stage"], PROOF["Solution search"]),
        "page_type": PAGE_TYPE.get(row["stage"], PAGE_TYPE["Solution search"]),
        "written_by": "template",
    }


def make_briefs(scored: pd.DataFrame, top_n: int = 10, use_claude: bool | None = None) -> tuple[pd.DataFrame, str]:
    top = scored.head(top_n).copy()
    briefs = [template_brief(r) for _, r in top.iterrows()]
    method = "template"
    if use_claude is None:
        use_claude = bool(os.getenv("ANTHROPIC_API_KEY"))
    if use_claude:
        try:
            ai = _claude_briefs(top)
            for i, (_, r) in enumerate(top.iterrows()):
                b = ai.get(int(r["cluster"]))
                if b:
                    briefs[i].update({k: v for k, v in b.items() if k in briefs[i] and v})
                    briefs[i]["written_by"] = "Claude"
            method = f"Claude ({os.getenv('CLAUDE_MODEL', 'claude-haiku-5-5')}), template as fallback"
        except Exception as e:
            method = f"template (Claude failed: {type(e).__name__})"

    out = []
    for (_, r), b in zip(top.iterrows(), briefs):
        out.append(
            {
                "rank": len(out) + 1,
                "cluster": int(r["cluster"]),
                "topic": r["label"],
                "score": r["score"],
                "stage": r["stage"],
                "role": r["role"],
                "questions_in_cluster": int(r["size"]),
                **b,
                "keywords": ", ".join(r["terms"] + list(r.get("gsc_queries", []) or [])[:3]),
                "evidence_urls": r["urls"],
                "status": "To review",
            }
        )
    return pd.DataFrame(out), method


def _claude_briefs(top: pd.DataFrame) -> dict[int, dict]:
    import anthropic

    client = anthropic.Anthropic()
    blocks = []
    for _, r in top.iterrows():
        qs = "\n".join(f"  - {q}" for q in r["questions"][:10])
        blocks.append(f"cluster {r['cluster']} | stage: {r['stage']} | role: {r['role']}\n{qs}")
    prompt = (
        "You write content briefs for a small-business audience from REAL questions people asked.\n"
        "For each cluster return: target_question (one search-friendly question in the askers' words), "
        "short_answer (2-3 plain sentences that answer it on their own; no invented statistics), "
        "outline (4-6 section headings), faq (3 questions taken from the list), "
        "proof_needed (what evidence the page must show to be trusted), page_type.\n"
        'Answer with JSON only: [{"cluster": 0, "target_question": "...", "short_answer": "...", '
        '"outline": ["..."], "faq": ["..."], "proof_needed": "...", "page_type": "..."}]\n\n'
        + "\n\n".join(blocks)
    )
    msg = client.messages.create(
        model=os.getenv("CLAUDE_MODEL", "claude-haiku-5-5"), max_tokens=8000,
        messages=[{"role": "user", "content": prompt}],
    )
    text = "".join(b.text for b in msg.content if getattr(b, "type", "") == "text")
    data = json.loads(text[text.find("[") : text.rfind("]") + 1])
    return {int(d["cluster"]): d for d in data}


def briefs_markdown(briefs: pd.DataFrame) -> str:
    lines = ["# Content briefs\n"]
    for _, b in briefs.iterrows():
        lines += [
            f"## {b['rank']}. {b['target_question']}",
            f"**Score:** {b['score']} · **Stage:** {b['stage']} · **Role:** {b['role']} · "
            f"**Page type:** {b['page_type']} · **Questions in cluster:** {b['questions_in_cluster']}",
            "",
            f"**Short answer:** {b['short_answer']}",
            "",
            "**Outline:**",
            *[f"{i}. {s}" for i, s in enumerate(b["outline"], 1)],
            "",
            "**FAQ:**",
            *[f"- {q}" for q in b["faq"]],
            "",
            f"**Proof needed:** {b['proof_needed']}",
            f"**Keywords:** {b['keywords']}",
            "**Evidence:** " + (" · ".join(b["evidence_urls"]) if b["evidence_urls"] else "see cluster questions"),
            "",
        ]
    return "\n".join(lines)
