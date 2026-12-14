"""One function that runs every step, used by the app, the CLI and the monthly job."""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from .brief import briefs_markdown, make_briefs
from .clean import clean_questions
from .cluster import STOP, cluster_questions
from .score import score_clusters
from .tag import tag_clusters


@dataclass
class Result:
    questions: pd.DataFrame
    clusters: pd.DataFrame
    briefs: pd.DataFrame
    log: dict = field(default_factory=dict)

    def save(self, out_dir: str | Path) -> Path:
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        self.questions.to_csv(out / "questions_clustered.csv", index=False)
        cols = ["cluster", "label", "size", "stage", "role", "demand", "intent", "gap", "score",
                "is_new", "engagement", "gsc_impressions", "trends_interest", "example", "tag_reason"]
        self.clusters[[c for c in cols if c in self.clusters]].to_csv(out / "clusters_scored.csv", index=False)
        b = self.briefs.copy()
        for col in ("outline", "faq", "evidence_urls"):
            b[col] = b[col].map(lambda v: " | ".join(v) if isinstance(v, list) else v)
        b.to_csv(out / "briefs.csv", index=False)
        (out / "briefs.md").write_text(briefs_markdown(self.briefs))
        snap = self.clusters[["cluster", "label", "terms", "questions"]].to_dict(orient="records")
        (out / "clusters_snapshot.json").write_text(json.dumps(snap, default=str))
        (out / "run_log.json").write_text(json.dumps(self.log, indent=2, default=str))
        return out


def flag_new(clusters: pd.DataFrame, previous: list[dict] | None, threshold: float = 0.35) -> pd.DataFrame:
    """A cluster is 'new' when no cluster from the previous run is about the same thing."""
    c = clusters.copy()
    if not previous:
        c["is_new"] = False
        return c
    now = [" ".join(q) for q in c["questions"]]
    before = [" ".join(p["questions"]) for p in previous]
    vec = TfidfVectorizer(stop_words=STOP, ngram_range=(1, 2)).fit(now + before)
    sim = cosine_similarity(vec.transform(now), vec.transform(before))
    c["is_new"] = sim.max(axis=1) < threshold
    return c


def run(
    questions: pd.DataFrame,
    gsc: pd.DataFrame | None = None,
    trends: pd.DataFrame | None = None,
    pages: pd.DataFrame | None = None,
    previous: list[dict] | None = None,
    only_questions: bool = True,
    target_size: int = 8,
    top_n: int = 10,
    use_claude: bool | None = None,
) -> Result:
    cleaned = clean_questions(questions, only_questions=only_questions)
    if len(cleaned) < 4:
        raise ValueError(f"Only {len(cleaned)} usable questions after cleaning; add more data.")
    qdf, clusters, embed_method = cluster_questions(cleaned, target_size=target_size)
    clusters, tag_method = tag_clusters(clusters, use_claude=use_claude)
    scored = score_clusters(clusters, gsc=gsc, trends=trends, pages=pages)
    scored = flag_new(scored, previous)
    briefs, brief_method = make_briefs(scored, top_n=top_n, use_claude=use_claude)
    qdf = qdf.merge(scored[["cluster", "label", "stage", "role", "score"]], on="cluster", how="left")
    qdf["label"] = qdf["label"].fillna("Unclustered (fits no group well)")
    log = {
        **cleaned.attrs.get("log", {}),
        "clusters": len(scored),
        "unclustered": int((qdf["cluster"] < 0).sum()),
        "new_clusters": int(scored["is_new"].sum()),
        "embedding": embed_method,
        "tagging": tag_method,
        "briefs": brief_method,
        "inputs": {
            "search_console_queries": 0 if gsc is None else len(gsc),
            "trends_queries": 0 if trends is None else len(trends),
            "existing_pages": 0 if pages is None else len(pages),
        },
    }
    return Result(questions=qdf, clusters=scored, briefs=briefs, log=log)
