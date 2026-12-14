"""Score every cluster: demand x intent x content gap. All maths, no AI.

demand  = how many people ask it, how much they engage, plus matching Search Console
          impressions and Google Trends interest (log-scaled, then 0-1 across clusters)
intent  = fixed weight per buying stage (closer to a purchase = higher)
gap     = 1 - how well your existing pages already cover it (best cosine match against
          your page titles and your Search Console queries that already rank on page 1)
score   = 100 x demand x intent x gap
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from .cluster import STOP

INTENT = {"Problem": 0.55, "Solution search": 0.75, "Compare": 1.0, "Buy & set up": 0.95, "Use & grow": 0.6}
MATCH = 0.30  # minimum TF-IDF cosine to count a query/page as "about" a cluster


def _cluster_docs(clusters: pd.DataFrame) -> list[str]:
    return [" ".join(qs) + " " + " ".join(t) * 2 for qs, t in zip(clusters["questions"], clusters["terms"])]


def _match_matrix(cluster_docs: list[str], other: list[str]) -> np.ndarray:
    vec = TfidfVectorizer(ngram_range=(1, 2), stop_words=STOP, sublinear_tf=True)
    vec.fit(cluster_docs + other)
    return cosine_similarity(vec.transform(cluster_docs), vec.transform(other))


def score_clusters(
    clusters: pd.DataFrame,
    gsc: pd.DataFrame | None = None,
    trends: pd.DataFrame | None = None,
    pages: pd.DataFrame | None = None,
) -> pd.DataFrame:
    c = clusters.copy()
    docs = _cluster_docs(c)

    # Search Console: impressions of queries that match the cluster.
    c["gsc_impressions"], c["gsc_queries"], c["ranking_coverage"] = 0.0, [[] for _ in range(len(c))], 0.0
    if gsc is not None and len(gsc):
        sim = _match_matrix(docs, gsc["query"].tolist())
        for i in range(len(c)):
            hit = sim[i] >= MATCH
            c.at[i, "gsc_impressions"] = float(gsc.loc[hit, "impressions"].sum())
            c.at[i, "gsc_queries"] = gsc.loc[hit].nlargest(5, "impressions")["query"].tolist()
            on_page_one = hit & (gsc["position"].to_numpy() <= 10)
            c.at[i, "ranking_coverage"] = float(sim[i][on_page_one].max()) if on_page_one.any() else 0.0

    # Google Trends: interest of related queries that match the cluster.
    c["trends_interest"] = 0.0
    if trends is not None and len(trends):
        sim = _match_matrix(docs, trends["query"].tolist())
        vals = trends["value"].clip(upper=500).to_numpy()
        c["trends_interest"] = [float(vals[sim[i] >= MATCH].sum()) for i in range(len(c))]

    # Pages you already have.
    c["page_coverage"], c["closest_page"] = 0.0, ""
    if pages is not None and len(pages):
        sim = _match_matrix(docs, pages["title"].tolist())
        best = sim.argmax(axis=1)
        c["page_coverage"] = sim.max(axis=1)
        c["closest_page"] = [pages.iloc[j]["url"] or pages.iloc[j]["title"] for j in best]

    raw = (
        np.log1p(c["size"]) * 1.0
        + np.log1p(c["engagement"]) * 0.35
        + np.log1p(c["gsc_impressions"]) * 0.5
        + np.log1p(c["trends_interest"]) * 0.3
    )
    c["demand"] = ((raw - raw.min()) / (raw.max() - raw.min())).fillna(1.0) * 0.8 + 0.2 if raw.max() > raw.min() else 1.0
    c["intent"] = c["stage"].map(INTENT).fillna(0.6)
    coverage = np.maximum(c["page_coverage"], c["ranking_coverage"])
    c["gap"] = (1 - np.clip((coverage - 0.15) / 0.5, 0, 1)).round(3)
    c["score"] = (100 * c["demand"] * c["intent"] * c["gap"]).round(1)
    return c.sort_values("score", ascending=False).reset_index(drop=True)
