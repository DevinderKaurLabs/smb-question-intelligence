"""Clean, filter and de-duplicate questions. Pure code, no AI."""
from __future__ import annotations

import re

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

QUESTION_START = re.compile(
    r"^(how|what|which|why|when|where|who|is|are|can|could|should|would|will|do|does|did|"
    r"any|anyone|has|have|best|recommend|looking for|need|help|advice|thoughts|worth|"
    r"vs\b|alternatives?)\b",
    re.I,
)
ASK_PHRASES = re.compile(
    r"(\?|recommendation|recommend|looking for|need help|need advice|advice on|suggestions|"
    r"which one|worth it|alternatives? to|vs\.?\s|versus|how do i|how do you|how to|anyone use|"
    r"what do you use|should i)",
    re.I,
)


def normalise(text: str) -> str:
    text = re.sub(r"https?://\S+", " ", str(text))
    text = re.sub(r"\[[^\]]*\]|\([^)]*\)", " ", text)  # [tags] and (asides)
    text = re.sub(r"[^\w\s?'&$%+-]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def is_question(text: str) -> bool:
    t = text.strip()
    return bool(t.endswith("?") or QUESTION_START.match(t) or ASK_PHRASES.search(t))


def clean_questions(df: pd.DataFrame, only_questions: bool = True, near_dup: float = 0.9) -> pd.DataFrame:
    """Returns the cleaned questions plus a log of what was removed and why."""
    log = {"loaded": len(df)}
    d = df.copy()
    d["clean"] = d["text"].map(normalise)
    d = d[d["clean"].str.split().str.len().between(3, 40)]
    log["after_length_filter"] = len(d)

    d["is_question"] = d["clean"].map(is_question)
    if only_questions:
        d = d[d["is_question"]]
    log["after_question_filter"] = len(d)

    d["key"] = d["clean"].str.lower().str.replace(r"[^a-z0-9 ]", "", regex=True)
    d = d.sort_values("engagement", ascending=False).drop_duplicates("key")
    log["after_exact_dedup"] = len(d)

    if len(d) > 2:
        vec = TfidfVectorizer(ngram_range=(1, 2), min_df=1, stop_words="english")
        X = vec.fit_transform(d["clean"])
        sim = cosine_similarity(X)
        np.fill_diagonal(sim, 0)
        keep, dropped = [], set()
        for i in range(len(d)):  # sorted by engagement, so the stronger copy is kept
            if i in dropped:
                continue
            keep.append(i)
            dropped.update(np.where(sim[i] >= near_dup)[0].tolist())
        d = d.iloc[keep]
    log["after_near_dedup"] = len(d)
    d = d.drop(columns=["key"]).reset_index(drop=True)
    d.attrs["log"] = log
    return d
