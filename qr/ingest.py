"""Load the three inputs: real questions, Search Console queries, Google Trends queries.

Every loader returns a plain DataFrame with fixed column names, so the rest of the
pipeline never has to care where the data came from.
"""
from __future__ import annotations

import csv
import io
import json
import re
from pathlib import Path

import pandas as pd

QUESTION_COLS = ["text", "source", "url", "engagement", "created"]


def _read_any(src) -> pd.DataFrame:
    """Read CSV, JSON (list or {items}) or JSONL from a path, bytes or file-like object."""
    if isinstance(src, (str, Path)):
        name = str(src).lower()
        raw = Path(src).read_bytes()
    else:
        name = getattr(src, "name", "").lower()
        raw = src.read() if hasattr(src, "read") else bytes(src)
    text = raw.decode("utf-8-sig", errors="replace")
    stripped = text.lstrip()
    if name.endswith(".json") or stripped.startswith("[") or stripped.startswith("{"):
        try:
            data = json.loads(text)
            if isinstance(data, dict):
                data = data.get("items", data.get("data", [data]))
            return pd.json_normalize(data)
        except json.JSONDecodeError:
            rows = [json.loads(line) for line in text.splitlines() if line.strip()]
            return pd.json_normalize(rows)
    return pd.read_csv(io.StringIO(text))


def _first(df: pd.DataFrame, names: list[str]):
    lower = {c.lower(): c for c in df.columns}
    for n in names:
        if n.lower() in lower:
            return lower[n.lower()]
    return None


def load_questions(src) -> pd.DataFrame:
    """Accepts an Apify Reddit dataset export, or any CSV with a question/title column.

    Output columns: text, source, url, engagement, created
    """
    df = _read_any(src)
    if df.empty:
        return pd.DataFrame(columns=QUESTION_COLS)

    # Apify Reddit scrapers also return comments; keep posts only.
    type_col = _first(df, ["dataType", "type", "kind"])
    if type_col is not None:
        keep = ~df[type_col].astype(str).str.lower().isin(["comment", "t1"])
        df = df[keep]

    text_col = _first(df, ["question", "title", "text", "query", "body"])
    if text_col is None:
        raise ValueError("Could not find a question column. Name it 'question' or 'title'.")
    body_col = _first(df, ["body", "selftext", "text", "content"])
    src_col = _first(df, ["source", "subreddit", "communityName", "parsedCommunityName", "community"])
    url_col = _first(df, ["url", "link", "permalink", "postUrl"])
    score_col = _first(df, ["engagement", "score", "upVotes", "upvotes", "ups"])
    comm_col = _first(df, ["numComments", "numberOfComments", "num_comments", "commentsCount", "comments"])
    date_col = _first(df, ["created", "createdAt", "created_utc", "date", "postedAt"])

    out = pd.DataFrame()
    out["text"] = df[text_col].fillna("").astype(str)
    if body_col and body_col != text_col:
        out["body"] = df[body_col].fillna("").astype(str).str.slice(0, 600)
    else:
        out["body"] = ""
    out["source"] = df[src_col].fillna("").astype(str) if src_col else "upload"
    out["source"] = out["source"].str.replace(r"^r/", "", regex=True).map(
        lambda s: f"r/{s}" if s and s not in ("upload", "nan") and "/" not in s and " " not in s else s
    )
    out["url"] = df[url_col].fillna("").astype(str) if url_col else ""
    eng = pd.to_numeric(df[score_col], errors="coerce").fillna(0) if score_col else 0
    com = pd.to_numeric(df[comm_col], errors="coerce").fillna(0) if comm_col else 0
    out["engagement"] = (eng + 2 * com) if score_col or comm_col else 0
    out["created"] = df[date_col].fillna("").astype(str) if date_col else ""
    return out.reset_index(drop=True)


def load_gsc(src) -> pd.DataFrame:
    """Search Console 'Queries.csv' (Performance > Export). Output: query, clicks, impressions, ctr, position."""
    df = _read_any(src)
    q = _first(df, ["Top queries", "Query", "query", "keys", "Queries"])
    if q is None:
        raise ValueError("This doesn't look like a Search Console queries export (no 'Top queries' column).")
    out = pd.DataFrame({"query": df[q].fillna("").astype(str)})
    for name, cands in {
        "clicks": ["Clicks", "clicks"],
        "impressions": ["Impressions", "impressions"],
        "ctr": ["CTR", "ctr"],
        "position": ["Position", "position"],
    }.items():
        c = _first(df, cands)
        if c is None:
            out[name] = 0.0
        else:
            out[name] = pd.to_numeric(df[c].astype(str).str.rstrip("%"), errors="coerce").fillna(0)
    return out


def load_trends(src) -> pd.DataFrame:
    """Google Trends 'Related queries' CSV. It has a header line and TOP / RISING sections.

    Output: query, value (0-100 for TOP, % growth for RISING, 'Breakout' -> 5000), section
    """
    raw = src.read() if hasattr(src, "read") else Path(src).read_bytes()
    text = raw.decode("utf-8-sig", errors="replace") if isinstance(raw, bytes) else raw
    rows, section = [], None
    for line in csv.reader(io.StringIO(text)):
        if not line or not line[0].strip():
            continue
        head = line[0].strip().upper()
        if head in ("TOP", "RISING"):
            section = head
            continue
        if section and len(line) >= 2:
            val = line[1].strip().replace("+", "").replace("%", "").replace(",", "")
            value = 5000.0 if val.lower() == "breakout" else pd.to_numeric(val, errors="coerce")
            if pd.notna(value):
                rows.append({"query": line[0].strip(), "value": float(value), "section": section})
    return pd.DataFrame(rows, columns=["query", "value", "section"])


def load_pages(src) -> pd.DataFrame:
    """Optional list of pages you already have (title and/or URL), used for the content-gap score."""
    df = _read_any(src)
    t = _first(df, ["title", "page", "name", "headline"])
    u = _first(df, ["url", "link", "Top pages"])
    if t is None and u is None:
        t = df.columns[0]
    out = pd.DataFrame()
    out["title"] = df[t].fillna("").astype(str) if t else ""
    out["url"] = df[u].fillna("").astype(str) if u else ""
    if t is None:
        out["title"] = out["url"].map(_url_to_words)
    return out


def _url_to_words(url: str) -> str:
    slug = re.sub(r"https?://[^/]+", "", str(url)).strip("/").split("/")[-1]
    return re.sub(r"[-_]+", " ", re.sub(r"\?.*", "", slug))


def load_olist(mql_src, deals_src) -> pd.DataFrame:
    """Olist Marketing Funnel: conversion from lead origin to closed deal.

    mql file: mql_id, first_contact_date, landing_page_id, origin
    deals file: mql_id, seller_id, ..., business_segment, lead_type, ...
    """
    mql = _read_any(mql_src)
    deals = _read_any(deals_src)
    mql["origin"] = mql["origin"].fillna("unknown")
    mql["won"] = mql["mql_id"].isin(set(deals["mql_id"]))
    agg = (
        mql.groupby("origin")
        .agg(leads=("mql_id", "count"), deals=("won", "sum"))
        .assign(conversion=lambda d: d["deals"] / d["leads"])
        .sort_values("leads", ascending=False)
        .reset_index()
    )
    return agg
