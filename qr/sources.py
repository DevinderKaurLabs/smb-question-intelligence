"""Optional live connectors used by the monthly job (and the app's 'Pull from Apify' box).

All of them need your own keys, passed as environment variables or arguments:
  APIFY_TOKEN, GSC_SERVICE_ACCOUNT_JSON (+ GSC_SITE_URL), NOTION_TOKEN (+ NOTION_DATABASE_ID)
"""
from __future__ import annotations

import datetime as dt
import json
import os

import pandas as pd
import requests

REDDIT_ACTOR = "automation-lab~reddit-scraper"
DEFAULT_REDDIT_INPUT = {
    "searchSubreddit": "smallbusiness",
    "searchQueries": [
        "which software should I use", "best CRM for", "accounting software", "payroll",
        "how do I get customers", "website builder", "email marketing tool", "is it worth paying for",
        "switching from", "AI tools for my business", "how do I price", "cash flow",
    ],
    "sort": "relevance",
    "timeFilter": "month",
    "maxPostsPerSource": 20,
    "includeComments": False,
    "deduplicatePosts": True,
    "includeNsfw": False,
}


def apify_dataset(dataset_id: str, token: str | None = None) -> pd.DataFrame:
    token = token or os.environ["APIFY_TOKEN"]
    items, offset = [], 0
    while True:
        r = requests.get(
            f"https://api.apify.com/v2/datasets/{dataset_id}/items",
            params={"clean": "true", "format": "json", "limit": 1000, "offset": offset},
            headers={"Authorization": f"Bearer {token}"},
            timeout=60,
        )
        r.raise_for_status()
        batch = r.json()
        items += batch
        if len(batch) < 1000:
            break
        offset += 1000
    return pd.json_normalize(items)


def apify_run_reddit(run_input: dict | None = None, token: str | None = None) -> pd.DataFrame:
    """Runs the Reddit actor and waits for its items (up to 5 minutes)."""
    token = token or os.environ["APIFY_TOKEN"]
    r = requests.post(
        f"https://api.apify.com/v2/acts/{REDDIT_ACTOR}/run-sync-get-dataset-items",
        params={"clean": "true", "format": "json", "timeout": 300},
        headers={"Authorization": f"Bearer {token}"},
        json=run_input or DEFAULT_REDDIT_INPUT,
        timeout=330,
    )
    r.raise_for_status()
    return pd.json_normalize(r.json())


def gsc_queries(site_url: str | None = None, sa_json: str | None = None, days: int = 90) -> pd.DataFrame:
    """Search Console queries for the last `days` days via a service account added to the property."""
    from google.oauth2 import service_account
    from googleapiclient.discovery import build

    site_url = site_url or os.environ["GSC_SITE_URL"]
    info = json.loads(sa_json or os.environ["GSC_SERVICE_ACCOUNT_JSON"])
    creds = service_account.Credentials.from_service_account_info(
        info, scopes=["https://www.googleapis.com/auth/webmasters.readonly"]
    )
    svc = build("searchconsole", "v1", credentials=creds, cache_discovery=False)
    end = dt.date.today() - dt.timedelta(days=3)
    start = end - dt.timedelta(days=days)
    body = {"startDate": str(start), "endDate": str(end), "dimensions": ["query"], "rowLimit": 25000}
    rows = svc.searchanalytics().query(siteUrl=site_url, body=body).execute().get("rows", [])
    return pd.DataFrame(
        [
            {"query": r["keys"][0], "clicks": r["clicks"], "impressions": r["impressions"],
             "ctr": r["ctr"] * 100, "position": r["position"]}
            for r in rows
        ],
        columns=["query", "clicks", "impressions", "ctr", "position"],
    )


def push_briefs_to_notion(briefs: pd.DataFrame, token: str | None = None, database_id: str | None = None) -> int:
    """Creates one page per brief in a Notion database that has these properties:
    Name (title), Score (number), Stage (select), Role (select), Page type (rich text), Status (select).
    """
    token = token or os.environ["NOTION_TOKEN"]
    database_id = database_id or os.environ["NOTION_DATABASE_ID"]
    headers = {"Authorization": f"Bearer {token}", "Notion-Version": "2022-06-28", "Content-Type": "application/json"}

    def para(text: str) -> dict:
        return {"object": "block", "type": "paragraph",
                "paragraph": {"rich_text": [{"type": "text", "text": {"content": str(text)[:1900]}}]}}

    def bullet(text: str) -> dict:
        return {"object": "block", "type": "bulleted_list_item",
                "bulleted_list_item": {"rich_text": [{"type": "text", "text": {"content": str(text)[:1900]}}]}}

    made = 0
    for _, b in briefs.iterrows():
        children = [para(f"Short answer: {b['short_answer']}"), para("Outline:")]
        children += [bullet(s) for s in b["outline"]]
        children += [para("FAQ:")] + [bullet(q) for q in b["faq"]]
        children += [para(f"Proof needed: {b['proof_needed']}"), para(f"Keywords: {b['keywords']}")]
        children += [bullet(u) for u in b["evidence_urls"]]
        body = {
            "parent": {"database_id": database_id},
            "properties": {
                "Name": {"title": [{"text": {"content": b["target_question"][:200]}}]},
                "Score": {"number": float(b["score"])},
                "Stage": {"select": {"name": b["stage"]}},
                "Role": {"select": {"name": b["role"]}},
                "Page type": {"rich_text": [{"text": {"content": b["page_type"]}}]},
                "Status": {"select": {"name": b["status"]}},
            },
            "children": children[:100],
        }
        r = requests.post("https://api.notion.com/v1/pages", headers=headers, json=body, timeout=30)
        r.raise_for_status()
        made += 1
    return made
