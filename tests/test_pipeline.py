"""Tests run on a small hand-written fixture (not research data), so they work offline."""
from pathlib import Path

import pandas as pd

from qr import ingest
from qr.clean import clean_questions, is_question
from qr.pipeline import run
from qr.tag import rule_tag

HERE = Path(__file__).parent


def _q():
    return ingest.load_questions(HERE / "fixture_questions.csv")


def test_question_filter():
    assert is_question("Which CRM should I use?")
    assert is_question("Best accounting software for an LLC")
    assert not is_question("Cleaning business owner here, just sharing my year")


def test_clean_drops_non_questions():
    c = clean_questions(_q())
    assert not c["clean"].str.contains("just sharing").any()
    assert c.attrs["log"]["loaded"] == 38


def test_rules():
    assert rule_tag("QuickBooks vs Xero for a small store")[0] == "Compare"
    assert rule_tag("QuickBooks vs Xero for a small store")[1] == "Finance"
    assert rule_tag("How much does payroll software cost")[0] == "Buy & set up"
    assert rule_tag("How do I get more customers")[1] == "Marketing & sales"


def test_pipeline_end_to_end(tmp_path):
    gsc = pd.DataFrame({"query": ["quickbooks vs xero", "best crm small business", "bakery marketing ideas"],
                        "clicks": [5, 1, 0], "impressions": [900, 300, 40], "ctr": [0.5, 0.3, 0], "position": [6.0, 14.0, 30.0]})
    pages = pd.DataFrame({"title": ["QuickBooks vs Xero: which accounting software for a small store"], "url": ["https://x.test/qb-vs-xero"]})
    res = run(_q(), gsc=gsc, pages=pages, use_claude=False, target_size=4)
    assert len(res.clusters) >= 4
    assert res.clusters["score"].between(0, 100).all()
    assert len(res.briefs) == min(10, len(res.clusters))
    acc = res.clusters[res.clusters["questions"].map(lambda q: any("Xero" in x for x in q))]
    assert (acc["gap"] < 1).any(), "an existing page should lower the gap for the QuickBooks/Xero cluster"
    out = res.save(tmp_path)
    for f in ["briefs.md", "briefs.csv", "clusters_scored.csv", "questions_clustered.csv", "clusters_snapshot.json"]:
        assert (out / f).exists()


def test_new_cluster_flag(tmp_path):
    first = run(_q().head(20), use_claude=False, target_size=4)
    import json
    prev = json.loads(first.save(tmp_path).joinpath("clusters_snapshot.json").read_text())
    second = run(_q(), previous=prev, use_claude=False, target_size=4)
    assert second.clusters["is_new"].any()


def test_trends_parser(tmp_path):
    f = tmp_path / "t.csv"
    f.write_text("Category: All categories\n\nTOP\ncrm software,100\nfree crm,45\n\nRISING\nai crm,Breakout\nhubspot crm,+250%\n")
    t = ingest.load_trends(f)
    assert len(t) == 4 and t.loc[t["query"] == "ai crm", "value"].iloc[0] == 5000
