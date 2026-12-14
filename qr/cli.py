"""Command line: python -m qr.cli --questions data/reddit.json --gsc data/Queries.csv --out output/

The monthly GitHub Action runs this with --apify-run and --gsc-site instead of files.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from . import ingest
from .pipeline import run


def main(argv=None):
    p = argparse.ArgumentParser(description="Question Radar: cluster, tag, score and brief real questions.")
    p.add_argument("--questions", nargs="*", default=[], help="CSV/JSON files of questions (Apify Reddit export works)")
    p.add_argument("--apify-dataset", nargs="*", default=[], help="Apify dataset IDs (needs APIFY_TOKEN)")
    p.add_argument("--apify-run", action="store_true", help="Run the Reddit actor now (needs APIFY_TOKEN)")
    p.add_argument("--gsc", help="Search Console Queries.csv")
    p.add_argument("--gsc-site", help="Search Console property, e.g. sc-domain:example.com (needs service account)")
    p.add_argument("--trends", help="Google Trends related-queries CSV")
    p.add_argument("--pages", help="CSV of your existing pages (title and/or url)")
    p.add_argument("--previous", help="clusters_snapshot.json from the last run, to flag new clusters")
    p.add_argument("--top", type=int, default=10)
    p.add_argument("--cluster-size", type=int, default=8, help="Target questions per cluster")
    p.add_argument("--all-titles", action="store_true", help="Keep titles that aren't phrased as questions")
    p.add_argument("--no-claude", action="store_true", help="Use rules and templates even if ANTHROPIC_API_KEY is set")
    p.add_argument("--notion", action="store_true", help="Push briefs to Notion (NOTION_TOKEN, NOTION_DATABASE_ID)")
    p.add_argument("--out", default="output")
    a = p.parse_args(argv)

    import pandas as pd

    frames = [ingest.load_questions(f) for f in a.questions]
    if a.apify_dataset or a.apify_run:
        from . import sources

        for ds in a.apify_dataset:
            frames.append(ingest.load_questions(_to_buffer(sources.apify_dataset(ds))))
        if a.apify_run:
            frames.append(ingest.load_questions(_to_buffer(sources.apify_run_reddit())))
    if not frames:
        p.error("Give --questions, --apify-dataset or --apify-run")
    questions = pd.concat(frames, ignore_index=True)

    gsc = ingest.load_gsc(a.gsc) if a.gsc else None
    if a.gsc_site:
        from . import sources

        gsc = sources.gsc_queries(a.gsc_site)
    trends = ingest.load_trends(a.trends) if a.trends else None
    pages = ingest.load_pages(a.pages) if a.pages else None
    previous = json.loads(Path(a.previous).read_text()) if a.previous and Path(a.previous).exists() else None

    res = run(questions, gsc=gsc, trends=trends, pages=pages, previous=previous,
              only_questions=not a.all_titles, target_size=a.cluster_size, top_n=a.top,
              use_claude=False if a.no_claude else None)
    out = res.save(a.out)
    if a.notion:
        from . import sources

        res.log["notion_pages_created"] = sources.push_briefs_to_notion(res.briefs)
        (out / "run_log.json").write_text(json.dumps(res.log, indent=2, default=str))
    print(json.dumps(res.log, indent=2, default=str))
    print(f"\nSaved to {out.resolve()}")


def _to_buffer(df):
    import io

    buf = io.BytesIO(df.to_json(orient="records").encode())
    buf.name = "apify.json"
    return buf


if __name__ == "__main__":
    main()
