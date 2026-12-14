"""Question Radar: question research across the small-business buying journey.

Run locally:  streamlit run app.py
"""
from __future__ import annotations

import io
import json
import os
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

from qr import ingest
from qr.brief import briefs_markdown
from qr.pipeline import run
from qr.tag import ROLES, STAGES

st.set_page_config(page_title="Question Radar", page_icon="🎯", layout="wide")

# Keys can come from Streamlit secrets (Streamlit Cloud) or the environment.
for key in ("ANTHROPIC_API_KEY", "APIFY_TOKEN", "CLAUDE_MODEL"):
    try:
        if key in st.secrets and not os.getenv(key):
            os.environ[key] = st.secrets[key]
    except Exception:
        pass

# Devinder palette: sticky notes on a light lavender maths-grid page
INK, GREY, PINK, PINK_D = "#000000", "#6C757D", "#EA4C89", "#D1127E"
GREEN, GREEN_D, PURPLE, AMBER, INDIGO = "#30AD43", "#316A3F", "#815DD6", "#EFB14C", "#5C6BE6"
NOTE = {"green": "#EBF7EB", "yellow": "#FEF8E3", "lav": "#EFEFFB", "blue": "#EBF5FF", "lime": "#D9F0A3", "pink": "#FDEEF4"}
STAGE_NOTE = {"Problem": NOTE["pink"], "Solution search": NOTE["blue"], "Compare": NOTE["lav"],
              "Buy & set up": NOTE["yellow"], "Use & grow": NOTE["green"]}
STAGE_PIN = {"Problem": PINK, "Solution search": INDIGO, "Compare": PURPLE, "Buy & set up": AMBER, "Use & grow": GREEN}
st.markdown(
    f"""
<link href="https://fonts.googleapis.com/css2?family=Playfair+Display:wght@700;800&family=Pinyon+Script&family=Inter:wght@400;600;700&display=swap" rel="stylesheet">
<style>
html, body, [class*="css"], .stMarkdown, p, li, label {{ font-family: Inter, system-ui, sans-serif; color: {INK}; }}
.stApp {{
  background:
    radial-gradient(circle 620px at -4% -4%, #F7B3CD 0%, rgba(247,179,205,0) 70%),
    radial-gradient(circle 600px at 104% -2%, #A8E3E4 0%, rgba(168,227,228,0) 70%),
    radial-gradient(circle 620px at -4% 104%, #C2EAC6 0%, rgba(194,234,198,0) 70%),
    radial-gradient(circle 620px at 104% 104%, #B8CBF2 0%, rgba(184,203,242,0) 70%),
    #FFFFFF;
}}
.stApp::before {{
  content: ""; position: fixed; inset: 0; pointer-events: none; z-index: 0;
  background-image:
    linear-gradient(rgba(129,93,214,.10) 1px, transparent 1px),
    linear-gradient(90deg, rgba(129,93,214,.10) 1px, transparent 1px);
  background-size: 28px 28px;
  -webkit-mask-image: radial-gradient(ellipse 55% 50% at 50% 45%, #000 35%, transparent 100%);
          mask-image: radial-gradient(ellipse 55% 50% at 50% 45%, #000 35%, transparent 100%);
}}
[data-testid="stSidebar"] {{ background: {NOTE["lav"]}; }}
[data-testid="stHeader"] {{ background: transparent; }}
h1, h2, h3 {{ font-family: 'Playfair Display', Georgia, serif !important; font-weight: 800 !important; color: {INK}; }}
.kicker {{ display:inline-block; background:{PINK}; color:#fff; font:700 12px/1 Inter, sans-serif; letter-spacing:.14em;
  text-transform:uppercase; padding:8px 14px; border-radius:999px; }}
.script {{ font-family:'Pinyon Script', cursive; color:{PINK_D}; font-weight:400; font-size:1.3em; position:relative; padding:0 .08em; }}
.script::after {{ content:""; position:absolute; left:0; right:0; bottom:-.02em; height:.16em; border-radius:99px;
  background:{PINK}; transform:rotate(-1.5deg); opacity:.85; }}
.sub {{ font-family:'Playfair Display', Georgia, serif; font-style:italic; color:{GREEN_D}; font-size:20px; margin-top:-6px; }}
.topbar {{ height:8px; border-radius:6px; margin-bottom:18px;
  background:linear-gradient(90deg,{PINK} 0 20%,#F9D68A 20% 40%,#A5BCEB 40% 60%,{GREEN} 60% 80%,{PURPLE} 80% 100%); }}
[data-testid="stMetric"] {{ background:#fff; border-radius:6px 6px 18px 6px; padding:14px 16px; box-shadow:0 6px 16px rgba(0,0,0,.06); }}
div[data-testid="stColumn"]:nth-child(1) [data-testid="stMetric"] {{ background:{NOTE["pink"]}; }}
div[data-testid="stColumn"]:nth-child(2) [data-testid="stMetric"] {{ background:{NOTE["yellow"]}; }}
div[data-testid="stColumn"]:nth-child(3) [data-testid="stMetric"] {{ background:{NOTE["blue"]}; }}
div[data-testid="stColumn"]:nth-child(4) [data-testid="stMetric"] {{ background:{NOTE["green"]}; }}
div[data-testid="stColumn"]:nth-child(5) [data-testid="stMetric"] {{ background:{NOTE["lav"]}; }}
.note {{ position:relative; border-radius:6px 6px 22px 6px; padding:22px 24px 18px; margin:26px 4px 18px;
  box-shadow:0 10px 24px rgba(0,0,0,.07); }}
.note.tilt-l {{ transform:rotate(-.5deg); }} .note.tilt-r {{ transform:rotate(.5deg); }}
.tape {{ position:absolute; top:-14px; left:50%; width:130px; height:30px; transform:translateX(-50%) rotate(-3deg);
  background:rgba(249,214,138,.92); border-radius:3px; }}
.pin {{ position:absolute; top:14px; right:16px; width:20px; height:20px; border-radius:50%; box-shadow:0 3px 6px rgba(0,0,0,.25); }}
.chip {{ display:inline-block; color:#fff; border-radius:8px; padding:4px 10px; font:600 12px Inter, sans-serif; margin:0 6px 6px 0; }}
.chip.amber {{ color:#000; }}
.lime {{ background:{NOTE["lime"]}; border-radius:6px 6px 22px 6px; padding:12px 16px; transform:rotate(-.6deg);
  font-size:14px; margin:6px 0 10px; }}
.stTabs [aria-selected="true"] {{ color:{PINK_D} !important; }}
.stButton button[kind="primary"] {{ background:{PINK}; border:none; color:#fff; }}
</style>
""",
    unsafe_allow_html=True,
)

HERE = Path(__file__).parent
SAMPLE = Path(os.getenv("QR_SAMPLE", HERE / "data" / "sample_questions.json"))

st.markdown(
    '<div class="topbar"></div><span class="kicker">Content research · small-business buying journey</span>'
    '<h1 style="font-size:56px;margin:14px 0 4px">Question <span class="script">radar</span></h1>'
    '<div class="sub">What are small-business owners really asking before they buy?</div>',
    unsafe_allow_html=True,
)
st.write(
    "Turn the real questions small-business owners ask into a ranked list of content briefs. "
    "Code does the cleaning, grouping and scoring. AI only tags the groups and drafts the briefs."
)

# ---------------- Sidebar: inputs ----------------
with st.sidebar:
    st.header("1 · Questions")
    q_files = st.file_uploader(
        "Reddit export from Apify, or any CSV/JSON with a 'question' or 'title' column",
        type=["csv", "json", "jsonl"], accept_multiple_files=True,
    )
    with st.expander("…or pull an Apify dataset"):
        ds_id = st.text_input("Dataset ID")
        token = st.text_input("Apify token", type="password", value=os.getenv("APIFY_TOKEN", ""))
    use_sample = st.checkbox("Use the sample dataset", value=not q_files and SAMPLE.exists())

    st.header("2 · Demand signals (optional)")
    gsc_file = st.file_uploader("Search Console › Performance › Export › Queries.csv", type=["csv"])
    trends_file = st.file_uploader("Google Trends › Related queries CSV", type=["csv"])

    st.header("3 · Your existing pages (optional)")
    pages_file = st.file_uploader("CSV with page title and/or URL (for the content-gap score)", type=["csv"])
    prev_file = st.file_uploader("Last run's clusters_snapshot.json (flags new clusters)", type=["json"])

    st.header("Settings")
    target = st.slider("Questions per cluster (target)", 4, 20, 8)
    top_n = st.slider("Briefs to write", 3, 20, 10)
    only_q = st.checkbox("Keep only titles phrased as questions or requests", value=True)
    has_key = bool(os.getenv("ANTHROPIC_API_KEY"))
    use_claude = st.checkbox("Use Claude for tags and briefs", value=has_key, disabled=not has_key,
                             help="Add ANTHROPIC_API_KEY to the app's secrets to turn this on.")
    go = st.button("Run research", type="primary", width="stretch")


@st.cache_data(show_spinner=False)
def _apify(ds: str, tok: str) -> bytes:
    from qr import sources

    return sources.apify_dataset(ds, tok).to_json(orient="records").encode()


def _buf(data: bytes, name: str):
    b = io.BytesIO(data)
    b.name = name
    return b


def gather_questions() -> pd.DataFrame | None:
    frames = []
    for f in q_files or []:
        frames.append(ingest.load_questions(_buf(f.getvalue(), f.name)))
    if ds_id and token:
        frames.append(ingest.load_questions(_buf(_apify(ds_id.strip(), token.strip()), "apify.json")))
    if use_sample and SAMPLE.exists():
        frames.append(ingest.load_questions(SAMPLE))
    return pd.concat(frames, ignore_index=True) if frames else None


if go:
    try:
        questions = gather_questions()
        if questions is None:
            st.warning("Add a questions file, an Apify dataset, or tick the sample dataset.")
            st.stop()
        gsc = ingest.load_gsc(_buf(gsc_file.getvalue(), gsc_file.name)) if gsc_file else None
        trends = ingest.load_trends(_buf(trends_file.getvalue(), trends_file.name)) if trends_file else None
        pages = ingest.load_pages(_buf(pages_file.getvalue(), pages_file.name)) if pages_file else None
        prev = json.loads(prev_file.getvalue()) if prev_file else None
        with st.spinner("Cleaning, clustering, tagging and scoring…"):
            st.session_state["res"] = run(questions, gsc=gsc, trends=trends, pages=pages, previous=prev,
                                          only_questions=only_q, target_size=target, top_n=top_n,
                                          use_claude=use_claude)
    except Exception as e:
        st.error(f"{type(e).__name__}: {e}")
        st.stop()

res = st.session_state.get("res")
if res is None:
    st.info("Add your inputs on the left and press **Run research**. Tick *Use the sample dataset* to try it straight away.")
    st.markdown(
        """
**What each input does**

| Input | Where to get it | What it changes |
|---|---|---|
| Real questions | Apify Reddit scraper on r/smallbusiness, r/Entrepreneur | What gets clustered |
| Search Console queries | search.google.com/search-console › Performance › Export | Demand, and pages you already rank for |
| Google Trends related queries | trends.google.com › Related queries › download | Extra demand signal by region |
| Your existing pages | Any CSV of titles/URLs | Content-gap score |
"""
    )
    st.stop()

log, cl, briefs, qdf = res.log, res.clusters, res.briefs, res.questions

# ---------------- Results ----------------
m = st.columns(5)
m[0].metric("Questions loaded", log.get("loaded", 0))
m[1].metric("Kept after cleaning", log.get("after_near_dedup", 0))
m[2].metric("Clusters", log.get("clusters", 0), help=f"{log.get('unclustered', 0)} questions fit no group well and are listed separately")
m[3].metric("New since last run", log.get("new_clusters", 0))
m[4].metric("Briefs", len(briefs))
st.markdown(
    f'<div class="lime"><b>How this run was made</b> · Grouping: {log["embedding"]} · Tags: {log["tagging"]} · '
    f'Briefs: {log["briefs"]} · {log.get("unclustered", 0)} questions fit no group well</div>',
    unsafe_allow_html=True,
)

tab1, tab2, tab3, tab4, tab5 = st.tabs(["Journey map", "Clusters", "Briefs", "Funnel proof", "How it works"])

with tab1:
    st.subheader("Where the questions sit in the buying journey")
    grid = pd.MultiIndex.from_product([STAGES, ROLES], names=["stage", "role"])
    heat = qdf.groupby(["stage", "role"]).size().reindex(grid, fill_value=0).reset_index(name="questions")
    c1 = (
        alt.Chart(heat)
        .mark_rect(cornerRadius=4)
        .encode(
            x=alt.X("stage:N", sort=STAGES, title=None, axis=alt.Axis(labelAngle=0)),
            y=alt.Y("role:N", sort=ROLES, title=None, axis=alt.Axis(labelLimit=200)),
            color=alt.Color("questions:Q", scale=alt.Scale(range=["#FFFFFF", NOTE["pink"], PINK]), legend=None),
            tooltip=["stage", "role", "questions"],
        )
        .properties(height=260)
    )
    text = c1.mark_text(fontSize=15).encode(
        text="questions:Q",
        color=alt.value(INK),
    )
    st.altair_chart(c1 + text, width="stretch")

    st.subheader("Top clusters by score")
    top = cl.head(15).assign(topic=lambda d: d["label"].str.slice(0, 48))
    bars = (
        alt.Chart(top)
        .mark_bar(cornerRadiusEnd=6, size=20)
        .encode(
            x=alt.X("score:Q", title="Score (demand × intent × gap)"),
            color=alt.Color("stage:N", scale=alt.Scale(domain=list(STAGE_PIN), range=list(STAGE_PIN.values())),
                            legend=alt.Legend(title="Stage", orient="bottom")),
            y=alt.Y("topic:N", sort="-x", title=None, axis=alt.Axis(labelLimit=330)),
            tooltip=["label", "size", "stage", "role", "demand", "intent", "gap", "score"],
        )
        .properties(height=34 * len(top))
    )
    st.altair_chart(bars, width="stretch")

with tab2:
    st.subheader("Every cluster, scored in code")
    view = cl[["label", "size", "stage", "role", "demand", "intent", "gap", "score", "is_new", "example"]].copy()
    view[["demand", "intent", "gap"]] = view[["demand", "intent", "gap"]].round(2)
    st.dataframe(view, width="stretch", hide_index=True)
    loose = qdf[qdf["cluster"] < 0]
    if len(loose):
        with st.expander(f"Unclustered: {len(loose)} questions that fit no group well"):
            for q in loose["clean"]:
                st.write(f"- {q}")
    for _, r in cl.iterrows():
        badge = " · 🆕 new" if r.get("is_new") else ""
        with st.expander(f"{r['label']}  —  {r['size']} questions · {r['stage']} · {r['role']} · score {r['score']}{badge}"):
            st.caption(f"Why this tag: {r['tag_reason']}")
            for q in r["questions"]:
                st.write(f"- {q}")
            if r["urls"]:
                st.write("Sources: " + " · ".join(f"[link]({u})" for u in r["urls"]))
            if r.get("gsc_queries"):
                st.write("Matching Search Console queries: " + ", ".join(r["gsc_queries"]))

with tab3:
    st.subheader(f"Top {len(briefs)} content briefs")
    d1, d2, d3 = st.columns(3)
    d1.download_button("Download briefs (.md)", briefs_markdown(briefs), "briefs.md", width="stretch")
    flat = briefs.copy()
    for col in ("outline", "faq", "evidence_urls"):
        flat[col] = flat[col].map(lambda v: " | ".join(v) if isinstance(v, list) else v)
    d2.download_button("Download briefs (.csv)", flat.to_csv(index=False), "briefs.csv", width="stretch")
    snap = cl[["cluster", "label", "terms", "questions"]].to_dict(orient="records")
    d3.download_button("Download snapshot for next run", json.dumps(snap), "clusters_snapshot.json",
                       width="stretch")
    for i, (_, b) in enumerate(briefs.iterrows()):
        outline = "".join(f"<li>{s}</li>" for s in b["outline"])
        faq = "".join(f"<li>{q}</li>" for q in b["faq"])
        pin = STAGE_PIN.get(b["stage"], PURPLE)
        amber = " amber" if b["stage"] == "Buy & set up" else ""
        st.markdown(
            f"""<div class="note {'tilt-l' if i % 2 else 'tilt-r'}" style="background:{STAGE_NOTE.get(b['stage'], NOTE['blue'])}">
<div class="tape"></div><div class="pin" style="background:{pin}"></div>
<div style="font:700 12px Inter;letter-spacing:.14em;text-transform:uppercase;color:{PINK_D}">#{b['rank']} · score {b['score']}</div>
<h3 style="margin:6px 40px 10px 0">{b['target_question']}</h3>
<span class="chip{amber}" style="background:{pin}">{b['stage']}</span><span class="chip" style="background:{GREEN_D}">{b['role']}</span>
<span class="chip" style="background:{GREY}">{b['page_type']}</span><span class="chip" style="background:{INDIGO}">{b['questions_in_cluster']} questions</span>
<div class="lime" style="margin-top:12px"><b>Short answer:</b> {b['short_answer']}</div>
<p><b>Outline</b></p><ol>{outline}</ol>
<p><b>FAQ from real questions</b></p><ul>{faq}</ul>
<p><b>Proof needed:</b> {b['proof_needed']}<br><b>Keywords:</b> {b['keywords']}</p>
</div>""",
            unsafe_allow_html=True,
        )

with tab4:
    st.subheader("Does organic search turn into customers?")
    st.write(
        "Upload the two Olist Marketing Funnel files from Kaggle "
        "(`olist_marketing_qualified_leads_dataset.csv` and `olist_closed_deals_dataset.csv`) "
        "to see which lead sources, including organic search, turn into closed deals."
    )
    a, b = st.columns(2)
    mql = a.file_uploader("Marketing qualified leads", type=["csv"], key="mql")
    deals = b.file_uploader("Closed deals", type=["csv"], key="deals")
    if mql and deals:
        funnel = ingest.load_olist(_buf(mql.getvalue(), mql.name), _buf(deals.getvalue(), deals.name))
        funnel["conversion %"] = (funnel["conversion"] * 100).round(1)
        st.dataframe(funnel.drop(columns="conversion"), hide_index=True, width="stretch")
        st.altair_chart(
            alt.Chart(funnel).mark_bar(color=PINK, cornerRadiusEnd=6).encode(
                x=alt.X("conversion %:Q"), y=alt.Y("origin:N", sort="-x", title=None),
                tooltip=["origin", "leads", "deals", "conversion %"],
            ),
            width="stretch",
        )

with tab5:
    st.markdown(
        """
### The seven steps

1. **Collect** real questions (Apify Reddit scraper) and, optionally, your Search Console queries and Google Trends related queries.
2. **Clean** in code: strip links and tags, keep titles phrased as questions or requests, remove exact and near duplicates (TF-IDF cosine ≥ 0.9).
3. **Cluster** similar questions with embeddings (sentence embeddings when available, word vectors + TF-IDF otherwise) and Ward clustering.
4. **Tag** each cluster with a buying stage and business role. Claude does it when a key is set; transparent keyword rules do it otherwise and catch any invalid answer.
5. **Score** in code: `score = 100 × demand × intent × gap`.
   - *demand*: questions in the cluster, their Reddit engagement, matching Search Console impressions and Trends interest, log-scaled to 0.2–1.
   - *intent*: Compare 1.0 · Buy & set up 0.95 · Solution search 0.75 · Use & grow 0.6 · Problem 0.55.
   - *gap*: 1 minus how well your existing pages, or Search Console queries already on page 1, cover the cluster.
6. **Brief** the top clusters: target question, short answer, outline, FAQ from real questions, proof needed, page type.
7. **Save** briefs as Markdown/CSV, or push them to Notion from the monthly job, with a status column.
"""
    )
