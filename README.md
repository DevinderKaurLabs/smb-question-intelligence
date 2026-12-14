# 🎯 SMB Question Intelligence: AI Content Research Agent

[![Python](https://img.shields.io/badge/Python-3.10+-EA4C89?logo=python&logoColor=white)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-app-D1127E?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![Claude](https://img.shields.io/badge/Claude-tags%20%26%20briefs-815DD6)](https://www.anthropic.com/)
[![Apify](https://img.shields.io/badge/Apify-Reddit%20data-30AD43)](https://apify.com/)
[![LinkedIn](https://img.shields.io/badge/LinkedIn-Devinder%20Kaur%20Padam-5C6BE6?logo=linkedin&logoColor=white)](https://www.linkedin.com/in/devinder-kaur-padam)
[![Substack](https://img.shields.io/badge/Substack-Tech%20Notes%20by%20Devinder-EFB14C?logo=substack&logoColor=white)](https://devinderkaurlabs.substack.com)

Every content team has a keyword list. Very few know which questions their small-business buyers actually ask, where those questions sit in the buying journey, or which ones they should write about first.

**SMB Question Intelligence** collects real buyer questions from Reddit, Google Search Console and Google Trends. It groups them, maps each group to a buying stage and a buyer role, scores it, and turns the top 10 into ready-to-write content briefs. Every brief links back to the real questions behind it.

Code does the cleaning, grouping and scoring. AI only tags the groups and drafts the briefs.

![Journey map: where small-business questions sit in the buying journey](docs/journey-map.png)

### 📬 Full step-by-step walkthrough
Read how it's built on [Tech Notes by Devinder](https://devinderkaurlabs.substack.com).

## ✨ Features

- **🔎 Real buyer questions**: pulls Reddit posts through Apify, plus your Search Console queries and Google Trends related queries
- **🧹 Clean data**: keeps titles phrased as questions or requests, removes exact and near duplicates
- **🧠 Smart grouping**: clusters similar questions with embeddings (sentence embeddings, or word vectors + TF-IDF on a free setup)
- **🗺️ Buying-journey map**: tags each cluster by stage (Problem → Solution search → Compare → Buy & set up → Use & grow) and role (Owner, Operations, Finance, Marketing & sales)
- **📊 Transparent score**: `100 × demand × intent × gap`, computed in Python, so you can see why each topic ranks where it does
- **📝 Content briefs**: target question, short answer, outline, FAQ from real questions, proof needed and page type
- **🔁 Monthly autopilot**: a GitHub Action re-runs the research on the 1st of every month and flags new question clusters
- **📤 Exports**: Markdown, CSV, and an optional Notion database with a review status
- **💸 Free to run**: works without any API key (rule-based tags and template briefs); add Claude when you want AI-written briefs

## 🚀 How to get Started?

1. Clone the repository

```bash
git clone https://github.com/DevinderKaurLabs/smb-question-intelligence.git
cd smb-question-intelligence
```

2. Install the required dependencies

```bash
pip install -r requirements.txt
```

3. (Optional) Add your API keys. Copy `.env.example` to `.env` and fill in only what you need.

| Key | Turns on |
|---|---|
| `ANTHROPIC_API_KEY` | Claude tags and briefs |
| `APIFY_TOKEN` | Pull an Apify dataset, or run the Reddit scraper from the monthly job |
| `GSC_SITE_URL` + `GSC_SERVICE_ACCOUNT_JSON` | Search Console queries via API |
| `NOTION_TOKEN` + `NOTION_DATABASE_ID` | Push briefs to a Notion database |

4. Run the Streamlit app

```bash
streamlit run app.py
```

5. Tick **Use the sample dataset** to see it on 234 real small-business posts, or upload your own files in the sidebar and press **Run research**.

### Command line

```bash
python -m qr.cli --questions data/sample_questions.json --gsc Queries.csv --trends related.csv --out output/
```

![Ranked content briefs built from real questions](docs/briefs.png)

## 🔧 How it Works?

| Step | What happens | Done by |
|---|---|---|
| 1. Collect | Reddit questions, Search Console queries, Google Trends related queries | Apify, your exports |
| 2. Clean | Strip links and tags, keep real questions, remove duplicates | Python |
| 3. Cluster | Group similar questions using embeddings | Python |
| 4. Tag | Buying stage and buyer role | Claude, with keyword rules as fallback |
| 5. Score | `100 × demand × intent × gap` | Python |
| 6. Brief | Ready-to-write content brief for the top clusters | Claude, or a template |
| 7. Save | Markdown, CSV and Notion | Python |

**The score**
- **Demand**: how many people ask it, Reddit engagement, Search Console impressions and Google Trends interest, scaled to 0.2–1
- **Intent**: Compare 1.0 · Buy & set up 0.95 · Solution search 0.75 · Use & grow 0.6 · Problem 0.55
- **Gap**: how poorly your existing pages already cover the cluster (1 = not covered at all)

## 📥 Get the data

1. **Reddit questions**: run [automation-lab/reddit-scraper](https://apify.com/automation-lab/reddit-scraper) on Apify with the input in `qr/sources.py` (`DEFAULT_REDDIT_INPUT`). Export the dataset as JSON, or paste its dataset ID into the app.
2. **Search Console**: Performance › last 3 months › Export › CSV. Use `Queries.csv`.
3. **Google Trends**: your category and region › Related queries › download CSV.
4. **Funnel proof (optional)**: the [Olist Marketing Funnel](https://www.kaggle.com/datasets/olistbr/marketing-funnel-olist) dataset shows which lead sources, organic search included, turn into deals.

## 🔁 Automate it

`.github/workflows/monthly.yml` runs on the 1st of every month: it scrapes last month's Reddit posts, pulls Search Console queries, re-clusters, flags new clusters against last month's snapshot, drafts briefs, pushes them to Notion and commits the results to `output/`.

Add your keys under **Settings › Secrets and variables › Actions**, then run it once by hand from the **Actions** tab.

*Prefer n8n?* Same flow: Schedule trigger → Apify run → Search Console → `python -m qr.cli` → Notion node.

## 👥 Who it's for

- **Content marketers**: replace the keyword list with journey-mapped briefs
- **SEO leads**: use the gap score to decide what to write or refresh first
- **Product marketers**: the Compare-stage clusters are your positioning questions
- **Agencies and freelancers**: run it for each client as a monthly content-research deliverable

## 📁 Project structure

```
app.py              Streamlit app
qr/ingest.py        Loaders: Apify/CSV questions, Search Console, Trends, pages, Olist
qr/clean.py         Cleaning, question filter, de-duplication
qr/cluster.py       Embeddings and clustering
qr/tag.py           Buying stage and role (Claude or rules)
qr/score.py         demand × intent × gap
qr/brief.py         Briefs (Claude or template) and Markdown export
qr/pipeline.py      Runs every step, saves outputs, flags new clusters
qr/sources.py       Apify, Search Console API, Notion
qr/cli.py           Command line
tests/              Tests on a small hand-written fixture
```

## 🤝 Want this running on your own data?

Built by **Devinder Kaur Padam**, AI Growth & Customer Intelligence.
Feel free to [connect on LinkedIn](https://www.linkedin.com/in/devinder-kaur-padam) if you'd like any clarification, and DM me if you'd like a research system like this set up for your team.

⭐ If this helped you, star the repo so others can find it.
