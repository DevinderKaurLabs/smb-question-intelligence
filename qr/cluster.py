"""Group similar questions. Uses sentence embeddings when available, else TF-IDF + LSA.

Both paths are deterministic for the same input, so monthly runs are comparable.
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd
from sklearn.cluster import AgglomerativeClustering
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
from sklearn.preprocessing import normalize

EXTRA_STOP = {
    "small", "business", "businesses", "owner", "owners", "anyone", "help", "need", "advice",
    "question", "questions", "looking", "best", "good", "use", "using", "know", "want", "like",
    "just", "really", "does", "get", "make", "thing", "things", "way", "ways", "new", "start",
    "starting", "im", "ive", "dont", "recommendations", "recommendation", "thoughts", "people", "vs", "actually", "worth", "guys", "ppl", "true", "did", "today", "trying", "asked", "right", "working", "worked", "tried", "run", "life", "piece", "existed", "wish", "eazy",
}
STOP = list(ENGLISH_STOP_WORDS | EXTRA_STOP)


def _tfidf_lsa(texts: list[str]) -> np.ndarray:
    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=1, sublinear_tf=True, stop_words=STOP)
    X = vec.fit_transform(texts)
    dims = max(2, min(100, X.shape[1] - 1, len(texts) - 1))
    return normalize(TruncatedSVD(n_components=dims, random_state=7).fit_transform(X))


def _spacy_vectors(texts: list[str]) -> np.ndarray:
    """IDF-weighted average of word vectors (spaCy en_core_web_md), mean-centred."""
    import spacy

    nlp = spacy.load("en_core_web_md", disable=["parser", "ner", "tagger", "lemmatizer", "attribute_ruler"])
    tf = TfidfVectorizer(stop_words=STOP).fit(texts)
    idf = dict(zip(tf.get_feature_names_out(), tf.idf_))
    out = []
    for doc in nlp.pipe([str(x) for x in texts]):
        vs, ws = [], []
        for tok in doc:
            w = tok.lower_
            if w in STOP or not tok.is_alpha or not tok.has_vector:
                continue
            vs.append(tok.vector)
            ws.append(idf.get(w, 3.0))
        out.append(np.average(vs, axis=0, weights=ws) if vs else np.zeros(nlp.vocab.vectors_length))
    V = normalize(np.asarray(out))
    return normalize(V - V.mean(axis=0))


def embed(texts: list[str]) -> tuple[np.ndarray, str]:
    """Best available text vectors, unit length. Order: sentence embeddings, word vectors, TF-IDF."""
    mode = os.getenv("QR_EMBEDDINGS", "auto")
    if mode in ("auto", "sentence"):
        try:
            from sentence_transformers import SentenceTransformer  # optional dependency

            model = SentenceTransformer(os.getenv("QR_EMBED_MODEL", "all-MiniLM-L6-v2"))
            vecs = model.encode(texts, normalize_embeddings=True, show_progress_bar=False)
            return np.asarray(vecs), "sentence embeddings (all-MiniLM-L6-v2)"
        except Exception:
            pass
    if mode in ("auto", "spacy"):
        try:
            # Word vectors carry meaning (crm ~ leads); TF-IDF keeps brand names (Xero, Gusto).
            V = np.hstack([_spacy_vectors(texts) * 0.4, _tfidf_lsa(texts) * 1.0])
            return normalize(V), "word vectors (spaCy) + TF-IDF"
        except Exception:
            pass
    return _tfidf_lsa(texts), "TF-IDF + LSA (no-download fallback)"


def cluster_questions(df: pd.DataFrame, target_size: int = 8, min_fit: float = 0.35) -> tuple[pd.DataFrame, pd.DataFrame, str]:
    """Adds a 'cluster' column to df and returns (df, clusters, method).

    Questions that don't fit any group well (cosine to the group centre < min_fit)
    get cluster -1 and are reported as unclustered rather than forced into a group.

    clusters: cluster, size, label, terms, example, engagement, sources, urls
    """
    texts = df["clean"].tolist()
    vecs, method = embed(texts)
    n = len(texts)
    if n < 4:
        df = df.assign(cluster=0)
    else:
        k = int(np.clip(round(n / target_size), 2, max(2, n // 2)))
        model = AgglomerativeClustering(n_clusters=k, linkage="ward")  # unit vectors, so Ward ~ cosine
        labels = model.fit_predict(vecs)
        # Split any group that is still very large into smaller ones.
        df = df.assign(cluster=labels)
        df = _split_large(df, vecs, max_size=target_size * 3)
        df = _reassign(df, vecs, min_fit=min_fit)
    df = df.reset_index(drop=True)
    unclustered = df[df["cluster"] < 0].assign(cluster=-1)
    kept = df[df["cluster"] >= 0].copy()
    kept["cluster"] = pd.factorize(kept["cluster"])[0]
    df = pd.concat([kept, unclustered]).sort_index()
    clusters = _describe(df[df["cluster"] >= 0], vecs)
    return df, clusters, method


def _reassign(df: pd.DataFrame, vecs: np.ndarray, min_fit: float, rounds: int = 3) -> pd.DataFrame:
    """Move each question to its closest group; questions that fit no group well go to -1."""
    labels = df["cluster"].to_numpy().copy()
    for _ in range(rounds):
        ids = [c for c in np.unique(labels) if c >= 0 and (labels == c).sum() >= 2]
        if not ids:
            break
        cents = normalize(np.vstack([vecs[labels == c].mean(axis=0) for c in ids]))
        sims = vecs @ cents.T
        best = sims.argmax(axis=1)
        new = np.array(ids)[best]
        new[sims.max(axis=1) < min_fit] = -1
        if (new == labels).all():
            break
        labels = new
    counts = pd.Series(labels).value_counts()
    labels = np.array([l if l >= 0 and counts[l] >= 2 else -1 for l in labels])
    return df.assign(cluster=labels)


def _split_large(df: pd.DataFrame, vecs: np.ndarray, max_size: int) -> pd.DataFrame:
    labels = df["cluster"].to_numpy().copy()
    next_id = labels.max() + 1
    for c in np.unique(labels):
        idx = np.where(labels == c)[0]
        if len(idx) > max_size:
            parts = int(np.ceil(len(idx) / (max_size / 1.5)))
            sub = AgglomerativeClustering(n_clusters=parts, linkage="ward").fit_predict(vecs[idx])
            for s in range(1, parts):
                labels[idx[sub == s]] = next_id
                next_id += 1
    return df.assign(cluster=labels)


def _describe(df: pd.DataFrame, vecs: np.ndarray) -> pd.DataFrame:
    docs = df.groupby("cluster")["clean"].apply(lambda s: " ".join(s)).sort_index()
    tf = TfidfVectorizer(ngram_range=(1, 2), stop_words=STOP, min_df=1, sublinear_tf=True)
    M = tf.fit_transform(docs.tolist())
    vocab = np.array(tf.get_feature_names_out())
    rows = []
    for i, c in enumerate(docs.index):
        members = df[df["cluster"] == c]
        weights = M[i].toarray().ravel()
        texts = [q.lower() for q in members["clean"]]
        min_df = 2 if len(members) >= 3 else 1  # a label word must appear in 2+ questions
        ranked = [t for t in vocab[np.argsort(-weights)][:30] if weights[np.where(vocab == t)[0][0]] > 0]
        terms = [t for t in ranked if sum(t in x for x in texts) >= min_df][:8] or ranked[:3]
        terms = _dedupe_terms(terms)[:4]
        centroid = vecs[members.index].mean(axis=0)
        medoid = members.index[np.argmax(vecs[members.index] @ centroid)]
        rows.append(
            {
                "cluster": int(c),
                "size": len(members),
                "label": ", ".join(terms) if terms else members.loc[medoid, "clean"][:40],
                "terms": terms,
                "example": df.loc[medoid, "clean"],
                "questions": members["clean"].tolist(),
                "engagement": float(members["engagement"].sum()),
                "sources": sorted({str(x) for x in members["source"].tolist()}),
                "urls": [str(u) for u in members["url"].tolist() if str(u).startswith("http")][:5],
            }
        )
    return pd.DataFrame(rows).sort_values("size", ascending=False).reset_index(drop=True)


def _dedupe_terms(terms: list[str]) -> list[str]:
    out: list[str] = []
    for t in terms:
        if any(t in o or o in t for o in out):
            continue
        out.append(t)
    return out
