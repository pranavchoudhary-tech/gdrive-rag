"""Lightweight BM25 lexical scorer fused with FAISS dense cosine scores.

Pure-dense embeddings can miss exact needle-in-a-haystack terms like 'budget',
'SOP-SEC-014', or 'G7' buried inside repetitive handbook sections. Fusing BM25
keeps both semantic recall and exact identifier precision.
"""

from __future__ import annotations

import math
import re
from collections import Counter

from .store import FaissStore

TOKEN_RE = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*")
STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "were", "in", "on", "at", "to", "for",
    "of", "and", "or", "by", "with", "what", "when", "where", "how", "who", "our",
    "my", "we", "i", "do", "does", "did", "can", "if", "get", "any", "from", "be",
}


def tokenize(text: str) -> list[str]:
    out: list[str] = []
    for raw in TOKEN_RE.findall(text.lower()):
        if raw in STOPWORDS:
            continue
        out.append(raw)
        # Also split hyphenated codes like "sop-sec-014" so partial matches still score.
        if "-" in raw:
            out.extend(part for part in raw.split("-") if part and part not in STOPWORDS)
    return out


def bm25_scores(
    query: str,
    docs_tokens: list[list[str]],
    k1: float = 1.5,
    b: float = 0.75,
) -> list[float]:
    n = len(docs_tokens)
    if n == 0:
        return []
    q_tokens = tokenize(query)
    if not q_tokens:
        return [0.0] * n

    avg_len = sum(len(d) for d in docs_tokens) / n or 1.0
    df: Counter[str] = Counter()
    tfs: list[Counter[str]] = []
    for dt in docs_tokens:
        tf = Counter(dt)
        tfs.append(tf)
        for tok in tf:
            df[tok] += 1

    scores: list[float] = []
    for dt, tf in zip(docs_tokens, tfs):
        dl = len(dt)
        s = 0.0
        for qt in q_tokens:
            f = tf.get(qt, 0)
            if f == 0:
                continue
            idf = math.log((n - df[qt] + 0.5) / (df[qt] + 0.5) + 1.0)
            denom = f + k1 * (1.0 - b + b * dl / avg_len)
            s += idf * (f * (k1 + 1.0)) / denom
        scores.append(s)
    return scores


def hybrid_search(
    query: str,
    query_vec,
    store: FaissStore,
    top_k: int = 5,
    alpha: float = 0.65,
    filters: dict | None = None,
) -> list[dict]:
    """Return top_k chunks ranked by alpha*dense + (1-alpha)*normalized_bm25."""
    allowed = store.filtered_indices(filters)
    if not allowed:
        return []

    dense_all = dict(store.search_dense(query_vec, top_k=len(allowed), filters=filters))
    docs_toks = [
        tokenize(f"{store.chunks[i]['file_name']} {store.chunks[i]['section']} {store.chunks[i]['chunk_text']}")
        for i in allowed
    ]
    bm_list = bm25_scores(query, docs_toks)
    max_bm = max(bm_list) if bm_list else 0.0

    results = []
    for idx, bm in zip(allowed, bm_list):
        dense = dense_all.get(idx, 0.0)
        bm_norm = (bm / max_bm) if max_bm > 0 else 0.0
        combined = alpha * dense + (1.0 - alpha) * bm_norm if max_bm > 0 else dense
        results.append(
            {
                "chunk": store.chunks[idx],
                "score": float(combined),
                "dense_score": float(dense),
                "bm25_score": float(bm),
            }
        )

    results.sort(key=lambda r: r["score"], reverse=True)
    return results[:top_k]
