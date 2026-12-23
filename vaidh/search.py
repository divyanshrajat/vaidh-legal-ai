"""Task 2 - Sparse (BM25), Dense (MiniLM embeddings) and Hybrid (reciprocal-rank fusion) search
over every passage of all 244 records, with court / date / document-type filters.

Filter policy for missing metadata (explained in the UI):
- a court filter keeps only records whose court equals the filter; statutory extracts have court=None
  and are therefore excluded *when a court filter is set* (the filter asks for a court's decisions);
- a decision_date_to filter keeps records dated on/before the date; undated records (statutes) are
  excluded only when that filter is set;
- filters that are null are not applied, so Q09 (no court/date filter) still reaches the statute.
"""
from __future__ import annotations

import math
import re
import time
from collections import Counter

import numpy as np
from scipy import sparse

from .config import ART, EMBED_MODEL, RRF_K
from .corpus import load_passages, coverage

STOP = set("""a an the of to in on at for by with from and or but if is are was were be been being as that this these those
it its which who whom whose what when where why how not no nor than then so such into upon under over any all
each other there their they them he she his her we our you your i me my do does did done have has had shall
will would may might can could should must also only very said""".split())
STOP -= {"not", "no"}   # negation can matter in legal questions


def tokenize(text: str) -> list[str]:
    toks = re.findall(r"[a-z0-9]+", text.lower())
    return [light_stem(t) for t in toks if t not in STOP and len(t) > 1 or t.isdigit()]


def light_stem(t: str) -> str:
    for suf in ("ations", "ation", "ments", "ment", "ings", "ing", "ies", "ed", "es", "s"):
        if len(t) > len(suf) + 3 and t.endswith(suf):
            return t[: -len(suf)] + ("y" if suf == "ies" else "")
    return t


# ----------------------------------------------------------------------------- filters

def passes_filters(p: dict, q: dict) -> bool:
    court = q.get("court")
    if court and p.get("court") != court:
        return False
    dt = q.get("decision_date_to")
    if dt and (not p.get("decision_date") or p["decision_date"] > dt):
        return False
    dtype = q.get("document_type")
    if dtype and p.get("document_type") != dtype:
        return False
    return True


def filter_mask(passages, q) -> np.ndarray:
    return np.array([passes_filters(p, q) for p in passages], dtype=bool)


# ----------------------------------------------------------------------------- sparse

class SparseIndex:
    """BM25 (k1=1.5, b=0.75).  `mode='matrix'` precomputes the BM25 weight of every term in every
    passage as one sparse matrix, so a query is one sparse row-slice + sum (fast).  `mode='loop'`
    is the straightforward per-passage Python loop kept as the Task 5 'before' baseline."""

    def __init__(self, passages, k1=1.5, b=0.75, mode="matrix"):
        self.mode = mode
        self.k1, self.b = k1, b
        self.docs_tokens = [tokenize(p["text"]) for p in passages]
        self.N = len(passages)
        self.lens = np.array([len(t) for t in self.docs_tokens], dtype=np.float32)
        self.avgdl = float(self.lens.mean())
        df = Counter()
        for toks in self.docs_tokens:
            df.update(set(toks))
        self.vocab = {t: i for i, t in enumerate(sorted(df))}
        self.idf = np.zeros(len(self.vocab), dtype=np.float32)
        for t, i in self.vocab.items():
            self.idf[i] = math.log(1 + (self.N - df[t] + 0.5) / (df[t] + 0.5))
        if mode == "matrix":
            rows, cols, vals = [], [], []
            for r, toks in enumerate(self.docs_tokens):
                tf = Counter(toks)
                norm = self.k1 * (1 - self.b + self.b * self.lens[r] / self.avgdl)
                for t, c in tf.items():
                    i = self.vocab[t]
                    rows.append(r); cols.append(i)
                    vals.append(self.idf[i] * c * (self.k1 + 1) / (c + norm))
            # store term-major (CSC) so a query reads only its own terms' columns
            self.W = sparse.csc_matrix((vals, (rows, cols)), shape=(self.N, len(self.vocab)), dtype=np.float32)
            self.docs_tokens = None          # free memory: the matrix holds everything needed
        else:
            self.tfs = [Counter(t) for t in self.docs_tokens]

    def scores(self, query: str) -> np.ndarray:
        qt = [t for t in tokenize(query) if t in self.vocab]
        if not qt:
            return np.zeros(self.N, dtype=np.float32)
        if self.mode == "matrix":
            cols = [self.vocab[t] for t in qt]
            return np.asarray(self.W[:, cols].sum(axis=1)).ravel()
        out = np.zeros(self.N, dtype=np.float32)
        for r, tf in enumerate(self.tfs):
            norm = self.k1 * (1 - self.b + self.b * self.lens[r] / self.avgdl)
            s = 0.0
            for t in qt:
                c = tf.get(t)
                if c:
                    s += self.idf[self.vocab[t]] * c * (self.k1 + 1) / (c + norm)
            out[r] = s
        return out


# ----------------------------------------------------------------------------- dense

class ModelUnavailable(RuntimeError):
    pass


_EMB_MODEL = None


def get_embedder():
    global _EMB_MODEL
    if _EMB_MODEL is None:
        try:
            from sentence_transformers import SentenceTransformer
            _EMB_MODEL = SentenceTransformer(EMBED_MODEL, device="cpu")
        except Exception as e:   # no internet on first run, missing files, etc.
            raise ModelUnavailable(f"Dense embedding model '{EMBED_MODEL}' could not be loaded: {e}") from e
    return _EMB_MODEL


class DenseIndex:
    def __init__(self, passages, path=ART / "dense_emb.npy"):
        if path.exists():
            self.E = np.load(path)
            if self.E.shape[0] != len(passages):
                raise RuntimeError("dense index is stale; delete artifacts/dense_emb.npy and rebuild")
        else:
            model = get_embedder()
            texts = [p["text"] for p in passages]
            self.E = model.encode(texts, batch_size=64, show_progress_bar=True, normalize_embeddings=True,
                                  convert_to_numpy=True).astype(np.float32)
            np.save(path, self.E)

    def scores(self, query: str) -> np.ndarray:
        q = get_embedder().encode([query], normalize_embeddings=True, convert_to_numpy=True)[0]
        return self.E @ q


# ----------------------------------------------------------------------------- engine

class SearchEngine:
    def __init__(self, sparse_mode="matrix", load_dense=True):
        self.passages = load_passages()
        self.pid_index = {p["passage_id"]: i for i, p in enumerate(self.passages)}
        t = time.time()
        self.sparse = SparseIndex(self.passages, mode=sparse_mode)
        self.build_seconds = {"sparse": round(time.time() - t, 2)}
        self.dense = None
        self.dense_error = None
        if load_dense:
            try:
                t = time.time()
                self.dense = DenseIndex(self.passages)
                self.build_seconds["dense"] = round(time.time() - t, 2)
            except Exception as e:
                self.dense_error = str(e)

    def coverage(self) -> dict:
        c = coverage()
        return {"sparse": {"records": c["records_with_passages"], "words": c["source_words_in_indexed_records"],
                           "passages": c["passages"]},
                "dense": ({"records": c["records_with_passages"], "words": c["source_words_in_indexed_records"],
                           "passages": int(self.dense.E.shape[0]), "model": EMBED_MODEL}
                          if self.dense is not None else {"error": self.dense_error}),
                "hybrid": "reuses both indexes (no separate index)"}

    def _rank(self, scores: np.ndarray, mask: np.ndarray, k: int):
        s = np.where(mask, scores, -np.inf)
        k = min(k, int(mask.sum()))
        if k <= 0:
            return []
        idx = np.argpartition(-s, k - 1)[:k]
        idx = idx[np.argsort(-s[idx])]
        return [(int(i), float(s[i])) for i in idx if np.isfinite(s[i])]

    def search(self, query: str, method: str = "hybrid", filters: dict | None = None, k: int = 20,
               depth: int = 100) -> list[dict]:
        filters = filters or {}
        mask = filter_mask(self.passages, filters)
        if method == "sparse":
            ranked = self._rank(self.sparse.scores(query), mask, k)
            return self._pack(ranked, method)
        if method == "dense":
            if self.dense is None:
                raise ModelUnavailable(self.dense_error or "dense index unavailable")
            return self._pack(self._rank(self.dense.scores(query), mask, k), method)
        if method == "hybrid":
            sp = self._rank(self.sparse.scores(query), mask, depth)
            if self.dense is None:
                raise ModelUnavailable(self.dense_error or "dense index unavailable")
            de = self._rank(self.dense.scores(query), mask, depth)
            fused: dict[int, float] = {}
            parts: dict[int, dict] = {}
            for name, lst in (("sparse", sp), ("dense", de)):
                for r, (i, sc) in enumerate(lst, 1):
                    fused[i] = fused.get(i, 0.0) + 1.0 / (RRF_K + r)
                    parts.setdefault(i, {})[f"{name}_rank"] = r
            order = sorted(fused.items(), key=lambda x: -x[1])[:k]
            out = self._pack(order, "hybrid")
            for o, (i, _) in zip(out, order):
                o.update(parts[i])
            return out
        raise ValueError(method)

    def _pack(self, ranked, method):
        out = []
        for r, (i, sc) in enumerate(ranked, 1):
            p = self.passages[i]
            out.append({"rank": r, "score": round(sc, 5), "method": method, "passage_id": p["passage_id"],
                        "document_id": p["document_id"], "offset_start": p["offset_start"],
                        "offset_end": p["offset_end"], "text": p["text"], "title": p["title"],
                        "court": p["court"], "decision_date": p["decision_date"],
                        "document_type": p["document_type"], "page": p["page"], "idx": i})
        return out


# ----------------------------------------------------------------------------- evaluation helpers

def overlap(a0, a1, b0, b1):
    return max(0, min(a1, b1) - max(a0, b0))


MATCH_RULE = ("passage match: same document_id (same supplied text version) AND character overlap >= 50% of "
              "min(reference span length, passage length); each reference counted once; MRR uses the rank "
              "of the first passage that matches any reference.")


def matches(result: dict, ref: dict) -> bool:
    if result["document_id"] != ref["document_id"]:
        return False
    ov = overlap(result["offset_start"], result["offset_end"], ref["offset_start"], ref["offset_end"])
    need = 0.5 * min(ref["offset_end"] - ref["offset_start"], result["offset_end"] - result["offset_start"])
    return ov >= need


def recall_mrr_at_k(results: list[dict], refs: list[dict], k: int = 5) -> dict:
    top = results[:k]
    found = set()
    first = None
    for r_i, res in enumerate(top, 1):
        for j, ref in enumerate(refs):
            if matches(res, ref):
                found.add(j)
                if first is None:
                    first = r_i
    return {"recall@5": len(found) / len(refs) if refs else 0.0,
            "mrr@5": 1.0 / first if first else 0.0, "first_relevant_rank": first}


def doc_recall_mrr_at_k(results: list[dict], refs: list[dict], k: int = 5) -> dict:
    """Secondary, document-level rule: deduplicate document_ids in rank order, take the first k."""
    docs = []
    for r in results:
        if r["document_id"] not in docs:
            docs.append(r["document_id"])
    docs = docs[:k]
    ref_docs = {r["document_id"] for r in refs}
    first = next((i + 1 for i, d in enumerate(docs) if d in ref_docs), None)
    return {"doc_recall@5": len(ref_docs & set(docs)) / len(ref_docs), "doc_mrr@5": 1.0 / first if first else 0.0}
