"""Task 2 - petition-derived question and short extractive answer with a citation per sentence.

No generative model is used: the answer is 3-5 sentences *copied from the retrieved passages*, so
every factual/legal statement has an exact source span.  Sentences are scored by similarity to the
question; at most two come from one passage; when a retrieved sentence limits or cuts against the
client's position it is labelled as such and kept, so the lawyer sees opposing material.
"""
from __future__ import annotations

import re

import numpy as np

from .corpus import sentence_spans
from .search import tokenize

LIMIT_CUES = re.compile(r"\b(accord and satisfaction|full and final|no claim|not entitled|cannot|could not|barred|"
                        r"estopped|precluded|not arbitrable|no dispute|waive[sd]?|abandon|bound by|discharge[sd]?)\b", re.I)
SUPPORT_CUES = re.compile(r"\b(coercion|undue influence|duress|under protest|not a bar|does not bar|not bar|"
                          r"arbitrable|genuine (?:claim|dispute)|economic pressure|involuntar\w*|fraud)\b", re.I)


def derive_petition_question(petition_text: str) -> dict:
    """Read the petition and turn its research request into a question (no typing needed).

    Uses the sentence 'requests research on whether X' and adds the disputed fact the petition gives
    (certificate demanded / not voluntary).  Falls back to the claim sentence if no request exists.
    """
    import unicodedata
    t = re.sub(r"\s+", " ", unicodedata.normalize("NFKC", petition_text))
    m = re.search(r"requests? research on whether (.+?)\.", t, re.I)
    if m:
        core = m.group(1).strip()
        # "a disputed no-dues certificate prevents further payment claims or arbitration"
        mm = re.match(r"(.+?)\s+(\w+?)s\s+(.+)$", core)   # crude 3rd-person verb -> base form
        if mm:
            q = f"Does {mm.group(1)} {mm.group(2)} {mm.group(3)}"
        else:
            q = f"Is it the case that {core}"
        ctx = []
        if re.search(r"demanded before release", t, re.I):
            ctx.append("the certificate was demanded before release of the remaining payment")
        if re.search(r"disputes that the certi\S* was voluntary", t, re.I):
            ctx.append("the contractor disputes that it was signed voluntarily")
        if ctx:
            q += " when " + " and ".join(ctx)
        q += "?"
        issue = core
    else:
        first = re.search(r"claims payment[^.]+\.", t)
        q = f"Can the petitioner recover the unpaid amount described here: {first.group(0) if first else t[:150]}?"
        issue = q
    return {"question": q, "main_issue": issue, "source_sentence": m.group(0) if m else None}


def _sent_vectors(sents, query, embedder):
    if embedder is not None:
        qv = embedder.encode([query], normalize_embeddings=True)[0]
        sv = embedder.encode([s for s, _, _ in sents], normalize_embeddings=True, batch_size=64)
        return sv @ qv
    qt = set(tokenize(query))
    return np.array([len(qt & set(tokenize(s))) / (len(qt) or 1) for s, _, _ in sents])


def build_answer(question: str, results: list[dict], embedder=None, n_passages: int = 5,
                 min_sentences: int = 3, max_sentences: int = 5, insufficient_threshold: float = 0.35) -> dict:
    """Pick 3-5 source sentences. Each carries a citation [n] -> (document_id, offsets)."""
    if not results:
        return {"answer": "The supplied sources returned no passages for this question, so it cannot be answered.",
                "sentences": [], "insufficient": True}
    sents = []
    for n, r in enumerate(results[:n_passages], 1):
        text = r["text"]
        for s, e in sentence_spans(text):
            st = text[s:e].strip()
            if 8 <= len(st.split()) <= 90:
                sents.append((st, n, (r["offset_start"] + s, r["offset_start"] + e)))
    if not sents:
        return {"answer": "Passages were found but contain no usable sentences.", "sentences": [], "insufficient": True}
    sc = _sent_vectors(sents, question, embedder)
    order = np.argsort(-sc)
    best = float(sc[order[0]])
    insufficient = best < (insufficient_threshold if embedder is not None else 0.3)
    chosen, per_passage = [], {}
    for i in order:
        st, n, span = sents[i]
        if per_passage.get(n, 0) >= 2 or any(st == c["text"] for c in chosen):
            continue
        chosen.append({"text": st, "cite": n, "score": float(sc[i]), "document_id": results[n - 1]["document_id"],
                       "passage_id": results[n - 1]["passage_id"], "offset_start": span[0], "offset_end": span[1],
                       "stance": "limits the claim" if LIMIT_CUES.search(st) else
                                 ("supports the claim" if SUPPORT_CUES.search(st) else "context")})
        per_passage[n] = per_passage.get(n, 0) + 1
        if len(chosen) >= max_sentences - 1:
            break
    # make sure opposing / limiting evidence is not dropped if it was retrieved
    if not any(c["stance"] == "limits the claim" for c in chosen):
        for i in order:
            st, n, span = sents[i]
            if LIMIT_CUES.search(st) and sc[i] > best * 0.6:
                chosen.append({"text": st, "cite": n, "score": float(sc[i]), "document_id": results[n - 1]["document_id"],
                               "passage_id": results[n - 1]["passage_id"], "offset_start": span[0],
                               "offset_end": span[1], "stance": "limits the claim"})
                break
    chosen = chosen[:max_sentences]
    if len(chosen) < min_sentences:
        insufficient = True
    lines = [f"{c['text']} [{c['cite']}]" for c in chosen]
    prefix = ("Caution: the retrieved passages only weakly match this question, so the supplied sources may not answer it. "
              if insufficient else "")
    return {"answer": prefix + " ".join(lines), "sentences": chosen, "insufficient": insufficient,
            "best_similarity": round(best, 3),
            "note": "Extractive answer: every sentence is copied from the cited passage. Stance labels are keyword-based "
                    "hints, not legal conclusions."}
