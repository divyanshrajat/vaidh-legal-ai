"""Split the supplied legal library into overlapping passages, keeping exact character offsets.

Splitting rule (why): legal paragraphs often depend on the sentence before them ("In that view of
the matter...").  We therefore cut on *sentence* boundaries (never mid-sentence), build windows of
about CHUNK_WORDS words, and start the next window half-way through the previous one.  Any
reference span shorter than half a window is therefore fully inside at least one passage, and a
paragraph keeps the sentences around it.  The supplied text is never re-cleaned: a passage is
always text[offset_start:offset_end] of its record.
"""
from __future__ import annotations

import json
import re
from functools import lru_cache

from .config import CORPUS, SPLITS, CHUNK_WORDS, CHUNK_STRIDE, ART

ABBREV = {"s", "ss", "no", "nos", "rs", "vs", "v", "i.e", "e.g", "viz", "cl", "art", "arts", "sec", "para",
          "paras", "ltd", "co", "pvt", "mr", "mrs", "dr", "hon'ble", "j", "jj", "air", "scc", "st", "u.p",
          "anr", "ors", "etc", "cf", "p", "pp", "vol", "ed", "rule", "o", "r"}


def sentence_spans(text: str) -> list[tuple[int, int]]:
    """Return (start, end) of sentences.  Splits after . ? ! ; or a blank line, but not after
    common legal abbreviations (s. 74, Rs., No., v., i.e.) or inside numbers (1.2)."""
    spans, start = [], 0
    for m in re.finditer(r"(?<=[.?!])[\"')\]]*\s+|\n\s*\n", text):
        end = m.start()
        piece = text[start:end]
        if m.group(0).startswith("\n") is False:
            last = re.search(r"([A-Za-z.'’]+)\.$", piece)
            if last and last.group(1).lower().rstrip(".") in ABBREV:
                continue
            if re.search(r"\b[A-Z]\.$", piece):          # initials: "K. Venkataswami"
                continue
            nxt = text[m.end():m.end() + 1]
            if nxt and nxt.islower():                      # "... s. 74 reasonable" style
                continue
        if text[start:end].strip():
            spans.append((start, end))
        start = m.end()
    if text[start:].strip():
        spans.append((start, len(text)))
    # trim leading whitespace; cut run-on "sentences" (>200 words, e.g. tables) at whitespace
    out = []
    for s, e in spans:
        while s < e and text[s].isspace():
            s += 1
        ws = [m.start() for m in re.finditer(r"\s+", text[s:e])]
        while len(ws) > 200:
            cut = s + ws[150]
            out.append((s, cut))
            s = cut
            while s < e and text[s].isspace():
                s += 1
            ws = [m.start() for m in re.finditer(r"\s+", text[s:e])]
        out.append((s, e))
    return out


def chunk_document(doc: dict) -> list[dict]:
    text = doc["text"]
    sents = sentence_spans(text)
    words = [len(text[s:e].split()) for s, e in sents]
    passages, i, n = [], 0, len(sents)
    while i < n:
        j, w = i, 0
        while j < n and (w < CHUNK_WORDS or j == i):
            w += words[j]
            j += 1
        s, e = sents[i][0], sents[j - 1][1]
        passages.append({"start": s, "end": e, "words": w})
        if j >= n:
            break
        # next window starts about half-way (by words) through this one
        target, acc, k = w * CHUNK_STRIDE, 0, i
        while k < j - 1 and acc + words[k] <= target:
            acc += words[k]
            k += 1
        i = max(k, i + 1)
    out = []
    for idx, p in enumerate(passages):
        page = None
        for pm in doc.get("page_map") or []:
            if pm["offset_start"] <= p["start"] < pm["offset_end"] + 2:
                page = pm["page"]
        out.append({
            "passage_id": f"{doc['document_id']}#p{idx:04d}", "document_id": doc["document_id"],
            "offset_start": p["start"], "offset_end": p["end"], "words": p["words"],
            "text": text[p["start"]:p["end"]], "court": doc.get("court"), "decision_date": doc.get("decision_date"),
            "document_type": doc.get("document_type"), "title": doc.get("title"), "page": page,
            "original_pdf": doc.get("original_pdf"), "case_family_id": doc.get("case_family_id"),
        })
    return out


@lru_cache(maxsize=1)
def load_documents() -> dict[str, dict]:
    return {d["document_id"]: d for d in (json.loads(l) for l in open(CORPUS, encoding="utf-8"))}


@lru_cache(maxsize=1)
def load_splits() -> dict[str, dict]:
    return {s["document_id"]: s for s in (json.loads(l) for l in open(SPLITS, encoding="utf-8"))}


@lru_cache(maxsize=1)
def load_passages() -> list[dict]:
    path = ART / "passages.jsonl"
    if path.exists():
        return [json.loads(l) for l in open(path, encoding="utf-8")]
    ps = [p for d in load_documents().values() for p in chunk_document(d)]
    with open(path, "w", encoding="utf-8") as f:
        for p in ps:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")
    return ps


def coverage() -> dict:
    docs = load_documents()
    ps = load_passages()
    covered = {p["document_id"] for p in ps}
    return {"records": len(docs), "records_with_passages": len(covered),
            "source_words": sum(d["word_count"] for d in docs.values()),
            "source_words_in_indexed_records": sum(docs[d]["word_count"] for d in covered),
            "passages": len(ps)}
