"""Task 4 (part 2) - contextual semantic-role classifier for legal meeting spans + Client A minutes.

Model: a compact pretrained transformer (MiniLM, 6 layers, 384 hidden) with a 12-label
classification head (AutoModelForSequenceClassification).
Input for one span (context rule, identical for the initial and fine-tuned model):
    text_a = "<speaker>: <span text>"
    text_b = "before: <previous 2 spans with speakers> || after: <next 2 spans with speakers>"
Neighbouring spans come from the full transcript loaded through the row's source_file, so the model
can tell e.g. "by 10 April 2026." (DEADLINE after an action) from a historical date (FACT), or
"Agreed." after a proposal.  Gold labels, origin and split are never model inputs.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

from .config import MEETINGS, ROOT, ART, MEETING_BASE

LABELS = [l["name"] for l in json.load(open(MEETINGS / "label_schema.json", encoding="utf-8"))["labels"]]
L2I = {l: i for i, l in enumerate(LABELS)}
CTX = 2          # spans of context on each side
MAX_LEN = 192


def load_split(split: str) -> list[dict]:
    rows = [json.loads(l) for l in open(MEETINGS / f"{split}.jsonl", encoding="utf-8")]
    for r in rows:
        tr = (ROOT / r["source_file"]).read_text(encoding="utf-8")
        r["transcript"] = tr
        for sp in r["spans"]:
            assert tr[sp["offset_start"]:sp["offset_end"]] == sp["text"], (r["meeting_id"], sp["span_id"])
    return rows


def span_inputs(meeting: dict) -> list[tuple[str, str]]:
    sp = meeting["spans"]
    out = []
    for i, s in enumerate(sp):
        before = " ".join(f"{x['speaker']}: {x['text']}" for x in sp[max(0, i - CTX):i])
        after = " ".join(f"{x['speaker']}: {x['text']}" for x in sp[i + 1:i + 1 + CTX])
        out.append((f"{s['speaker']}: {s['text']}", f"before: {before} || after: {after}"))
    return out


def flatten(rows):
    X, y, meta = [], [], []
    for r in rows:
        for (a, b), s in zip(span_inputs(r), r["spans"]):
            X.append((a, b))
            y.append(L2I[s["label"]])
            meta.append({"meeting_id": r["meeting_id"], "span_id": s["span_id"], "text": s["text"],
                         "speaker": s["speaker"], "offset_start": s["offset_start"], "offset_end": s["offset_end"]})
    return X, y, meta


def macro_report(y_true, y_pred) -> dict:
    per = {}
    for i, lab in enumerate(LABELS):
        tp = sum(1 for t, p in zip(y_true, y_pred) if t == i and p == i)
        fp = sum(1 for t, p in zip(y_true, y_pred) if t != i and p == i)
        fn = sum(1 for t, p in zip(y_true, y_pred) if t == i and p != i)
        P = tp / (tp + fp) if tp + fp else 0.0
        R = tp / (tp + fn) if tp + fn else 0.0
        F = 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else 0.0
        per[lab] = {"precision": round(P, 4), "recall": round(R, 4), "f1": round(F, 4), "support": tp + fn,
                    "tp": tp, "fp": fp, "fn": fn}
    macro = sum(v["f1"] for v in per.values()) / len(LABELS)
    acc = sum(1 for t, p in zip(y_true, y_pred) if t == p) / len(y_true)
    return {"macro_f1": round(macro, 4), "accuracy": round(acc, 4), "n_spans": len(y_true), "per_class": per}


# ----------------------------------------------------------------------------- model wrapper

class RoleModel:
    def __init__(self, path: str | Path | None = None, init_seed: int = 13):
        import torch
        from transformers import AutoTokenizer, AutoModelForSequenceClassification
        torch.manual_seed(init_seed)
        src = str(path) if path else MEETING_BASE
        self.tok = AutoTokenizer.from_pretrained(src)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            src, num_labels=len(LABELS), id2label=dict(enumerate(LABELS)), label2id=L2I)
        self.model.eval()

    def encode(self, X):
        return self.tok([a for a, _ in X], [b for _, b in X], truncation="only_second", max_length=MAX_LEN,
                        padding=True, return_tensors="pt")

    def predict_proba(self, X, batch=64):
        import torch
        probs = []
        self.model.eval()
        with torch.no_grad():
            for i in range(0, len(X), batch):
                enc = self.encode(X[i:i + batch])
                probs.append(torch.softmax(self.model(**enc).logits, -1))
        return torch.cat(probs).numpy()

    def predict(self, X):
        return self.predict_proba(X).argmax(-1).tolist()


def load_finetuned() -> RoleModel:
    p = ART / "meeting_model" / "best"
    if not p.exists():
        raise FileNotFoundError("Fine-tuned meeting model not found. Run: python scripts/train_meeting_model.py")
    return RoleModel(p)


# ----------------------------------------------------------------------------- minutes

NEG_DECISION = re.compile(r"\b(have not agreed|not agreed|no one is authori[sz]ed|cancel\w*|withdraw\w*|will not|won't|"
                          r"no longer|drop(?:ped)?|defer\w*|put on hold|keep .* for review)\b", re.I)
NOT_STATED = re.compile(r"\b(not assigned|unassigned|have not assigned|no one|not set a deadline|no deadline|"
                        r"not agreed a deadline|no agreed date|without a deadline)\b", re.I)
DOC_WORDS = re.compile(r"\b(copy|statement|certificate|records?|advice|deed|invoice|document|letter|note|table|receipt)\b", re.I)
DATE_WORDS = re.compile(r"\b(\d{1,2}\s+(?:January|February|March|April|May|June|July|August|September|October|"
                        r"November|December)|Monday|Tuesday|Wednesday|Thursday|Friday|Saturday|Sunday|tomorrow|"
                        r"next week|\d{1,2}(?:\.\d{2})?\s?(?:a\.m\.|p\.m\.|am|pm)|end of|today)\b", re.I)
DEADLINE_CUE = re.compile(r"^\s*(by|before|within|no later than|until|on or before)\b|\b(due|deadline|by)\b", re.I)
NAME_CALL = re.compile(r"^([A-Z][a-z]+),\s+(?:please|can you|could you|would you)\b")


def build_minutes(meeting: dict, pred_labels: list[str], probs=None) -> dict:
    """Turn predicted roles into structured minutes.  Rules only *read* the predicted role and the
    span text; every item keeps span_id + offsets so the UI can open the transcript at that point.
    Assignees/deadlines are filled only when stated; otherwise the literal string 'not stated'."""
    spans = meeting["spans"]
    people = sorted({s["speaker"] for s in spans})
    item = lambda s, lab: {"span_id": s["span_id"], "speaker": s["speaker"], "text": s["text"], "role": lab,
                           "offset_start": s["offset_start"], "offset_end": s["offset_end"]}
    M = {"statements": [], "decisions": [], "actions": [], "suggestions_not_commitments": [],
         "documents_required_or_status": [], "risks": [], "dates": [], "open_questions": [], "legal_points": []}
    M["needs_review"] = []
    actions = []
    for i, (s, lab) in enumerate(zip(spans, pred_labels)):
        it = item(s, lab)
        # downstream sanity rules: the predicted role is kept and shown, but a minute line is only
        # written where the text can carry it; otherwise the span goes to 'needs review'.
        if lab in ("DEADLINE", "SCHEDULED_EVENT") and not (DATE_WORDS.search(s["text"]) and
                                                          (lab == "SCHEDULED_EVENT" or DEADLINE_CUE.search(s["text"]))):
            it["why"] = f"predicted {lab} but the span states no future time limit"
            M["needs_review"].append(it)
            continue
        if lab == "ACTION_ITEM" and re.match(r"\s*Decision\s*:", s["text"]):
            it["why"] = "predicted ACTION_ITEM but the speaker labels it 'Decision:'"
            M["needs_review"].append(it)
            lab = "DECISION"
            it = item(s, lab)
        if lab == "FACT":
            M["statements"].append(it)
        elif lab == "DECISION":
            it["status"] = "negative / cancelled / deferred" if NEG_DECISION.search(s["text"]) else "agreed"
            M["decisions"].append(it)
        elif lab == "RECOMMENDATION":
            M["suggestions_not_commitments"].append(it)
        elif lab == "DOCUMENT_STATUS":
            M["documents_required_or_status"].append(it)
        elif lab == "RISK":
            M["risks"].append(it)
        elif lab in ("DEADLINE", "SCHEDULED_EVENT"):
            M["dates"].append(it)
        elif lab == "OPEN_QUESTION":
            M["open_questions"].append(it)
        elif lab in ("LEGAL_REFERENCE", "LEGAL_INTERPRETATION"):
            M["legal_points"].append(it)
        elif lab == "ACTION_ITEM":
            actions.append((i, it))

    for i, it in actions:
        s = spans[i]
        t = s["text"]
        # --- who owns it?  only when the transcript says so
        owner = "not stated"
        m = NAME_CALL.match(t)
        if m and m.group(1) in people:
            owner = m.group(1)
        elif re.search(r"\bI(?:'ll| will| accept| shall)\b", t):
            owner = s["speaker"]
        elif re.match(r"^\s*We\b", t) and not re.search(r"\bsomeone\b", t, re.I):
            owner = "team (no individual named)"
        # an "I accept that action" span confirms the previous assignment
        # --- deadline: adjacent DEADLINE span in the same turn
        deadline = "not stated"
        for j in (i + 1, i + 2):
            if j < len(spans) and pred_labels[j] == "DEADLINE" and spans[j]["turn_id"] == s["turn_id"]:
                deadline = spans[j]["text"].strip().rstrip(".")
                it["deadline_span_id"] = spans[j]["span_id"]
                break
        # --- explicit "not assigned / no deadline" statements shortly after keep fields unknown
        for j in range(i + 1, min(i + 4, len(spans))):
            if spans[j]["turn_id"] == s["turn_id"] and NOT_STATED.search(spans[j]["text"]):
                it["explicitly_unassigned_note"] = spans[j]["text"]
                if re.search(r"person|assign", spans[j]["text"], re.I):
                    owner = "not stated"
        it["owner"] = owner
        it["deadline"] = deadline
        # cancelled later?  a later DECISION in the meeting that negates the same object
        key = set(re.findall(r"[a-z]{5,}", t.lower())) - {"will", "please", "prepare", "should", "would"}
        for d in M["decisions"]:
            if d["status"].startswith("negative") and spans.index(next(x for x in spans if x["span_id"] == d["span_id"])) > i:
                if len(key & set(re.findall(r"[a-z]{5,}", d["text"].lower()))) >= 2:
                    it["later_change"] = f"See {d['span_id']}: {d['text']}"
        if DOC_WORDS.search(t) and re.search(r"\b(collect|ask for|request|obtain|send|copy|readable)\b", t, re.I):
            M["documents_required_or_status"].append({**item(s, "ACTION_ITEM"), "note": "document requested"})
        M["actions"].append(it)
    M["meeting_id"] = meeting["meeting_id"]
    M["meeting_date"] = meeting.get("meeting_date")
    M["note"] = ("Generated from predicted roles. Assertions stay attributed to their speaker; 'not stated' means the "
                 "transcript gives no owner/deadline. Suggestions are not turned into tasks.")
    return M
