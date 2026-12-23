"""Task 3 - passage reranker: a pretrained cross-encoder (ms-marco-MiniLM-L-6-v2) fine-tuned on our
checked question-passage pairs.  Input: (question, passage) -> one relevance logit.  Higher = more
relevant; results are sorted by this score.

Training objective: binary cross-entropy on the 0/1 labels (pointwise), all encoder weights updated.
Method reference: Nogueira & Cho (2019) "Passage Re-ranking with BERT", arXiv:1901.04085.
"""
from __future__ import annotations

import json
import random
from pathlib import Path

import numpy as np

from .config import ART, RERANK_BASE

MAX_LEN = 320


class Reranker:
    def __init__(self, path: str | Path | None = None):
        import torch
        from transformers import AutoTokenizer, AutoModelForSequenceClassification
        src = str(path) if path else RERANK_BASE
        self.tok = AutoTokenizer.from_pretrained(src)
        self.model = AutoModelForSequenceClassification.from_pretrained(src, num_labels=1)
        self.model.eval()
        self.torch = torch

    def _enc(self, qs, ps):
        return self.tok(qs, ps, truncation="only_second", max_length=MAX_LEN, padding=True, return_tensors="pt")

    def score(self, question: str, passages: list[str], batch: int = 16) -> np.ndarray:
        out = []
        self.model.eval()
        with self.torch.no_grad():
            for i in range(0, len(passages), batch):
                enc = self._enc([question] * len(passages[i:i + batch]), passages[i:i + batch])
                out.append(self.model(**enc).logits.squeeze(-1).float().numpy())
        return np.concatenate(out) if out else np.zeros(0)

    def fit(self, rows: list[dict], epochs: int, lr: float, batch: int = 8, seed: int = 7, log=None):
        torch = self.torch
        random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
        opt = torch.optim.AdamW(self.model.parameters(), lr=lr, weight_decay=0.01)
        lossf = torch.nn.BCEWithLogitsLoss()
        idx = list(range(len(rows)))
        for ep in range(1, epochs + 1):
            random.shuffle(idx)
            self.model.train()
            tot = 0.0
            for b in range(0, len(idx), batch):
                bi = idx[b:b + batch]
                enc = self._enc([rows[i]["question"] for i in bi], [rows[i]["passage"] for i in bi])
                y = torch.tensor([float(rows[i]["label"]) for i in bi])
                loss = lossf(self.model(**enc).logits.squeeze(-1), y)
                loss.backward()
                opt.step(); opt.zero_grad()
                tot += loss.item() * len(bi)
            if log is not None:
                log.append({"epoch": ep, "train_bce": round(tot / len(idx), 4)})
        self.model.eval()
        return self

    def save(self, path):
        Path(path).mkdir(parents=True, exist_ok=True)
        self.model.save_pretrained(path)
        self.tok.save_pretrained(path)

    def rerank(self, question: str, results: list[dict]) -> list[dict]:
        s = self.score(question, [r["text"] for r in results])
        order = np.argsort(-s, kind="stable")
        out = []
        for new_rank, i in enumerate(order, 1):
            r = dict(results[i])
            r["hybrid_rank"] = results[i]["rank"]
            r["rerank_score"] = round(float(s[i]), 4)
            r["rank"] = new_rank
            out.append(r)
        return out


def mrr_at5_labelled(model: Reranker, rows: list[dict]) -> dict:
    """Validation: rank each held-out question's labelled passages, MRR@5 averaged over questions."""
    by_q: dict[str, list[dict]] = {}
    for r in rows:
        by_q.setdefault(r["question_id"], []).append(r)
    per = {}
    margins = []
    for qid, rs in by_q.items():
        s = model.score(rs[0]["question"], [r["passage"] for r in rs])
        order = np.argsort(-s)
        first = next((k + 1 for k, i in enumerate(order[:5]) if rs[i]["label"] == 1), None)
        per[qid] = 1.0 / first if first else 0.0
        pos = [s[i] for i in range(len(rs)) if rs[i]["label"] == 1]
        neg = [s[i] for i in range(len(rs)) if rs[i]["label"] == 0]
        margins.append(min(pos) - max(neg))
    return {"mrr@5": float(np.mean(list(per.values()))), "per_question": per,
            "mean_margin_min_pos_minus_max_neg": float(np.mean(margins))}


def load_pairs():
    p = Path(__file__).resolve().parent.parent / "training_data" / "relevance_pairs.jsonl"
    rows = [json.loads(l) for l in open(p, encoding="utf-8")]
    return [r for r in rows if r["role"] == "train"], [r for r in rows if r["role"] == "validation"]


def load_frozen(name="config_A"):
    p = ART / "reranker" / name
    if not p.exists():
        raise FileNotFoundError(f"Frozen reranker {name} not found. Run: python scripts/train_reranker.py")
    return Reranker(p)


def preferred_name() -> str:
    p = ART / "reranker" / "selection.json"
    return json.load(open(p, encoding="utf-8"))["preferred"] if p.exists() else "config_A"
