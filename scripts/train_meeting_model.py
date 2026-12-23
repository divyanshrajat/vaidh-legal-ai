"""Train / evaluate the meeting semantic-role classifier (Task 4).

1. INITIAL model  = pretrained MiniLM encoder + a freshly initialised 12-label head (seed 13),
   no training.  It predicts the 12 roles only through that random head, so it is a floor.
2. FINE-TUNED     = the same architecture, label mapping, spans and context rule, all weights
   updated on the 80 train meetings.  The number of epochs is chosen on the 10 dev meetings
   (best dev macro-F1); public_eval is never used for any choice.
3. Both are scored on the same 10 public_eval meetings: macro-F1 over the fixed 12 classes,
   per-class precision / recall / F1 / support.

Outputs (artifacts/meeting/): train_log.jsonl, report.json, predictions_initial.jsonl,
predictions_finetuned.jsonl; model in artifacts/meeting_model/best.
Run: python scripts/train_meeting_model.py [--epochs 5]
"""
import argparse
import json
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import numpy as np
import torch

from vaidh.config import ART, MEETING_BASE
from vaidh.meetings import LABELS, RoleModel, flatten, load_split, macro_report

ap = argparse.ArgumentParser()
ap.add_argument("--epochs", type=int, default=5)
ap.add_argument("--lr", type=float, default=5e-5)
ap.add_argument("--batch", type=int, default=16)
ap.add_argument("--seed", type=int, default=13)
args = ap.parse_args()

torch.set_num_threads(max(1, torch.get_num_threads()))
random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
OUT = ART / "meeting"; OUT.mkdir(parents=True, exist_ok=True)
MODEL_DIR = ART / "meeting_model" / "best"

train, dev, ev = load_split("train"), load_split("dev"), load_split("public_eval")
Xtr, ytr, _ = flatten(train)
Xdv, ydv, _ = flatten(dev)
Xev, yev, mev = flatten(ev)
print(f"spans train={len(Xtr)} dev={len(Xdv)} public_eval={len(Xev)}")
log = open(OUT / "train_log.jsonl", "w", encoding="utf-8")


def dump_preds(path, preds, probs):
    with open(path, "w", encoding="utf-8") as f:
        for m, t, p, pr in zip(mev, yev, preds, probs):
            f.write(json.dumps({**m, "gold": LABELS[t], "pred": LABELS[p], "confidence": round(float(pr[p]), 4)}) + "\n")


# ---------------------------------------------------------------- initial model
rm = RoleModel(None, init_seed=args.seed)
pr = rm.predict_proba(Xev)
init_preds = pr.argmax(-1).tolist()
init_report = macro_report(yev, init_preds)
dump_preds(OUT / "predictions_initial.jsonl", init_preds, pr)
init_dev = macro_report(ydv, rm.predict(Xdv))
print("initial public_eval macro-F1", init_report["macro_f1"], "dev", init_dev["macro_f1"])
log.write(json.dumps({"stage": "initial", "dev_macro_f1": init_dev["macro_f1"],
                      "public_eval_macro_f1": init_report["macro_f1"]}) + "\n")

# ---------------------------------------------------------------- fine-tune
model = rm.model
model.train()
opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
steps_per_epoch = (len(Xtr) + args.batch - 1) // args.batch
total = steps_per_epoch * args.epochs
sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / (0.1 * total)) * max(0.0, (total - s) / total))
best = -1.0
best_epoch = None
idx = list(range(len(Xtr)))
for ep in range(1, args.epochs + 1):
    random.shuffle(idx)
    model.train()
    t0, tot_loss = time.time(), 0.0
    for b in range(0, len(idx), args.batch):
        bi = idx[b:b + args.batch]
        enc = rm.encode([Xtr[i] for i in bi])
        labels = torch.tensor([ytr[i] for i in bi])
        loss = model(**enc, labels=labels).loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); sched.step(); opt.zero_grad()
        tot_loss += loss.item() * len(bi)
        if (b // args.batch) % 50 == 0:
            print(f"  epoch {ep} step {b // args.batch}/{steps_per_epoch} loss {loss.item():.3f}", flush=True)
    dev_rep = macro_report(ydv, rm.predict(Xdv))
    rec = {"stage": "epoch", "epoch": ep, "train_loss": round(tot_loss / len(idx), 4),
           "dev_macro_f1": dev_rep["macro_f1"], "dev_accuracy": dev_rep["accuracy"], "seconds": round(time.time() - t0, 1)}
    print(rec, flush=True)
    log.write(json.dumps(rec) + "\n"); log.flush()
    if dev_rep["macro_f1"] > best:
        best, best_epoch = dev_rep["macro_f1"], ep
        MODEL_DIR.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(MODEL_DIR); rm.tok.save_pretrained(MODEL_DIR)

# ---------------------------------------------------------------- final evaluation (frozen best)
ft = RoleModel(MODEL_DIR)
pr = ft.predict_proba(Xev)
ft_preds = pr.argmax(-1).tolist()
ft_report = macro_report(yev, ft_preds)
dump_preds(OUT / "predictions_finetuned.jsonl", ft_preds, pr)
report = {
    "base_model": MEETING_BASE, "labels_in_order": LABELS, "context_rule": "speaker+span | 2 spans before || 2 spans after",
    "selection": f"epoch chosen by best dev macro-F1 (epoch {best_epoch}, dev macro-F1 {best})",
    "hyperparameters": vars(args), "initial": init_report, "finetuned": ft_report,
    "initial_explained": "Pretrained encoder with a randomly initialised 12-label linear head (seed fixed); no training.",
}
json.dump(report, open(OUT / "report.json", "w", encoding="utf-8"), indent=2)
log.write(json.dumps({"stage": "final", "best_epoch": best_epoch, "public_eval_macro_f1_initial": init_report["macro_f1"],
                      "public_eval_macro_f1_finetuned": ft_report["macro_f1"]}) + "\n")
print("public_eval macro-F1 initial", init_report["macro_f1"], "-> fine-tuned", ft_report["macro_f1"])
for lab in LABELS:
    a, b = init_report["per_class"][lab], ft_report["per_class"][lab]
    print(f"{lab:22s} support {b['support']:3d}  F1 {a['f1']:.3f} -> {b['f1']:.3f}  (P {b['precision']:.3f} R {b['recall']:.3f})")
