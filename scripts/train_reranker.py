"""Train, select and freeze the two reranker configurations (Task 3).

Configuration A (with hard negatives): all training rows.
Configuration B (ablation, ONE change): same rows minus the hard-negative rows (only relevant +
                easy negatives).  Base model, objective, seed and settings grid are identical.
Settings (learning rate x epochs) are chosen per configuration by validation MRR@5 averaged over
the held-out questions (tie-break: larger validation margin min(pos)-max(neg); then fewer epochs).
The preferred configuration is chosen on validation only.  Both are then retrained from the base
model on all training rows with their chosen settings and frozen to artifacts/reranker/config_A|B.
No public question, reference passage or public score is used here.

Run: python scripts/train_reranker.py
"""
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from vaidh.config import ART, RERANK_BASE
from vaidh.reranker import Reranker, load_pairs, mrr_at5_labelled

OUT = ART / "reranker"
OUT.mkdir(parents=True, exist_ok=True)
GRID = [(lr, ep) for lr in (1e-5, 3e-5) for ep in (1, 2, 3)]
SEED = 7

train, val = load_pairs()
configs = {"config_A": train, "config_B": [r for r in train if r["negative_type"] != "hard_negative"]}
log = {"base_model": RERANK_BASE, "objective": "pointwise binary cross-entropy", "seed": SEED,
       "train_rows": {k: len(v) for k, v in configs.items()}, "validation_rows": len(val),
       "validation_questions": sorted({r["question_id"] for r in val}), "grid": GRID, "runs": []}

zero = mrr_at5_labelled(Reranker(), val)
log["zero_shot_validation"] = zero
print("zero-shot validation", zero)

chosen = {}
for name, rows in configs.items():
    best = None
    for lr, ep in GRID:
        t = time.time()
        ep_log = []
        m = Reranker().fit(rows, epochs=ep, lr=lr, seed=SEED, log=ep_log)
        v = mrr_at5_labelled(m, val)
        rec = {"config": name, "lr": lr, "epochs": ep, "val_mrr@5": v["mrr@5"], "val_margin": round(v["mean_margin_min_pos_minus_max_neg"], 4),
               "val_per_question": v["per_question"], "epoch_log": ep_log, "seconds": round(time.time() - t, 1)}
        log["runs"].append(rec)
        print(rec, flush=True)
        key = (v["mrr@5"], v["mean_margin_min_pos_minus_max_neg"], -ep)
        if best is None or key > best[0]:
            best = (key, lr, ep, v)
    chosen[name] = {"lr": best[1], "epochs": best[2], "val_mrr@5": best[3]["mrr@5"],
                    "val_margin": round(best[3]["mean_margin_min_pos_minus_max_neg"], 4)}

pref = max(chosen, key=lambda k: (chosen[k]["val_mrr@5"], chosen[k]["val_margin"]))
log["chosen_settings"] = chosen
log["preferred"] = pref
log["preferred_reason"] = "highest validation MRR@5 (tie-break: validation margin)"

# retrain both from the base model with chosen settings, freeze
for name, rows in configs.items():
    s = chosen[name]
    ep_log = []
    m = Reranker().fit(rows, epochs=s["epochs"], lr=s["lr"], seed=SEED, log=ep_log)
    m.save(OUT / name)
    s["final_epoch_log"] = ep_log
    s["final_validation"] = mrr_at5_labelled(m, val)
    print("frozen", name, s)

json.dump(log, open(OUT / "training_log.json", "w", encoding="utf-8"), indent=2)
json.dump({"preferred": pref, "chosen": chosen, "frozen_before_public_evaluation": True,
           "frozen_at": time.strftime("%Y-%m-%d %H:%M:%S")}, open(OUT / "selection.json", "w", encoding="utf-8"), indent=2)
print("preferred:", pref)
