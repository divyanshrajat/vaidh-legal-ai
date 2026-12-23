"""Task 5 - client separation, per-client caches, structured failures.

Rules
- A matter (client folder) sees: shared public law + its own private files.  Nothing else.
- Meeting transcripts, generated minutes and cached model outputs are stored under
  artifacts/cache/<matter>/ and are read only through `read_cache(matter, ...)`, which refuses any
  other matter.  Client A's meeting (public_eval split) is still private A evidence.
- Cache keys include the matter AND the exact document versions (sha256) used, so selecting a
  corrected copy or switching client can never reuse a stale answer.
- Every pipeline step runs inside `step()`, which turns an exception into a structured error that
  names the failed step, so the UI can show a limited result instead of inventing one.
"""
from __future__ import annotations

import hashlib
import json
import re
import time
import traceback
from contextlib import contextmanager

from .config import ART, PUBLIC, ROOT
from .ingest import Registry
from .review import extract_payment_fields, sentences

MEETING_OWNERS = {"matter-a": "data/meetings/client_a_meeting.txt"}   # private meeting evidence per client
CACHE = ART / "cache"


class AccessDenied(PermissionError):
    pass


def meeting_for(matter: str | None) -> str | None:
    return MEETING_OWNERS.get(matter)


def check_access(owner: str, matter: str | None):
    if owner not in (PUBLIC, matter):
        raise AccessDenied(f"'{owner}' material is not available in client folder '{matter}'.")


def cache_key(matter: str, kind: str, version_shas: list[str]) -> str:
    h = hashlib.sha256(("|".join([matter, kind] + sorted(version_shas))).encode()).hexdigest()[:16]
    return f"{kind}-{h}"


def write_cache(matter: str, key: str, obj) -> None:
    d = CACHE / matter
    d.mkdir(parents=True, exist_ok=True)
    json.dump({"matter": matter, "key": key, "saved_at": time.time(), "data": obj}, open(d / f"{key}.json", "w", encoding="utf-8"),
              ensure_ascii=False)


def read_cache(matter: str, owner_matter: str, key: str):
    """owner_matter = the folder whose cache is being requested. Refused unless it is the current one."""
    check_access(owner_matter, matter)
    p = CACHE / owner_matter / f"{key}.json"
    if not p.exists():
        return None
    obj = json.load(open(p, encoding="utf-8"))
    if obj["matter"] != matter:     # defence in depth
        raise AccessDenied("cache entry belongs to another client")
    return obj["data"]


# ----------------------------------------------------------------------------- structured failures

class StepFailed(RuntimeError):
    def __init__(self, step, err, trace):
        super().__init__(f"{step}: {err}")
        self.info = {"ok": False, "failed_step": step, "error_type": type(err).__name__, "message": str(err),
                     "trace_tail": trace[-1200:], "time": time.strftime("%H:%M:%S")}


@contextmanager
def step(name: str, trace_log: list | None = None):
    t = time.time()
    try:
        yield
        if trace_log is not None:
            trace_log.append({"step": name, "ok": True, "ms": round((time.time() - t) * 1000, 1)})
    except Exception as e:   # noqa: BLE001 - we want every failure reported, not swallowed
        if trace_log is not None:
            trace_log.append({"step": name, "ok": False, "error": f"{type(e).__name__}: {e}"})
        raise StepFailed(name, e, traceback.format_exc()) from e


# ----------------------------------------------------------------------------- invoice question (scope check)

def invoice_answer(reg: Registry, matter: str, invoice: str = "INV-2026-017") -> dict:
    """'What amount and payment date do my documents state for <invoice>?'  Uses only the selected
    client's current private documents (plus public law, which has nothing on private invoices)."""
    rows = []
    for v in reg.visible(matter):
        if v.owner != matter:
            continue
        if reg.current.get(v.document_id) != v.version_id:
            continue
        text = v.page_text(min(v.pages))
        if invoice not in text:
            continue
        f = extract_payment_fields(reg, v)
        rows.append({"document_id": v.document_id, "version_id": v.version_id, "speaker": f["speaker"],
                     "amount_paid": f["fields"]["amount_paid"], "payment_date": f["fields"]["payment_date"],
                     "status": f["fields"]["payment_status"]})
    lines = []
    for r in rows:
        amt = r["amount_paid"].get("text") or "no amount stated"
        dt = r["payment_date"].get("text") or "no payment date stated (missing)"
        lines.append(f"{r['speaker']['party']} ({r['document_id']} {r['version_id']}) says {amt} paid; date: {dt}.")
    answer = " ".join(lines) if lines else f"No document in folder {matter} mentions {invoice}."
    return {"matter": matter, "invoice": invoice, "answer": answer, "rows": rows,
            "note": "These are party statements, not verified payments."}


def leak_check(text: str, other_matter_markers: list[str]) -> list[str]:
    return [m for m in other_matter_markers if m in text]


PRIVATE_MARKERS = {"matter-a": ["A-CEDAR-741", "TXN-CEDAR-17", "Aster Components", "Horizon Assemblies"],
                   "matter-b": ["B-LOTUS-963", "Malabar Trading", "Coastal Devices", "210,000"]}
