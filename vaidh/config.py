"""Central paths and settings. All paths are relative to the project root (the student-pack folder)."""
from pathlib import Path
import os

ROOT = Path(os.environ.get("VAIDH_ROOT", Path(__file__).resolve().parent.parent))
DATA = ROOT / "data"
ART = ROOT / "artifacts"          # indexes, models, logs, predictions
TRAIN_DATA = ROOT / "training_data"
ART.mkdir(exist_ok=True)

CORPUS = DATA / "clean_corpus" / "documents.jsonl"
SPLITS = DATA / "clean_corpus" / "splits.jsonl"
QUERIES = DATA / "evaluation" / "retrieval_queries.jsonl"
REFERENCES = DATA / "evaluation" / "retrieval_reference_passages.jsonl"
MANIFEST = DATA / "document_manifest.json"
REQUIRED = DATA / "required_inputs.json"
MEETINGS = DATA / "meetings"

# Pretrained models (downloaded once from Hugging Face; cached afterwards)
EMBED_MODEL = os.environ.get("VAIDH_EMBED_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
RERANK_BASE = os.environ.get("VAIDH_RERANK_BASE", "cross-encoder/ms-marco-MiniLM-L-6-v2")
MEETING_BASE = os.environ.get("VAIDH_MEETING_BASE", "sentence-transformers/all-MiniLM-L6-v2")

# Passage chunking
CHUNK_WORDS = 180      # target words per passage (fits MiniLM's 256-token window)
CHUNK_STRIDE = 0.5     # next passage starts half-way through the previous one

TOP_K_POOL = 20        # Hybrid candidate pool for reranking
RRF_K = 60             # reciprocal-rank-fusion constant

PUBLIC = "public"      # owner tag for shared law
