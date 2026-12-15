"""Intel NPU-backed Local Memory Store (OpenVINO multilingual-e5-small + SQLite).

Designed for low-RAM (< 600 MB), sub-10ms Japanese/English semantic retrieval
on Intel Core Ultra NPU without competing with dGPU (4gbVramStrata) or iGPU.
"""

from __future__ import annotations

import ctypes
import hashlib
import json
import os
import sqlite3
import time
from ctypes import wintypes
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import openvino as ov
from tokenizers import Tokenizer

DEFAULT_MODEL_DIR = Path(os.environ.get("NPU_MODEL_DIR", "./models/multilingual-e5-small"))
DEFAULT_CACHE_DIR = Path(os.environ.get("NPU_CACHE_DIR", "./runtime/ov_cache"))
DEFAULT_DB_PATH = Path(os.environ.get("NPU_DB_PATH", "./runtime/npu_memory.sqlite"))
SEQ_LEN = 128
EMBED_DIM = 384


class _PROCESS_MEMORY_COUNTERS(ctypes.Structure):
    _fields_ = [
        ("cb", wintypes.DWORD),
        ("PageFaultCount", wintypes.DWORD),
        ("PeakWorkingSetSize", ctypes.c_size_t),
        ("WorkingSetSize", ctypes.c_size_t),
        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
        ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
        ("PagefileUsage", ctypes.c_size_t),
        ("PeakPagefileUsage", ctypes.c_size_t),
    ]


def get_process_rss_mb() -> float:
    kernel32 = ctypes.windll.kernel32
    psapi = ctypes.windll.psapi
    kernel32.GetCurrentProcess.restype = wintypes.HANDLE
    psapi.GetProcessMemoryInfo.argtypes = [
        wintypes.HANDLE,
        ctypes.POINTER(_PROCESS_MEMORY_COUNTERS),
        wintypes.DWORD,
    ]
    psapi.GetProcessMemoryInfo.restype = wintypes.BOOL
    c = _PROCESS_MEMORY_COUNTERS()
    c.cb = ctypes.sizeof(_PROCESS_MEMORY_COUNTERS)
    psapi.GetProcessMemoryInfo(kernel32.GetCurrentProcess(), ctypes.byref(c), c.cb)
    return round(c.WorkingSetSize / (1024 * 1024), 2)


def chunk_markdown(text: str, max_chars: int = 360, overlap_chars: int = 60, source_label: str = "") -> list[str]:
    """Split Japanese/English Markdown into compact contextual chunks suited for seq_len=128."""
    cleaned = text.replace("\r\n", "\n").strip()
    if not cleaned:
        return []

    paragraphs = [p.strip() for p in cleaned.split("\n\n") if p.strip()]
    chunks: list[str] = []
    buf = ""
    current_heading = ""

    def decorate(body: str) -> str:
        prefix_parts = []
        if source_label:
            prefix_parts.append(source_label)
        if current_heading and current_heading not in body[:80]:
            prefix_parts.append(current_heading)
        if prefix_parts:
            return f"[{' | '.join(prefix_parts)}]\n{body}"
        return body

    for para in paragraphs:
        first_line = para.splitlines()[0].strip()
        if first_line.startswith("#"):
            current_heading = first_line.lstrip("# ").strip()[:60]

        if len(para) > max_chars:
            if buf:
                chunks.append(decorate(buf.strip()))
                buf = ""
            step = max(1, max_chars - overlap_chars)
            for start in range(0, len(para), step):
                part = para[start : start + max_chars].strip()
                if part:
                    chunks.append(decorate(part))
                if start + max_chars >= len(para):
                    break
        elif len(buf) + len(para) + 2 <= max_chars:
            buf = f"{buf}\n\n{para}".strip() if buf else para
        else:
            if buf:
                chunks.append(decorate(buf.strip()))
            buf = para

    if buf:
        chunks.append(decorate(buf.strip()))
    return chunks


def _lexical_terms(text: str) -> list[str]:
    import re
    # Extract alphanumeric identifiers, numbers, and 2-char CJK bi-grams / words
    raw_tokens = re.findall(r"[A-Za-z0-9_.\-]{2,}|[\u3040-\u30ff\u4e00-\u9fff]{2,}", text.lower())
    terms: list[str] = []
    for tok in raw_tokens:
        if any("\u3040" <= ch <= "\u9fff" for ch in tok) and len(tok) > 3:
            for i in range(len(tok) - 1):
                terms.append(tok[i : i + 2])
        else:
            terms.append(tok)
    return list(dict.fromkeys(terms))


class NPUEmbedder:
    """Static-shape OpenVINO multilingual-e5-small embedder with disk compile cache."""

    def __init__(
        self,
        model_dir: Path = DEFAULT_MODEL_DIR,
        cache_dir: Path = DEFAULT_CACHE_DIR,
        device: str = "NPU",
        seq_len: int = SEQ_LEN,
    ) -> None:
        self.model_dir = Path(model_dir)
        self.cache_dir = Path(cache_dir)
        self.seq_len = seq_len

        onnx_path = self.model_dir / "onnx" / "model.onnx"
        tok_path = self.model_dir / "tokenizer.json"
        if not onnx_path.exists() or not tok_path.exists():
            raise FileNotFoundError(
                f"Model files not found under {self.model_dir}. Run bench_real_embedding_npu.py first."
            )

        self.tokenizer = Tokenizer.from_file(str(tok_path))
        self.core = ov.Core()
        fp16_cache_dir = self.cache_dir.parent / f"{self.cache_dir.name}_fp16"
        fp16_cache_dir.mkdir(parents=True, exist_ok=True)
        self.core.set_property({"CACHE_DIR": str(fp16_cache_dir)})

        avail = self.core.available_devices
        if device == "AUTO":
            for cand in ("NPU", "GPU.0", "CPU"):
                if cand in avail:
                    device = cand
                    break
        elif device not in avail:
            device = "CPU"
        self.device = device
        self.device_full_name = self.core.get_property(self.device, "FULL_DEVICE_NAME")

        # Prefer pre-saved static FP16 IR for 0.22s cached startup & ~520MB RSS
        ir_xml = self.model_dir / f"ov_fp16_{self.seq_len}" / "model.xml"
        if not ir_xml.exists():
            ir_xml.parent.mkdir(parents=True, exist_ok=True)
            ov_model = self.core.read_model(str(onnx_path))
            ov_model.reshape({inp.get_any_name(): [1, self.seq_len] for inp in ov_model.inputs})
            ov.save_model(ov_model, str(ir_xml), compress_to_fp16=True)
            del ov_model

        t0 = time.perf_counter()
        self.compiled = self.core.compile_model(str(ir_xml), self.device)
        self.input_names = [inp.get_any_name() for inp in self.compiled.inputs]
        self.infer_req = self.compiled.create_infer_request()
        self.load_sec = round(time.perf_counter() - t0, 3)

    def _encode_one(self, text: str) -> dict[str, np.ndarray]:
        enc = self.tokenizer.encode(text)
        ids = enc.ids[: self.seq_len]
        mask = enc.attention_mask[: self.seq_len]
        pad_n = self.seq_len - len(ids)
        if pad_n > 0:
            ids = ids + [1] * pad_n  # XLM-R pad_token_id = 1
            mask = mask + [0] * pad_n
        feed: dict[str, np.ndarray] = {}
        for name in self.input_names:
            if "input_ids" in name:
                feed[name] = np.array([ids], dtype=np.int64)
            elif "attention_mask" in name:
                feed[name] = np.array([mask], dtype=np.int64)
            elif "token_type_ids" in name:
                feed[name] = np.zeros((1, self.seq_len), dtype=np.int64)
        return feed

    def embed_one(self, text: str, prefix: str = "passage: ") -> np.ndarray:
        prefixed = text if text.startswith(("query: ", "passage: ")) else f"{prefix}{text}"
        feed = self._encode_one(prefixed)
        out = next(iter(self.infer_req.infer(feed).values()))
        mask = feed["attention_mask"][:, :, None].astype(np.float32)
        summed = (out.astype(np.float32) * mask).sum(axis=1)
        denom = np.clip(mask.sum(axis=1), a_min=1e-9, a_max=None)
        emb = summed / denom
        norm = np.linalg.norm(emb, axis=-1, keepdims=True)
        return (emb / np.clip(norm, a_min=1e-9, a_max=None))[0].astype(np.float32)

    def embed_texts(self, texts: list[str], prefix: str = "passage: ") -> np.ndarray:
        if not texts:
            return np.zeros((0, EMBED_DIM), dtype=np.float32)
        vecs = [self.embed_one(t, prefix=prefix) for t in texts]
        return np.stack(vecs, axis=0)


@dataclass
class SearchHit:
    chunk_id: int
    source: str
    chunk_index: int
    score: float
    text: str
    metadata: dict[str, Any]


class MemoryStore:
    """SQLite + float16 in-memory cosine matrix backed by NPUEmbedder."""

    def __init__(self, embedder: NPUEmbedder, db_path: Path = DEFAULT_DB_PATH) -> None:
        self.embedder = embedder
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self._init_schema()
        self._chunk_ids: list[int] = []
        self._matrix: np.ndarray = np.zeros((0, EMBED_DIM), dtype=np.float32)
        self._reload_index()

    def _init_schema(self) -> None:
        self.conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS sources (
                source TEXT PRIMARY KEY,
                sha256 TEXT NOT NULL,
                updated_at REAL NOT NULL
            );
            CREATE TABLE IF NOT EXISTS chunks (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                source TEXT NOT NULL,
                chunk_index INTEGER NOT NULL,
                text TEXT NOT NULL,
                metadata_json TEXT NOT NULL,
                embedding BLOB NOT NULL,
                created_at REAL NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_chunks_source ON chunks(source);
            """
        )
        self.conn.commit()

    def _reload_index(self) -> None:
        rows = self.conn.execute("SELECT id, text, embedding FROM chunks ORDER BY id").fetchall()
        if not rows:
            self._chunk_ids = []
            self._chunk_texts_lower: list[str] = []
            self._matrix = np.zeros((0, EMBED_DIM), dtype=np.float32)
            return
        self._chunk_ids = [int(r[0]) for r in rows]
        self._chunk_texts_lower = [str(r[1]).lower() for r in rows]
        vecs = [np.frombuffer(r[2], dtype=np.float16).astype(np.float32) for r in rows]
        self._matrix = np.stack(vecs, axis=0)

    def count_chunks(self) -> int:
        return len(self._chunk_ids)

    def add_note(self, text: str, source: str = "manual_note", metadata: dict[str, Any] | None = None) -> int:
        chunks = chunk_markdown(text)
        if not chunks:
            return 0
        now = time.time()
        meta_json = json.dumps(metadata or {}, ensure_ascii=False)
        embs = self.embedder.embed_texts(chunks, prefix="passage: ")
        cur = self.conn.cursor()
        for idx, (chunk_text, vec) in enumerate(zip(chunks, embs)):
            cur.execute(
                "INSERT INTO chunks (source, chunk_index, text, metadata_json, embedding, created_at) VALUES (?, ?, ?, ?, ?, ?)",
                (source, idx, chunk_text, meta_json, vec.astype(np.float16).tobytes(), now),
            )
        self.conn.commit()
        self._reload_index()
        return len(chunks)

    def upsert_file(self, file_path: Path) -> dict[str, Any]:
        p = Path(file_path).resolve()
        raw = p.read_text(encoding="utf-8", errors="replace")
        sha = hashlib.sha256(raw.encode("utf-8")).hexdigest()
        src = str(p)

        existing = self.conn.execute("SELECT sha256 FROM sources WHERE source = ?", (src,)).fetchone()
        if existing and existing[0] == sha:
            return {"source": src, "status": "unchanged", "chunks": 0}

        chunks = chunk_markdown(raw, source_label=p.name)
        embs = self.embedder.embed_texts(chunks, prefix="passage: ")
        now = time.time()
        meta_json = json.dumps({"filename": p.name, "sha256": sha[:12]}, ensure_ascii=False)

        cur = self.conn.cursor()
        cur.execute("DELETE FROM chunks WHERE source = ?", (src,))
        for idx, (chunk_text, vec) in enumerate(zip(chunks, embs)):
            cur.execute(
                "INSERT INTO chunks (source, chunk_index, text, metadata_json, embedding, created_at) VALUES (?, ?, ?, ?, ?, ?)",
                (src, idx, chunk_text, meta_json, vec.astype(np.float16).tobytes(), now),
            )
        cur.execute(
            "INSERT INTO sources (source, sha256, updated_at) VALUES (?, ?, ?) "
            "ON CONFLICT(source) DO UPDATE SET sha256=excluded.sha256, updated_at=excluded.updated_at",
            (src, sha, now),
        )
        self.conn.commit()
        self._reload_index()
        return {"source": src, "status": "indexed", "chunks": len(chunks)}

    def index_directory(self, root_dir: Path, extensions: tuple[str, ...] = (".md", ".txt")) -> dict[str, Any]:
        root = Path(root_dir).resolve()
        t0 = time.perf_counter()
        indexed_files = 0
        skipped_files = 0
        total_new_chunks = 0
        for p in sorted(root.rglob("*")):
            if not p.is_file() or p.suffix.lower() not in extensions:
                continue
            if any(part.startswith(".") or part in ("node_modules", "__pycache__") for part in p.parts):
                continue
            res = self.upsert_file(p)
            if res["status"] == "indexed":
                indexed_files += 1
                total_new_chunks += int(res["chunks"])
            else:
                skipped_files += 1
        return {
            "root": str(root),
            "indexed_files": indexed_files,
            "unchanged_files": skipped_files,
            "new_chunks": total_new_chunks,
            "total_chunks_in_db": self.count_chunks(),
            "elapsed_sec": round(time.perf_counter() - t0, 3),
        }

    def search(self, query: str, top_k: int = 5, max_per_source: int = 2) -> tuple[list[SearchHit], float]:
        t0 = time.perf_counter()
        if not self._chunk_ids:
            return [], 0.0
        q_vec = self.embedder.embed_one(query, prefix="query: ")
        vec_scores = self._matrix @ q_vec

        # Hybrid score: NPU cosine similarity + lightweight lexical match bonus
        q_terms = _lexical_terms(query)
        if q_terms:
            lex_scores = np.array(
                [sum(1.0 for t in q_terms if t in txt) / len(q_terms) for txt in self._chunk_texts_lower],
                dtype=np.float32,
            )
            combined = vec_scores + 0.12 * lex_scores
        else:
            combined = vec_scores

        order = np.argsort(combined)[::-1]
        hits: list[SearchHit] = []
        source_counts: dict[str, int] = {}

        for idx in order:
            cid = self._chunk_ids[int(idx)]
            row = self.conn.execute(
                "SELECT source, chunk_index, text, metadata_json FROM chunks WHERE id = ?", (cid,)
            ).fetchone()
            if not row:
                continue
            src = row[0]
            if max_per_source > 0 and source_counts.get(src, 0) >= max_per_source:
                continue
            source_counts[src] = source_counts.get(src, 0) + 1
            hits.append(
                SearchHit(
                    chunk_id=cid,
                    source=src,
                    chunk_index=int(row[1]),
                    score=round(float(combined[int(idx)]), 4),
                    text=row[2],
                    metadata=json.loads(row[3]),
                )
            )
            if len(hits) >= top_k:
                break

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return hits, elapsed_ms

    def close(self) -> None:
        self.conn.close()
