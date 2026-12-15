"""Lightweight Local HTTP + OpenAI-compatible Embeddings Server backed by Intel NPU.

Endpoints:
  GET  /health             -> device status, chunk count, process RSS MB
  POST /v1/memory/search   -> {"query": "...", "top_k": 5}
  POST /v1/memory/add      -> {"text": "...", "source": "...", "metadata": {...}}
  POST /v1/memory/index    -> {"path": "C:/..."}
  POST /v1/embeddings      -> OpenAI-compatible embeddings endpoint
"""

from __future__ import annotations

import argparse
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from store import (
    DEFAULT_CACHE_DIR,
    DEFAULT_DB_PATH,
    DEFAULT_MODEL_DIR,
    MemoryStore,
    NPUEmbedder,
    get_process_rss_mb,
)


def make_handler(store: MemoryStore, lock: threading.Lock):
    class NPUMemoryHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return  # Keep stdout clean

        def _send_json(self, code: int, payload: dict[str, Any]) -> None:
            raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def _read_json(self) -> dict[str, Any]:
            length = int(self.headers.get("Content-Length", "0"))
            body = self.rfile.read(length) if length > 0 else b"{}"
            return json.loads(body.decode("utf-8"))

        def do_GET(self) -> None:
            if self.path == "/health":
                self._send_json(
                    200,
                    {
                        "status": "ok",
                        "device": store.embedder.device,
                        "device_name": store.embedder.device_full_name,
                        "load_sec": store.embedder.load_sec,
                        "chunks": store.count_chunks(),
                        "rss_mb": get_process_rss_mb(),
                    },
                )
                return
            self._send_json(404, {"error": "not_found"})

        def do_POST(self) -> None:
            try:
                body = self._read_json()
            except Exception as e:
                self._send_json(400, {"error": f"invalid_json: {e}"})
                return

            if self.path == "/v1/memory/search":
                query = str(body.get("query", "")).strip()
                top_k = int(body.get("top_k", 5))
                if not query:
                    self._send_json(400, {"error": "query is required"})
                    return
                with lock:
                    hits, ms = store.search(query, top_k=top_k)
                self._send_json(
                    200,
                    {
                        "query": query,
                        "latency_ms": ms,
                        "device": store.embedder.device,
                        "results": [
                            {
                                "chunk_id": h.chunk_id,
                                "source": h.source,
                                "chunk_index": h.chunk_index,
                                "score": h.score,
                                "text": h.text,
                                "metadata": h.metadata,
                            }
                            for h in hits
                        ],
                    },
                )
                return

            if self.path == "/v1/memory/add":
                text = str(body.get("text", "")).strip()
                if not text:
                    self._send_json(400, {"error": "text is required"})
                    return
                source = str(body.get("source", "manual_note"))
                meta = body.get("metadata") if isinstance(body.get("metadata"), dict) else {}
                with lock:
                    n = store.add_note(text, source=source, metadata=meta)
                self._send_json(200, {"status": "ok", "chunks_added": n, "total_chunks": store.count_chunks()})
                return

            if self.path == "/v1/memory/index":
                target = str(body.get("path", "")).strip()
                if not target or not Path(target).exists():
                    self._send_json(400, {"error": f"invalid path: {target}"})
                    return
                p = Path(target)
                with lock:
                    res = store.index_directory(p) if p.is_dir() else store.upsert_file(p)
                self._send_json(200, res)
                return

            if self.path == "/v1/embeddings":
                inp = body.get("input", [])
                texts = [inp] if isinstance(inp, str) else list(inp)
                with lock:
                    vecs = store.embedder.embed_texts(texts, prefix="query: ")
                data = [
                    {"object": "embedding", "index": i, "embedding": vecs[i].tolist()}
                    for i in range(len(texts))
                ]
                self._send_json(
                    200,
                    {
                        "object": "list",
                        "model": "intfloat/multilingual-e5-small-npu",
                        "data": data,
                    },
                )
                return

            self._send_json(404, {"error": "not_found"})

    return NPUMemoryHandler


def create_server(
    host: str = "127.0.0.1",
    port: int = 18082,
    device: str = "NPU",
    db_path: Path = DEFAULT_DB_PATH,
    model_dir: Path = DEFAULT_MODEL_DIR,
    cache_dir: Path = DEFAULT_CACHE_DIR,
) -> tuple[ThreadingHTTPServer, MemoryStore]:
    embedder = NPUEmbedder(model_dir=model_dir, cache_dir=cache_dir, device=device)
    store = MemoryStore(embedder=embedder, db_path=db_path)
    lock = threading.Lock()
    httpd = ThreadingHTTPServer((host, port), make_handler(store, lock))
    return httpd, store


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=18082)
    parser.add_argument("--device", default="NPU")
    parser.add_argument("--db-path", type=Path, default=DEFAULT_DB_PATH)
    args = parser.parse_args()

    httpd, store = create_server(host=args.host, port=args.port, device=args.device, db_path=args.db_path)
    print(
        f"NPU Memory Server listening on http://{args.host}:{args.port} "
        f"| device={store.embedder.device} ({store.embedder.device_full_name}) "
        f"| load={store.embedder.load_sec}s | chunks={store.count_chunks()} | rss={get_process_rss_mb()} MB",
        flush=True,
    )
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()
        store.close()


if __name__ == "__main__":
    main()
