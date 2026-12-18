"""Persistence stores for Poem2Image: gallery, batch history, feedback, and logs.

All data files live inside ``AppConfig.data_dir`` (never bundled in source).
"""

from __future__ import annotations

import json
import os
import threading
import time
from collections import deque
from pathlib import Path
from typing import Any, Deque, Dict, List, Optional


def dedup_adjacent(lines: List[str]) -> List[str]:
    """Compress adjacent duplicate log lines and 10-line repeated traceback blocks."""
    if not lines:
        return lines

    out: List[str] = []
    n = len(lines)
    i = 0
    while i < n:
        cnt = 1
        while i + cnt < n and lines[i + cnt] == lines[i]:
            cnt += 1
        out.append(lines[i] + (f"  ×{cnt}" if cnt > 1 else ""))
        i += cnt

    block_size = 10
    final: List[str] = []
    i = 0
    while i < len(out):
        j = i
        while j + block_size <= len(out) and out[j : j + block_size] == out[i : i + block_size]:
            j += block_size
        count = (j - i) // block_size
        if count > 1:
            for item in out[i : i + block_size]:
                final.append(item + f"  ×{count}")
            i = j
        else:
            final.append(out[i])
            i += 1
    return final


class LogBuffer:
    """In-memory ring buffer + size-rotated log file."""

    def __init__(self, log_file: Path, maxlen: int = 400, max_bytes: int = 1_000_000) -> None:
        self.log_file = Path(log_file)
        self.max_bytes = max_bytes
        self._buf: Deque[str] = deque(maxlen=maxlen)
        self._lock = threading.Lock()

    def write(self, msg: str) -> str:
        ts = time.strftime("%H:%M:%S")
        line = f"[{ts}] {msg}"
        with self._lock:
            self._buf.append(line)
            try:
                self.log_file.parent.mkdir(parents=True, exist_ok=True)
                if self.log_file.is_file() and self.log_file.stat().st_size > self.max_bytes:
                    tail = self.log_file.read_text(encoding="utf-8", errors="ignore").splitlines(
                        keepends=True
                    )[-200:]
                    self.log_file.write_text("".join(tail), encoding="utf-8")
                with open(self.log_file, "a", encoding="utf-8") as fh:
                    fh.write(line + "\n")
            except Exception:
                pass
        return line

    def tail(self, lines: int = 200, dedup: bool = False) -> List[str]:
        limit = max(1, min(500, int(lines)))
        with self._lock:
            out = list(self._buf)[-limit:]
        return dedup_adjacent(out) if dedup else out

    def clear(self) -> None:
        with self._lock:
            self._buf.clear()
            try:
                if self.log_file.is_file():
                    self.log_file.unlink()
            except Exception:
                pass
        self.write("日志已清理")

    @property
    def size(self) -> int:
        with self._lock:
            return len(self._buf)


class GalleryStore:
    """JSONL-backed gallery of generated works."""

    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self._lock = threading.Lock()

    def append(self, record: Dict[str, Any]) -> None:
        with self._lock:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with open(self.path, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(record, ensure_ascii=False) + "\n")

    def list_items(self, limit: int = 300) -> List[Dict[str, Any]]:
        items: List[Dict[str, Any]] = []
        with self._lock:
            if self.path.is_file():
                with open(self.path, "r", encoding="utf-8") as fh:
                    for line in fh:
                        ln = line.strip()
                        if not ln:
                            continue
                        try:
                            items.append(json.loads(ln))
                        except Exception:
                            pass
        items.reverse()
        for it in items:
            it["img_url"] = "/api/outputs/file/" + (it.get("image") or "")
        return items[:limit]

    def delete(self, ts: Optional[str] = None, image: Optional[str] = None, delete_all: bool = False) -> bool:
        with self._lock:
            if delete_all:
                if self.path.is_file():
                    self.path.unlink()
                return True
            if not self.path.is_file():
                return True
            kept: List[str] = []
            with open(self.path, "r", encoding="utf-8") as fh:
                for line in fh:
                    ln = line.strip()
                    if not ln:
                        continue
                    try:
                        rec = json.loads(ln)
                    except Exception:
                        kept.append(ln)
                        continue
                    if (ts and rec.get("ts") == ts) or (image and rec.get("image") == image):
                        continue
                    kept.append(json.dumps(rec, ensure_ascii=False))
            with open(self.path, "w", encoding="utf-8") as fh:
                if kept:
                    fh.write("\n".join(kept) + "\n")
            return True


class BatchStore:
    """Thread-safe batch metadata store persisted to JSON."""

    def __init__(self, path: Path, max_records: int = 200, keep_prompts_limit: int = 50) -> None:
        self.path = Path(path)
        self.max_records = max_records
        self.keep_prompts_limit = keep_prompts_limit
        self._lock = threading.Lock()
        self._batches: Dict[str, Dict[str, Any]] = {}
        self.load()

    def load(self) -> None:
        with self._lock:
            if not self.path.is_file():
                return
            try:
                data = json.loads(self.path.read_text(encoding="utf-8"))
                if isinstance(data, dict):
                    self._batches = data
            except Exception:
                self._batches = {}

    def save(self) -> None:
        with self._lock:
            items = sorted(
                self._batches.items(),
                key=lambda kv: kv[1].get("started") or 0,
                reverse=True,
            )[: self.max_records]
            slim: Dict[str, Dict[str, Any]] = {}
            for idx, (bid, bg) in enumerate(items):
                rec = {
                    k: bg.get(k)
                    for k in (
                        "total",
                        "done",
                        "failed",
                        "stopped",
                        "started",
                        "finished",
                        "finished_at",
                        "title",
                        "source_name",
                        "resolution",
                        "steps",
                        "ckpt",
                        "lora_count",
                        "params",
                    )
                }
                if idx < self.keep_prompts_limit and bg.get("prompts"):
                    rec["prompts"] = [str(p)[:1000] for p in bg["prompts"]]
                slim[bid] = rec
            try:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                tmp = self.path.with_suffix(".tmp")
                tmp.write_text(json.dumps(slim, ensure_ascii=False, indent=2), encoding="utf-8")
                os.replace(tmp, self.path)
            except Exception:
                pass

    def put(self, bid: str, record: Dict[str, Any]) -> None:
        with self._lock:
            self._batches[bid] = record
        self.save()

    def get(self, bid: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            rec = self._batches.get(bid)
            return dict(rec) if rec else None

    def update(self, bid: str, **fields: Any) -> None:
        with self._lock:
            if bid in self._batches:
                self._batches[bid].update(fields)

    def all_items(self) -> List[tuple[str, Dict[str, Any]]]:
        with self._lock:
            return [(bid, dict(bg)) for bid, bg in self._batches.items()]

    def clear(self, bid: Optional[str] = None) -> None:
        with self._lock:
            if bid:
                self._batches.pop(bid, None)
            else:
                for key in [k for k, v in self._batches.items() if v.get("finished")]:
                    self._batches.pop(key, None)
        self.save()


class FeedbackStore:
    """User rating feedback store (positive / negative) in JSONL."""

    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self._lock = threading.Lock()

    def record(self, entry: Dict[str, Any]) -> None:
        with self._lock:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with open(self.path, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(entry, ensure_ascii=False) + "\n")

    def list_all(self) -> List[Dict[str, Any]]:
        rows: List[Dict[str, Any]] = []
        with self._lock:
            if self.path.is_file():
                with open(self.path, "r", encoding="utf-8") as fh:
                    for line in fh:
                        ln = line.strip()
                        if not ln:
                            continue
                        try:
                            rows.append(json.loads(ln))
                        except Exception:
                            pass
        return rows

    def stats(self) -> Dict[str, Any]:
        rows = self.list_all()
        good = sum(1 for r in rows if r.get("rating") in ("good", "up", 1, True))
        bad = sum(1 for r in rows if r.get("rating") in ("bad", "down", -1, False))
        return {"total": len(rows), "good": good, "bad": bad}
