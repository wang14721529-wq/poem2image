"""Tests for GalleryStore, BatchStore, FeedbackStore, and LogBuffer."""

from __future__ import annotations

from pathlib import Path

from poem2image.history import BatchStore, FeedbackStore, GalleryStore, LogBuffer, dedup_adjacent


def test_gallery_store_crud(tmp_path: Path):
    store = GalleryStore(tmp_path / "gallery.jsonl")
    store.append({"ts": "2026-01-01 10:00:00", "poem": "静夜思", "image": "a.png"})
    store.append({"ts": "2026-01-01 10:01:00", "poem": "春晓", "image": "b.png"})

    items = store.list_items()
    assert [i["image"] for i in items] == ["b.png", "a.png"]
    assert items[0]["img_url"] == "/api/outputs/file/b.png"

    store.delete(image="b.png")
    assert [i["image"] for i in store.list_items()] == ["a.png"]

    store.delete(delete_all=True)
    assert store.list_items() == []


def test_batch_store_persistence(tmp_path: Path):
    p = tmp_path / "batch_history.json"
    s1 = BatchStore(p)
    s1.put("batch_1", {"total": 2, "done": 2, "failed": 0, "stopped": 0, "finished": True, "started": 100, "prompts": ["p1", "p2"]})
    s2 = BatchStore(p)
    got = s2.get("batch_1")
    assert got is not None
    assert got["total"] == 2
    assert got["prompts"] == ["p1", "p2"]

    s2.clear()
    assert s2.get("batch_1") is None


def test_feedback_store_and_log_dedup(tmp_path: Path):
    fb = FeedbackStore(tmp_path / "feedback.jsonl")
    fb.record({"rating": "good", "poem": "静夜思"})
    fb.record({"rating": "bad", "poem": "春晓"})
    assert fb.stats() == {"total": 2, "good": 1, "bad": 1}

    logs = LogBuffer(tmp_path / "app.log")
    logs.write("hello")
    assert logs.size == 1
    assert any("hello" in line for line in logs.tail(10))

    raw = ["err line", "err line", "err line", "ok"]
    assert dedup_adjacent(raw) == ["err line  ×3", "ok"]

    block = [f"trace line {i}" for i in range(10)]
    deduped_block = dedup_adjacent(block + block)
    assert len(deduped_block) == 10
    assert deduped_block[0].endswith("×2")
