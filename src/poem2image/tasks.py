"""FIFO generation queue, async task orchestration, and batch runner."""

from __future__ import annotations

import base64
import os
import queue
import random
import re
import threading
import time
import traceback
import uuid
from typing import Any, Callable, Dict, List, Optional

from .comfy import ComfyClient, ComfyProcessManager
from .config import AppConfig
from .history import BatchStore, GalleryStore, LogBuffer
from .llm import LLMClient
from .prompts import (
    DEFAULT_NEGATIVE,
    apply_weights,
    cn_to_en,
    ensure_imagery,
    refine_prompt,
    style_sub_words,
    style_suffix,
)
from .workflows import build_img2img_workflow, build_txt2img_workflow, parse_resolution


STAGES = ["解析诗句", "提取意境元素", "生成初稿", "优化细节"]
STOP_MARK = "已停止"


def task_status_label(task: Optional[Dict[str, Any]]) -> str:
    if not task:
        return "未生成"
    if not task.get("done"):
        return "生成中" if not task.get("queued") else "排队中"
    err = task.get("error") or ""
    if err:
        return "已停止" if STOP_MARK in err else "失败"
    return "已生成"


class TaskManager:
    """Manages FIFO generation tasks, batch groups, upscale, and enhance jobs."""

    def __init__(
        self,
        config: AppConfig,
        comfy: ComfyClient,
        comfy_proc: ComfyProcessManager,
        llm: LLMClient,
        gallery: GalleryStore,
        batches: BatchStore,
        logs: LogBuffer,
    ) -> None:
        self.config = config
        self.comfy = comfy
        self.comfy_proc = comfy_proc
        self.llm = llm
        self.gallery = gallery
        self.batches = batches
        self.logs = logs

        self._tasks_lock = threading.Lock()
        self._tasks: Dict[str, Dict[str, Any]] = {}

        self._gen_queue: "queue.Queue[Any]" = queue.Queue()
        self._worker_lock = threading.Lock()
        self._worker_alive = False

        self._pending_lock = threading.Lock()
        self._pending: List[str] = []

        self.stop_event = threading.Event()

    def new_task(
        self,
        source: str = "image",
        batch_id: Optional[str] = None,
        batch_title: Optional[str] = None,
        batch_group: Optional[str] = None,
    ) -> str:
        tid = uuid.uuid4().hex[:12]
        with self._tasks_lock:
            self._tasks[tid] = {
                "stage_index": -1,
                "stage": "准备中…",
                "pct": 0,
                "remaining": None,
                "done": False,
                "error": None,
                "result": None,
                "trace": [],
                "source": source,
                "started": time.time(),
                "finished": 0,
                "batch_id": batch_id,
                "batch_title": batch_title,
                "batch_group": batch_group,
            }
        return tid

    def get_task(self, tid: str) -> Optional[Dict[str, Any]]:
        with self._tasks_lock:
            t = self._tasks.get(tid)
            if not t:
                return None
            copy = dict(t)
        with self._pending_lock:
            if copy.get("queued") and tid in self._pending:
                copy["queue_pos"] = self._pending.index(tid) + 1
        return copy

    def _queue_worker(self) -> None:
        while True:
            item = self._gen_queue.get()
            if item is None:
                self._gen_queue.task_done()
                with self._worker_lock:
                    self._worker_alive = False
                break
            tid, fn, args, kwargs = item
            with self._pending_lock:
                if tid in self._pending:
                    self._pending.remove(tid)
            try:
                fn(*args, **kwargs)
            except Exception as exc:
                self.logs.write(f"Task {tid} failed: {exc}")
                with self._tasks_lock:
                    t = self._tasks.get(tid)
                    if t and not t.get("done"):
                        t["error"] = str(exc)
                        t["done"] = True
                        t["finished"] = time.time()
            finally:
                self._gen_queue.task_done()

    def _ensure_worker(self) -> None:
        with self._worker_lock:
            if not self._worker_alive:
                self._worker_alive = True
                threading.Thread(target=self._queue_worker, daemon=True).start()

    def submit_generation(self, tid: str, poem: str, ckpt: str, **kwargs: Any) -> None:
        with self._tasks_lock:
            if tid in self._tasks:
                self._tasks[tid].update({"queued": True, "stage": "排队中…", "pct": 0})
        with self._pending_lock:
            self._pending.append(tid)
        self._ensure_worker()
        self._gen_queue.put((tid, self.run_generate, (tid, poem, ckpt), kwargs))

    def submit_custom(self, tid: str, fn: Callable[..., Any], *args: Any, **kwargs: Any) -> None:
        with self._tasks_lock:
            if tid in self._tasks:
                self._tasks[tid].update({"queued": True, "stage": "排队中…", "pct": 0})
        with self._pending_lock:
            self._pending.append(tid)
        self._ensure_worker()
        self._gen_queue.put((tid, fn, args, kwargs))

    def stop_all(self) -> bool:
        self.stop_event.set()
        return self.comfy.interrupt()

    def _save_output_copy(self, filenames: List[str], images_b64: List[str]) -> None:
        """Persist a local copy in ``resolved_output_dir`` when ComfyUI is remote."""
        out_dir = self.config.resolved_output_dir
        out_dir.mkdir(parents=True, exist_ok=True)
        for fn, b64 in zip(filenames, images_b64):
            if not fn or not b64:
                continue
            target = out_dir / os.path.basename(fn)
            if not target.exists():
                try:
                    target.write_bytes(base64.b64decode(b64))
                except Exception:
                    pass

    def run_generate(
        self,
        tid: str,
        poem: str,
        ckpt: str,
        resolution: str = "auto",
        steps: Optional[int] = None,
        weights: Optional[Dict[str, Any]] = None,
        prompt_override: Optional[str] = None,
        prompt_cn: Optional[str] = None,
        negative: Optional[str] = None,
        style_sub: Optional[str] = None,
        draft: bool = False,
        use_lora: bool = True,
        lora_path: Optional[str] = None,
        lora_strength: Optional[float] = None,
        lora_list: Optional[List[Dict[str, Any]]] = None,
        init_image: Optional[str] = None,
        denoise: float = 0.7,
        seed: Optional[int] = None,
    ) -> None:
        with self._tasks_lock:
            task = self._tasks.get(tid)
            if not task:
                return
            task["queued"] = False
            task["queue_pos"] = 0

        def setp(**kw: Any) -> None:
            with self._tasks_lock:
                task.update(kw)

        try:
            if not self.comfy.is_available():
                setp(stage_index=0, stage="正在启动绘画引擎…", pct=2)
                if self.comfy_proc.start() != "running":
                    setp(
                        error="绘画引擎未运行，请先启动 ComfyUI 后重试。",
                        done=True,
                        finished=time.time(),
                    )
                    return

            setp(stage_index=0, stage=STAGES[0], pct=5)
            if prompt_cn:
                prompt_en = cn_to_en(prompt_cn, poem, llm=self.llm)
                note = "（多方案·中文提示词）"
                raw = prompt_cn
                trace = [
                    {
                        "attempt": 1,
                        "strategy": "prompt_cn",
                        "raw": prompt_cn,
                        "cleaned": prompt_en,
                        "chinese_chars": len(re.findall(r"[\u4e00-\u9fff]", prompt_cn)),
                        "passed": bool(prompt_en),
                    }
                ]
            elif prompt_override:
                prompt_en, note, raw, trace = prompt_override, "（自定义提示词）", "", []
            else:
                prompt_en, note, raw, trace = refine_prompt(
                    poem, llm=self.llm, log_fn=self.logs.write
                )

            setp(trace=trace, llm_raw=raw)

            if not prompt_override:
                prompt_en = apply_weights(prompt_en, weights)
                sfx = style_suffix(ckpt)
                if sfx:
                    prompt_en = prompt_en + ", " + sfx
                subw = style_sub_words(style_sub)
                if subw:
                    prompt_en = prompt_en + ", " + subw
                prompt_en = ensure_imagery(prompt_en, poem)

            setp(stage_index=1, stage=STAGES[1], pct=15)

            fp = self.comfy.find_checkpoint_path(ckpt)
            if fp and fp.is_file() and fp.stat().st_size < self.config.ckpt_min_mb * 1024 * 1024:
                mb = round(fp.stat().st_size / (1024 * 1024), 1)
                setp(
                    error=f"所选模型「{ckpt}」文件不完整（仅 {mb}MB），请改用其他模型。",
                    done=True,
                    finished=time.time(),
                )
                return

            w, h, res_label = parse_resolution(resolution, ckpt)
            if draft:
                is_xl = bool(re.search(r"xl|sdxl", ckpt, re.I))
                w = h = 512 if is_xl else 384
                res_label = f"草稿 {w}×{h}"
                eff_steps = 14
                batch = 4
            else:
                eff_steps = int(steps) if steps else self.config.default_steps
                batch = 1

            eff_neg = (negative or "").strip() or DEFAULT_NEGATIVE
            try:
                eff_seed = int(seed) if seed not in (None, "") else random.randint(0, 2**32 - 1)
            except Exception:
                eff_seed = random.randint(0, 2**32 - 1)
            eff_seed = max(0, min(2**32 - 1, eff_seed))

            eff_lora_path = lora_path or (
                str(self.config.default_lora_path) if self.config.default_lora_path else None
            )
            eff_lora_strength = (
                float(lora_strength)
                if lora_strength is not None
                else self.config.lora_strength
            )
            ldir = self.config.resolved_lora_dir
            validate_loras = ldir is not None

            if init_image:
                wf = build_img2img_workflow(
                    init_name=init_image,
                    prompt=prompt_en,
                    negative=eff_neg,
                    ckpt=ckpt,
                    seed=eff_seed,
                    width=w,
                    height=h,
                    denoise=denoise,
                    steps=eff_steps,
                    use_lora=use_lora,
                    lora_list=lora_list,
                    lora_dir=ldir,
                    validate_lora_files=validate_loras,
                    sampler=self.config.default_sampler,
                    scheduler=self.config.default_scheduler,
                    cfg=self.config.default_cfg,
                )
            else:
                wf = build_txt2img_workflow(
                    prompt=prompt_en,
                    negative=eff_neg,
                    ckpt=ckpt,
                    seed=eff_seed,
                    width=w,
                    height=h,
                    steps=eff_steps,
                    sampler=self.config.default_sampler,
                    scheduler=self.config.default_scheduler,
                    cfg=self.config.default_cfg,
                    batch_size=batch,
                    use_lora=use_lora,
                    lora_path=eff_lora_path,
                    lora_strength=eff_lora_strength,
                    lora_list=lora_list,
                    lora_dir=ldir,
                    validate_lora_files=validate_loras,
                )

            setp(stage_index=2, stage=STAGES[2], pct=25)
            self.llm.maybe_unload_before_gen()

            def _cb(pct: int, remaining: int, step: int = 0, step_max: int = 0) -> None:
                disp = 25 + int((step / step_max) * 70) if (step_max and step) else pct
                setp(
                    pct=max(25, min(99, disp)),
                    remaining=remaining,
                    stage_index=2,
                    stage=STAGES[2],
                    step=step,
                    step_max=step_max,
                )

            imgs, fns, err = self.comfy.generate(
                wf, progress_cb=_cb, multi=draft, stop_event=self.stop_event
            )
            if err:
                setp(error="生成失败：" + err, done=True, finished=time.time())
                return

            self._save_output_copy(fns, imgs)

            setp(stage_index=3, stage=STAGES[3], pct=95)
            result: Dict[str, Any] = {
                "prompt": prompt_en,
                "prompt_cn": prompt_cn or "",
                "note": note,
                "resolution": res_label,
                "steps": eff_steps,
                "seed": eff_seed,
                "draft": draft,
            }
            if draft:
                result["images"] = ["data:image/png;base64," + b for b in imgs]
                result["image_paths"] = fns
            else:
                result["image"] = "data:image/png;base64," + (imgs[0] if imgs else "")
                result["image_path"] = fns[0] if fns else ""

            self.gallery.append(
                {
                    "ts": time.strftime("%Y-%m-%d %H:%M:%S"),
                    "poem": poem,
                    "model": ckpt,
                    "resolution": res_label,
                    "steps": eff_steps,
                    "seed": eff_seed,
                    "prompt_en": prompt_en,
                    "prompt_cn": prompt_cn or "",
                    "negative": eff_neg,
                    "style_sub": style_sub or "",
                    "image": fns[0] if fns else "",
                    "images": fns,
                    "draft": draft,
                    "mode": "img2img" if init_image else "txt2img",
                    "note": note,
                }
            )
            setp(result=result, pct=100, remaining=0, done=True, finished=time.time())
        except Exception as exc:
            self.logs.write(f"Generation exception: {exc}\n{traceback.format_exc()}")
            setp(error="生成异常：" + str(exc), done=True, finished=time.time())

    def submit_batch(
        self,
        prompts: List[str],
        ckpt: str,
        resolution: str = "1024x1024",
        negative: Optional[str] = None,
        steps: Optional[int] = None,
        use_lora: bool = False,
        lora_list: Optional[List[Dict[str, Any]]] = None,
        seed: Optional[int] = None,
        title: str = "",
        source_name: str = "",
    ) -> Dict[str, Any]:
        self.stop_event.clear()
        eff_steps = int(steps) if steps else self.config.default_steps
        eff_title = (title or "").strip()[:120] or (source_name or "").strip()[:120] or (
            "批次 " + time.strftime("%m-%d %H:%M")
        )
        eff_source = (source_name or "").strip()[:160]
        group_key = eff_source or eff_title
        bid = "batch_" + uuid.uuid4().hex[:12]

        tids: List[str] = []
        for seq, prompt_text in enumerate(prompts, start=1):
            tid = self.new_task(
                source="pure", batch_id=bid, batch_title=eff_title, batch_group=group_key
            )
            with self._tasks_lock:
                self._tasks[tid].update({"prompt": prompt_text, "seq": seq})
            tids.append(tid)

        record: Dict[str, Any] = {
            "total": len(tids),
            "done": 0,
            "failed": 0,
            "stopped": 0,
            "tids": tids,
            "started": time.time(),
            "finished": False,
            "finished_at": None,
            "title": eff_title,
            "source_name": eff_source,
            "resolution": resolution,
            "steps": eff_steps,
            "ckpt": ckpt,
            "prompts": list(prompts),
            "lora_count": len(lora_list or []) if use_lora else 0,
            "params": {
                "ckpt": ckpt,
                "resolution": resolution,
                "steps": eff_steps,
                "negative": negative,
                "use_lora": use_lora,
                "lora_list": list(lora_list or []),
                "seed": seed,
            },
        }
        self.batches.put(bid, record)

        def _batch_watcher() -> None:
            for tid, prompt_text in zip(tids, prompts):
                if self.stop_event.is_set():
                    with self._tasks_lock:
                        t = self._tasks.get(tid)
                        if t and not t.get("done"):
                            t["done"] = True
                            t["error"] = "已停止（批量中断）"
                            t["finished"] = time.time()
                    continue
                self.submit_generation(
                    tid,
                    "",
                    ckpt,
                    resolution=resolution,
                    steps=eff_steps,
                    prompt_override=prompt_text,
                    negative=negative,
                    use_lora=use_lora,
                    lora_list=lora_list if use_lora else [],
                    seed=seed,
                )

            while True:
                if self.stop_event.is_set():
                    break
                with self._tasks_lock:
                    statuses = [task_status_label(self._tasks.get(tid)) for tid in tids]
                done_c = sum(1 for s in statuses if s == "已生成")
                all_done = all(s in ("已生成", "失败", "已停止") for s in statuses)
                self.batches.update(bid, done=done_c)
                if all_done:
                    break
                time.sleep(min(0.2, self.comfy.poll_interval))

            with self._tasks_lock:
                statuses = [task_status_label(self._tasks.get(tid)) for tid in tids]
            self.batches.update(
                bid,
                done=sum(1 for s in statuses if s == "已生成"),
                failed=sum(1 for s in statuses if s == "失败"),
                stopped=sum(1 for s in statuses if s == "已停止"),
                finished=True,
                finished_at=time.time(),
            )
            self.batches.save()

        threading.Thread(target=_batch_watcher, daemon=True).start()
        return {
            "batch_id": bid,
            "total": len(tids),
            "tids": tids,
            "title": eff_title,
            "source_name": eff_source,
        }

    def batch_counts(self, bg: Dict[str, Any]) -> Dict[str, Any]:
        tids = bg.get("tids") or []
        with self._tasks_lock:
            live_tasks = [self._tasks[tid] for tid in tids if tid in self._tasks]
        if live_tasks:
            statuses = [task_status_label(t) for t in live_tasks]
            return {
                "done": sum(1 for s in statuses if s == "已生成"),
                "failed": sum(1 for s in statuses if s == "失败"),
                "stopped": sum(1 for s in statuses if s == "已停止"),
                "running": sum(1 for s in statuses if s == "生成中"),
                "pending": sum(1 for s in statuses if s in ("排队中", "未生成")),
                "live": True,
            }
        return {
            "done": int(bg.get("done") or 0),
            "failed": int(bg.get("failed") or 0),
            "stopped": int(bg.get("stopped") or 0),
            "running": 0,
            "pending": 0,
            "live": False,
        }

    def batch_prompt_rows(self, bid: str) -> List[Dict[str, Any]]:
        bg = self.batches.get(bid)
        if not bg:
            return []
        prompts = bg.get("prompts") or []
        tids = bg.get("tids") or []
        rows: List[Dict[str, Any]] = []
        with self._tasks_lock:
            for idx, text in enumerate(prompts):
                tid = tids[idx] if idx < len(tids) else ""
                t = self._tasks.get(tid) if tid else None
                rows.append(
                    {
                        "seq": idx + 1,
                        "tid": tid,
                        "prompt": text,
                        "status": task_status_label(t) if t else ("已生成" if bg.get("finished") else "未生成"),
                        "error": (t.get("error") if t else None),
                    }
                )
        return rows

    def list_tasks_status(self) -> Dict[str, Any]:
        active: List[Dict[str, Any]] = []
        recent: List[Dict[str, Any]] = []
        with self._tasks_lock:
            items = list(self._tasks.items())
        with self._pending_lock:
            pending_snapshot = list(self._pending)

        for tid, t in items:
            row = {
                "tid": tid,
                "source": t.get("source", "image"),
                "stage": t.get("stage", ""),
                "pct": t.get("pct", 0),
                "done": bool(t.get("done")),
                "queued": bool(t.get("queued")),
                "queue_pos": (pending_snapshot.index(tid) + 1)
                if (t.get("queued") and tid in pending_snapshot)
                else 0,
                "error": t.get("error"),
                "started": t.get("started", 0),
                "finished": t.get("finished", 0),
                "batch_id": t.get("batch_id"),
                "batch_title": t.get("batch_title"),
            }
            if row["done"]:
                recent.append(row)
            else:
                active.append(row)
        active.sort(key=lambda r: r["started"])
        recent.sort(key=lambda r: r["finished"], reverse=True)
        return {
            "active": active,
            "recent": recent[:50],
            "active_count": len(active),
            "recent_count": len(recent),
        }

    def clear_recent(self) -> int:
        removed = 0
        with self._tasks_lock:
            for tid in [k for k, v in self._tasks.items() if v.get("done")]:
                self._tasks.pop(tid, None)
                removed += 1
        return removed

    def clear_all(self) -> int:
        with self._tasks_lock:
            removed = len(self._tasks)
            self._tasks.clear()
        return removed

    def delete_task(self, tid: str) -> tuple[bool, int, str]:
        with self._tasks_lock:
            t = self._tasks.get(tid)
            if not t:
                return False, 404, "任务不存在"
            if not t.get("done") and not t.get("error"):
                return False, 409, "任务仍在运行/排队中，请先停止后再删除"
            self._tasks.pop(tid, None)
        return True, 200, "ok"
