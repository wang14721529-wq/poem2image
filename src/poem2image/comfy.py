"""ComfyUI HTTP / WebSocket client and optional local process manager."""

from __future__ import annotations

import base64
import json
import os
import subprocess
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

from .config import AppConfig
from .prompts import style_of
from .workflows import est_seconds


def _build_opener(url: str) -> urllib.request.OpenerDirector:
    """Bypass system HTTP proxies for loopback addresses."""
    parsed = urllib.parse.urlparse(url)
    host = (parsed.hostname or "").lower()
    if host in ("127.0.0.1", "localhost", "::1"):
        return urllib.request.build_opener(urllib.request.ProxyHandler({}))
    return urllib.request.build_opener()


class ComfyClient:
    """HTTP + optional WebSocket client for a ComfyUI server."""

    def __init__(
        self,
        config: AppConfig,
        log_fn: Optional[Callable[[str], None]] = None,
        poll_interval: float = 1.0,
    ) -> None:
        self.config = config
        self._log = log_fn or (lambda _msg: None)
        self.poll_interval = poll_interval
        self._opener = _build_opener(config.comfy_url)

    @property
    def base_url(self) -> str:
        return self.config.comfy_url

    @property
    def ws_url(self) -> str:
        return self.config.comfy_ws_url

    def _get_json(self, path: str, timeout: float = 8.0) -> Any:
        url = f"{self.base_url}{path}"
        with self._opener.open(url, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def is_available(self, timeout: float = 2.0) -> bool:
        try:
            with self._opener.open(self.base_url, timeout=timeout) as resp:
                return resp.status < 500
        except Exception:
            return False

    def find_checkpoint_path(self, name: str) -> Optional[Path]:
        for root in self.config.resolved_checkpoints_dirs:
            if not root.is_dir():
                continue
            for dirpath, _dirs, files in os.walk(root):
                if name in files:
                    return Path(dirpath) / name
        return None

    def get_models(self) -> List[Dict[str, Any]]:
        """Query ComfyUI CheckpointLoaderSimple for available checkpoints."""
        try:
            data = self._get_json("/object_info/CheckpointLoaderSimple", timeout=8.0)
            inp = data["CheckpointLoaderSimple"]["input"]
            opts: List[str] = []
            if "required" in inp and "ckpt_name" in inp["required"]:
                ck = inp["required"]["ckpt_name"]
                if isinstance(ck, list) and ck:
                    if isinstance(ck[0], list):
                        opts = list(ck[0])
                    elif len(ck) > 1 and isinstance(ck[1], dict):
                        opts = list(ck[1].get("options", []))
            elif "ckpt_name" in inp and isinstance(inp["ckpt_name"], dict):
                opts = list(inp["ckpt_name"].get("options", []))

            opts = [m for m in opts if m.lower().endswith((".safetensors", ".ckpt", ".pt"))]
            out: List[Dict[str, Any]] = []
            min_bytes = self.config.ckpt_min_mb * 1024 * 1024
            for name in opts:
                info: Dict[str, Any] = {"name": name, "style": style_of(name)}
                fp = self.find_checkpoint_path(name)
                if fp and fp.is_file():
                    sz = fp.stat().st_size
                    if sz < min_bytes:
                        info["corrupt"] = True
                        info["size_mb"] = round(sz / (1024 * 1024), 1)
                        self._log(f"Suspiciously small checkpoint: {name} ({info['size_mb']} MB)")
                out.append(info)
            return out
        except Exception as exc:
            self._log(f"Failed to list checkpoints from ComfyUI: {exc}")
            return []

    def get_upscale_models(self) -> List[str]:
        """Query ComfyUI UpscaleModelLoader for available super-resolution models."""
        names: List[str] = []
        try:
            data = self._get_json("/object_info/UpscaleModelLoader", timeout=8.0)
            combo = (
                data.get("UpscaleModelLoader", {})
                .get("input", {})
                .get("required", {})
                .get("model_name", [])
            )
            if combo and isinstance(combo[0], list):
                names = list(combo[0])
            elif len(combo) > 1 and isinstance(combo[1], dict):
                names = list(combo[1].get("options", []))
        except Exception as exc:
            self._log(f"Failed to list upscale models: {exc}")
        return names or [self.config.enhance_default_model]

    def list_loras(self) -> List[Dict[str, Any]]:
        """List LoRA files from configured ``lora_dir``, or fallback to ComfyUI object_info."""
        items: List[Dict[str, Any]] = []
        ldir = self.config.resolved_lora_dir
        if ldir and ldir.is_dir():
            for root, _dirs, files in os.walk(ldir):
                rel_root = os.path.relpath(root, ldir)
                category = "" if rel_root == "." else rel_root.split(os.sep)[0]
                for fn in files:
                    if not fn.lower().endswith((".safetensors", ".pt", ".ckpt")):
                        continue
                    fp = Path(root) / fn
                    sz = fp.stat().st_size / (1024 * 1024)
                    name = fn if rel_root == "." else rel_root.replace(os.sep, "/") + "/" + fn
                    items.append({"name": name, "size_mb": round(sz, 1), "category": category})
            items.sort(key=lambda x: (x["category"], x["name"]))
            return items

        try:
            data = self._get_json("/object_info/LoraLoader", timeout=8.0)
            combo = (
                data.get("LoraLoader", {})
                .get("input", {})
                .get("required", {})
                .get("lora_name", [])
            )
            names: List[str] = []
            if combo and isinstance(combo[0], list):
                names = list(combo[0])
            elif len(combo) > 1 and isinstance(combo[1], dict):
                names = list(combo[1].get("options", []))
            for raw_name in names:
                norm = raw_name.replace("\\", "/")
                cat = norm.split("/")[0] if "/" in norm else ""
                items.append({"name": norm, "size_mb": 0.0, "category": cat})
            items.sort(key=lambda x: (x["category"], x["name"]))
        except Exception:
            pass
        return items

    def upload_image(self, img_bytes: bytes, filename: str) -> str:
        """Upload an image to ComfyUI's input directory via multipart POST."""
        boundary = b"----poem2image" + uuid.uuid4().hex.encode("ascii")
        body = (
            b"--"
            + boundary
            + b"\r\n"
            + b'Content-Disposition: form-data; name="image"; filename="'
            + filename.encode("utf-8")
            + b'"\r\n'
            + b"Content-Type: image/png\r\n\r\n"
            + img_bytes
            + b"\r\n--"
            + boundary
            + b"--\r\n"
        )
        req = urllib.request.Request(
            f"{self.base_url}/upload/image",
            data=body,
            headers={"Content-Type": "multipart/form-data; boundary=" + boundary.decode("ascii")},
            method="POST",
        )
        with self._opener.open(req, timeout=30) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        return str(payload.get("name") or filename)

    def submit_prompt(self, workflow: Dict[str, Any]) -> Optional[str]:
        data = json.dumps({"prompt": workflow}).encode("utf-8")
        req = urllib.request.Request(
            f"{self.base_url}/prompt",
            data=data,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with self._opener.open(req, timeout=30) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        return payload.get("prompt_id")

    def get_history(self, prompt_id: str) -> Dict[str, Any]:
        return self._get_json(f"/history/{urllib.parse.quote(prompt_id)}", timeout=5.0)

    def get_recent_history(self, max_items: int = 20) -> Dict[str, Any]:
        return self._get_json(f"/history?max_items={int(max_items)}", timeout=6.0)

    def fetch_image(self, filename: str, subfolder: str = "", img_type: str = "output") -> bytes:
        qs = urllib.parse.urlencode(
            {"filename": filename, "subfolder": subfolder, "type": img_type}
        )
        with self._opener.open(f"{self.base_url}/view?{qs}", timeout=15) as resp:
            return resp.read()

    def interrupt(self) -> bool:
        try:
            req = urllib.request.Request(
                f"{self.base_url}/interrupt",
                data=b"{}",
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with self._opener.open(req, timeout=5) as resp:
                return resp.status == 200
        except Exception as exc:
            self._log(f"ComfyUI /interrupt failed: {exc}")
            return False

    def _ws_progress_worker(self, prog: Dict[str, int], stop: threading.Event) -> None:
        try:
            import websocket  # type: ignore

            ws = websocket.create_connection(
                f"{self.ws_url}/ws?clientId={uuid.uuid4().hex}", timeout=3
            )
            try:
                while not stop.is_set():
                    try:
                        ws.settimeout(0.5)
                        msg = ws.recv()
                        if not msg:
                            continue
                        data = json.loads(msg)
                        if data.get("type") == "progress":
                            inner = data.get("data", {})
                            val = int(inner.get("value", 0))
                            mx = int(inner.get("max", 0))
                            if mx:
                                prog["step"] = val
                                prog["step_max"] = mx
                    except websocket.WebSocketTimeoutException:
                        continue
                    except Exception:
                        break
            finally:
                try:
                    ws.close()
                except Exception:
                    pass
        except Exception:
            pass

    def generate(
        self,
        workflow: Dict[str, Any],
        progress_cb: Optional[Callable[[int, int, int, int], None]] = None,
        multi: bool = False,
        stop_event: Optional[threading.Event] = None,
        timeout_sec: Optional[int] = None,
        use_ws: bool = True,
    ) -> Tuple[List[str], List[str], Optional[str]]:
        """Submit workflow to ComfyUI and poll until outputs are ready.

        Returns ``(images_b64, filenames, error_or_none)``.
        """
        if not self.is_available():
            return [], [], "绘画引擎未运行"

        if stop_event is not None and stop_event.is_set():
            return [], [], "已停止"

        prog = {"step": 0, "step_max": 0}
        ws_stop = threading.Event()
        ws_thread: Optional[threading.Thread] = None
        if use_ws:
            ws_thread = threading.Thread(
                target=self._ws_progress_worker, args=(prog, ws_stop), daemon=True
            )
            ws_thread.start()

        try:
            pid = self.submit_prompt(workflow)
            if not pid:
                return [], [], "提交工作流失败"
            self._log(
                f"Submitted workflow {pid} "
                f"(batch={workflow.get('5', {}).get('inputs', {}).get('batch_size', 1)})"
            )

            deadline = time.time() + (timeout_sec or self.config.gen_timeout_sec)
            start = time.time()
            last_cb = -1.0
            est = est_seconds(workflow)

            while time.time() < deadline:
                if stop_event is not None and stop_event.is_set():
                    return [], [], "已停止"

                try:
                    hist = self.get_history(pid)
                    if pid in hist:
                        entry = hist[pid]
                        status = entry.get("status", {})
                        if status.get("status_str") == "error":
                            emsg = "绘画引擎内部错误"
                            for msg in status.get("messages", []):
                                if isinstance(msg, list) and len(msg) >= 2 and msg[0] == "execution_error":
                                    ei = msg[1]
                                    emsg = (
                                        f"节点 {ei.get('node_type', '?')} 报错: "
                                        f"{ei.get('exception_message', '未知')}"
                                    )
                                    break
                            self._log(f"ComfyUI execution error: {emsg}")
                            return [], [], emsg

                        outs = entry.get("outputs", {})
                        imgs: List[str] = []
                        fns: List[str] = []
                        for _nid, node_out in outs.items():
                            for img in node_out.get("images", []):
                                fn = img["filename"]
                                sf = img.get("subfolder", "")
                                tp = img.get("type", "output")
                                raw_bytes = self.fetch_image(fn, sf, tp)
                                imgs.append(base64.b64encode(raw_bytes).decode("ascii"))
                                fns.append(fn)

                        if imgs:
                            if progress_cb:
                                progress_cb(100, 0, prog["step_max"], prog["step_max"])
                            return (imgs, fns, None) if multi else ([imgs[0]], [fns[0]], None)

                        if status.get("completed") and not outs:
                            return (
                                [],
                                [],
                                "本次参数与之前完全相同（命中绘画引擎缓存），没有生成新图；请更换随机种子或改动提示词后重试",
                            )
                except Exception as exc:
                    msg = str(exc)
                    if "10061" in msg or "refused" in msg.lower() or "nameresolutionerror" in msg.lower():
                        return [], [], "绘画引擎连接中断，请重启 ComfyUI 后重试"

                if progress_cb:
                    elapsed = time.time() - start
                    if prog["step_max"] and prog["step"]:
                        pct = int((prog["step"] / prog["step_max"]) * 100)
                        per = elapsed / prog["step"]
                        remaining = int((prog["step_max"] - prog["step"]) * per)
                    else:
                        pct = min(99, int(elapsed / max(1, est) * 100))
                        remaining = max(0, int(est - elapsed))
                    if elapsed - last_cb >= min(0.8, self.poll_interval):
                        last_cb = elapsed
                        progress_cb(pct, remaining, prog["step"], prog["step_max"])

                time.sleep(self.poll_interval)

            return [], [], "生成超时，请检查 ComfyUI 日志"
        except Exception as exc:
            self._log(f"ComfyUI generation error: {exc}")
            return [], [], str(exc)
        finally:
            ws_stop.set()
            if ws_thread is not None:
                ws_thread.join(timeout=1.5)


class ComfyProcessManager:
    """Optional subprocess start/stop controller when ``comfy_dir`` is configured."""

    def __init__(
        self,
        config: AppConfig,
        client: ComfyClient,
        log_fn: Optional[Callable[[str], None]] = None,
    ) -> None:
        self.config = config
        self.client = client
        self._log = log_fn or (lambda _msg: None)
        self._lock = threading.Lock()
        self._proc: Optional[subprocess.Popen[Any]] = None
        self.state: str = "stopped"

    def start(self, wait_timeout: int = 120) -> str:
        with self._lock:
            if self.client.is_available():
                self.state = "running"
                return "running"
            if not self.config.comfy_dir or not os.path.isdir(self.config.comfy_dir):
                self.state = "stopped"
                return "unconfigured"
            if self._proc and self._proc.poll() is None:
                self.state = "starting"
            else:
                self.config.ensure_dirs()
                log_path = self.config.data_path / "comfy_autostart.log"
                try:
                    lf = open(log_path, "a", encoding="utf-8", errors="replace")
                    self._proc = subprocess.Popen(
                        [self.config.comfy_python, "main.py", *self.config.comfy_args],
                        cwd=self.config.comfy_dir,
                        stdout=lf,
                        stderr=subprocess.STDOUT,
                    )
                    self.state = "starting"
                    self._log(f"Spawned ComfyUI in {self.config.comfy_dir}")
                except Exception as exc:
                    self.state = "stopped"
                    return f"error:{exc}"

        for _ in range(max(1, wait_timeout)):
            time.sleep(1)
            if self.client.is_available():
                with self._lock:
                    self.state = "running"
                return "running"
        with self._lock:
            self.state = "stopped"
        return "timeout"

    def stop(self) -> str:
        with self._lock:
            if self._proc and self._proc.poll() is None:
                try:
                    self._proc.terminate()
                except Exception:
                    pass
            self._proc = None
            self.state = "stopped"
        return "stopped"
