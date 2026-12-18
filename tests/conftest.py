"""Shared pytest fixtures: mock ComfyUI HTTP server & mock OpenAI-compatible LLM server."""

from __future__ import annotations

import io
import json
import threading
import urllib.parse
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List

import pytest
from PIL import Image

from poem2image.app import create_app
from poem2image.comfy import ComfyClient
from poem2image.config import AppConfig


def make_test_png(color=(180, 140, 90), size=(64, 64)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", size, color=color).save(buf, format="PNG")
    return buf.getvalue()


class MockComfyState:
    """Mutable state inspected and tweaked by tests."""

    def __init__(self) -> None:
        self.models = [
            "moxin_ink_wash_xl.safetensors",
            "sd_xl_base_1.0.safetensors",
            "sd-v1-5-inpainting.ckpt",
        ]
        self.loras = ["guofeng_ink.safetensors", "sub/style_a.safetensors"]
        self.upscalers = ["RealESRGAN_x4plus.pth", "4x-UltraSharp.pth"]
        self.submitted_workflows: List[Dict[str, Any]] = []
        self.uploaded_files: Dict[str, bytes] = {}
        self.history: Dict[str, Dict[str, Any]] = {}
        self.outputs: Dict[str, bytes] = {}
        self.interrupted = False
        self.mode = "ok"  # "ok" | "error" | "cache_hit"
        self.new_object_info_schema = False


def _make_comfy_handler(state: MockComfyState):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def _send_json(self, obj: Any, status: int = 200) -> None:
            raw = json.dumps(obj).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:
            parsed = urllib.parse.urlparse(self.path)
            path = parsed.path

            if path == "/":
                self._send_json({"status": "ok"})
                return

            if path == "/object_info/CheckpointLoaderSimple":
                if state.new_object_info_schema:
                    payload = {
                        "CheckpointLoaderSimple": {
                            "input": {"ckpt_name": {"options": state.models}}
                        }
                    }
                else:
                    payload = {
                        "CheckpointLoaderSimple": {
                            "input": {"required": {"ckpt_name": [state.models]}}
                        }
                    }
                self._send_json(payload)
                return

            if path == "/object_info/UpscaleModelLoader":
                self._send_json(
                    {
                        "UpscaleModelLoader": {
                            "input": {"required": {"model_name": [state.upscalers]}}
                        }
                    }
                )
                return

            if path == "/object_info/LoraLoader":
                self._send_json(
                    {
                        "LoraLoader": {
                            "input": {"required": {"lora_name": [state.loras]}}
                        }
                    }
                )
                return

            if path.startswith("/history/"):
                pid = urllib.parse.unquote(path[len("/history/") :])
                entry = state.history.get(pid)
                self._send_json({pid: entry} if entry else {})
                return

            if path == "/history":
                self._send_json(state.history)
                return

            if path == "/view":
                qs = urllib.parse.parse_qs(parsed.query)
                fn = (qs.get("filename") or [""])[0]
                blob = state.outputs.get(fn)
                if blob is None:
                    self.send_response(404)
                    self.end_headers()
                    return
                self.send_response(200)
                self.send_header("Content-Type", "image/png")
                self.send_header("Content-Length", str(len(blob)))
                self.end_headers()
                self.wfile.write(blob)
                return

            self.send_response(404)
            self.end_headers()

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            raw_body = self.rfile.read(length) if length else b""
            path = urllib.parse.urlparse(self.path).path

            if path == "/interrupt":
                state.interrupted = True
                self._send_json({"ok": True})
                return

            if path == "/upload/image":
                name = f"uploaded_{len(state.uploaded_files) + 1}.png"
                state.uploaded_files[name] = raw_body
                self._send_json({"name": name, "subfolder": "", "type": "input"})
                return

            if path == "/prompt":
                body = json.loads(raw_body.decode("utf-8"))
                wf = body.get("prompt") or {}
                state.submitted_workflows.append(wf)
                pid = uuid.uuid4().hex[:10]

                if state.mode == "error":
                    state.history[pid] = {
                        "status": {
                            "status_str": "error",
                            "messages": [
                                [
                                    "execution_error",
                                    {
                                        "node_type": "KSampler",
                                        "exception_message": "Simulated CUDA OOM",
                                    },
                                ]
                            ],
                        },
                        "outputs": {},
                    }
                elif state.mode == "cache_hit":
                    state.history[pid] = {
                        "status": {"status_str": "success", "completed": True},
                        "outputs": {},
                    }
                else:
                    batch_size = int(
                        wf.get("5", {}).get("inputs", {}).get("batch_size", 1)
                    )
                    imgs = []
                    for i in range(max(1, batch_size)):
                        fn = f"mock_{pid}_{i}.png"
                        state.outputs[fn] = make_test_png(color=(120 + i * 20, 140, 100))
                        imgs.append({"filename": fn, "subfolder": "", "type": "output"})
                    state.history[pid] = {
                        "status": {"status_str": "success", "completed": True},
                        "outputs": {"9": {"images": imgs}},
                    }
                self._send_json({"prompt_id": pid})
                return

            self.send_response(404)
            self.end_headers()

    return Handler


@pytest.fixture()
def mock_comfy():
    """Spin up an in-process localhost HTTP mock of ComfyUI."""
    state = MockComfyState()
    srv = ThreadingHTTPServer(("127.0.0.1", 0), _make_comfy_handler(state))
    port = srv.server_address[1]
    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{port}", state
    finally:
        srv.shutdown()
        srv.server_close()


class MockLLMState:
    def __init__(self) -> None:
        self.calls: List[Dict[str, Any]] = []
        self.next_reply: str = (
            "withered vine wrapping an ancient gnarled tree, dusk crows perched on branches, "
            "small stone bridge over a flowing stream, humble cottage, ancient road, west wind, "
            "lean horse, warm setting sun, lone wanderer in ink wash style"
        )


def _make_llm_handler(state: MockLLMState):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            state.calls.append(body)
            reply = {
                "id": "chatcmpl-mock",
                "object": "chat.completion",
                "choices": [{"index": 0, "message": {"role": "assistant", "content": state.next_reply}}],
            }
            raw = json.dumps(reply, ensure_ascii=False).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

    return Handler


@pytest.fixture()
def mock_llm():
    """Spin up a localhost OpenAI-compatible mock LLM endpoint."""
    state = MockLLMState()
    srv = ThreadingHTTPServer(("127.0.0.1", 0), _make_llm_handler(state))
    port = srv.server_address[1]
    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{port}", state
    finally:
        srv.shutdown()
        srv.server_close()


@pytest.fixture()
def app_and_client(tmp_path: Path, mock_comfy):
    comfy_url, comfy_state = mock_comfy
    lora_dir = tmp_path / "loras"
    lora_dir.mkdir()
    (lora_dir / "guofeng_ink.safetensors").write_bytes(b"fake-lora")

    cfg = AppConfig(
        comfy_url=comfy_url,
        data_dir=str(tmp_path / "data"),
        lora_dir=str(lora_dir),
        llm_mode="none",
    )
    comfy = ComfyClient(cfg, poll_interval=0.05)
    app = create_app(cfg, comfy_client=comfy)
    app.config["TESTING"] = True
    return app, app.test_client(), comfy_state
