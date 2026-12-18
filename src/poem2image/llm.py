"""Optional LLM prompt-writing client.

Supports three modes cleanly without requiring GPU libraries at import time:
  1. OpenAI-compatible HTTP API (/v1/chat/completions) -- works with Ollama,
     llama.cpp server, vLLM, LM Studio, or any cloud OpenAI-compatible endpoint.
  2. Local HuggingFace Transformers (4-bit Qwen2.5-1.5B-Instruct) -- lazily
     imported only when ``llm_local_path`` is set and libraries are installed.
  3. Disabled / fallback mode -- returns ``None`` so the deterministic classical
     imagery & storyboard engine handles everything with zero GPU overhead.
"""

from __future__ import annotations

import gc
import json
import os
import re
import threading
import urllib.error
import urllib.parse
import urllib.request
from typing import Any, Callable, Dict, List, Optional

from .config import AppConfig


def _build_opener(url: str) -> urllib.request.OpenerDirector:
    """Bypass system HTTP proxies for loopback addresses."""
    parsed = urllib.parse.urlparse(url)
    host = (parsed.hostname or "").lower()
    if host in ("127.0.0.1", "localhost", "::1"):
        return urllib.request.build_opener(urllib.request.ProxyHandler({}))
    return urllib.request.build_opener()


class LLMClient:
    """Pluggable prompt-writing LLM client with graceful degradation."""

    def __init__(
        self,
        config: AppConfig,
        log_fn: Optional[Callable[[str], None]] = None,
    ) -> None:
        self.config = config
        self._log = log_fn or (lambda _msg: None)
        self._lock = threading.Lock()
        self._ready = threading.Event()
        self._model: Any = None
        self._tok: Any = None
        self._loading: bool = False
        self.last_backend: str = "none"

    @property
    def is_loading(self) -> bool:
        return self._loading

    @property
    def is_api_configured(self) -> bool:
        return bool(self.config.llm_api_base) and self.config.llm_mode in ("auto", "openai")

    @property
    def is_local_loaded(self) -> bool:
        return self._model is not None

    @property
    def is_available(self) -> bool:
        if self.config.llm_mode == "none" or self.config.low_mem:
            return self.is_api_configured and self.config.llm_mode != "none"
        return self.is_api_configured or self.is_local_loaded

    def status_dict(self) -> Dict[str, Any]:
        return {
            "available": self.is_available,
            "loaded": self.is_local_loaded,
            "loading": self._loading,
            "api_configured": self.is_api_configured,
            "mode": self.config.llm_mode,
            "model": self.config.llm_model if self.is_api_configured else os.path.basename(self.config.llm_local_path or ""),
            "last_backend": self.last_backend,
        }

    def load_local(self) -> bool:
        """Lazily load a local 4-bit CausalLM when configured and memory allows."""
        if self.config.llm_mode in ("none", "openai"):
            return self.is_api_configured
        if self.is_api_configured and self.config.llm_mode == "auto":
            return True
        if self.config.low_mem:
            self._log("Low-memory mode enabled: skipping local LLM load")
            return False
        if not self.config.llm_local_path or not os.path.exists(self.config.llm_local_path):
            return False

        with self._lock:
            if self._model is not None:
                return True
            if self._loading:
                waiter = True
            else:
                self._loading = True
                waiter = False

        if waiter:
            self._ready.wait(timeout=240)
            return self._model is not None

        self._ready.clear()
        try:
            try:
                import psutil  # type: ignore

                avail = psutil.virtual_memory().available
                need_gb = 9 if re.search(r"7b|72b", self.config.llm_local_path, re.I) else 5
                if avail < need_gb * (1024 ** 3):
                    self._log(
                        f"Insufficient free RAM ({avail // (1024 ** 2)}MB < {need_gb * 1024}MB), "
                        "skipping local LLM load"
                    )
                    return False
            except ImportError:
                pass

            from transformers import (  # type: ignore
                AutoModelForCausalLM,
                AutoTokenizer,
                BitsAndBytesConfig,
            )

            self._log("Loading local 4-bit LLM...")
            tok = AutoTokenizer.from_pretrained(self.config.llm_local_path)
            bnb = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype="float16",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_quant_type="nf4",
            )
            model = AutoModelForCausalLM.from_pretrained(
                self.config.llm_local_path,
                quantization_config=bnb,
                device_map="auto",
            )
            with self._lock:
                self._tok = tok
                self._model = model
            self._log("Local LLM loaded")
            return True
        except Exception as exc:
            self._log(f"Local LLM load failed: {exc}")
            return False
        finally:
            with self._lock:
                self._loading = False
            self._ready.set()

    def unload(self) -> bool:
        """Unload local model weights to reclaim RAM/VRAM."""
        with self._lock:
            if self._model is not None:
                self._model = None
                self._tok = None
                gc.collect()
                try:
                    import torch  # type: ignore

                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                except Exception:
                    pass
                self._log("Local LLM unloaded")
            self._loading = False
        return True

    def maybe_unload_before_gen(self, min_free_gb: float = 6.0) -> None:
        """Unload local LLM prior to ComfyUI sampling when free RAM is tight."""
        if self._model is None:
            return
        try:
            import psutil  # type: ignore

            free_gb = psutil.virtual_memory().available / (1024 ** 3)
        except Exception:
            free_gb = 99.0
        if free_gb < min_free_gb:
            self._log(f"Free RAM {free_gb:.1f}GB < {min_free_gb:.1f}GB; unloading local LLM")
            self.unload()

    def _call_openai_compat(
        self,
        messages: List[Dict[str, str]],
        max_len: int,
        do_sample: bool,
        temperature: float,
    ) -> Optional[str]:
        base = self.config.llm_api_base.rstrip("/")
        if base.endswith("/chat/completions"):
            url = base
        elif base.endswith("/v1"):
            url = f"{base}/chat/completions"
        else:
            url = f"{base}/v1/chat/completions"

        payload: Dict[str, Any] = {
            "model": self.config.llm_model or "qwen2.5:1.5b",
            "messages": messages,
            "max_tokens": int(max_len),
            "temperature": float(temperature) if do_sample else 0.0,
            "top_p": 0.9 if do_sample else 1.0,
        }
        headers = {"Content-Type": "application/json"}
        if self.config.llm_api_key:
            headers["Authorization"] = f"Bearer {self.config.llm_api_key}"

        req = urllib.request.Request(
            url,
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        opener = _build_opener(url)
        try:
            with opener.open(req, timeout=self.config.llm_timeout_sec) as resp:
                body = json.loads(resp.read().decode("utf-8"))
        except Exception as exc:
            self._log(f"OpenAI-compatible LLM request failed: {str(exc)[:140]}")
            return None

        # Standard OpenAI format: choices[0].message.content
        choices = body.get("choices")
        if isinstance(choices, list) and choices:
            msg = choices[0].get("message") or {}
            content = msg.get("content")
            if isinstance(content, str) and content.strip():
                self.last_backend = "openai"
                return content.strip()
        # Simple /chat compatibility format: {"response": "..."}
        resp_text = body.get("response")
        if isinstance(resp_text, str) and resp_text.strip():
            self.last_backend = "openai"
            return resp_text.strip()
        return None

    def generate(
        self,
        messages: List[Dict[str, str]],
        max_len: int = 400,
        do_sample: bool = False,
        temperature: float = 0.0,
    ) -> Optional[str]:
        """Generate text from configured LLM backend, or return None on fallback."""
        if self.config.llm_mode == "none":
            return None

        if self.is_api_configured:
            out = self._call_openai_compat(messages, max_len, do_sample, temperature)
            if out:
                return out
            if self.config.llm_mode == "openai":
                return None

        if self._model is None and not self.load_local():
            return None
        if self._model is None or self._tok is None:
            return None

        try:
            import torch  # type: ignore

            text = self._tok.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
            inputs = self._tok([text], return_tensors="pt").to(self._model.device)
            with torch.no_grad():
                ids = self._model.generate(
                    **inputs,
                    max_new_tokens=int(max_len),
                    do_sample=do_sample,
                    temperature=temperature if do_sample else None,
                    top_p=(0.9 if do_sample else 1.0),
                    repetition_penalty=1.1,
                )
            decoded = self._tok.decode(
                ids[0][inputs.input_ids.shape[1] :], skip_special_tokens=True
            )
            self.last_backend = "local"
            return decoded.strip()
        except Exception as exc:
            self._log(f"Local LLM inference error: {exc}")
            return None
