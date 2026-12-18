"""Configuration loader for Poem2Image.

Supports defaults, optional JSON config file, environment variables, and CLI
overrides without hard-coding machine-specific paths.
"""

from __future__ import annotations

import json
import os
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional


DEFAULT_STEPS = 25
DEFAULT_CFG = 7.0
DEFAULT_SAMPLER = "dpmpp_2m"
DEFAULT_SCHEDULER = "karras"
DEFAULT_ENHANCE_MODEL = "RealESRGAN_x4plus.pth"


def _env_str(primary: str, fallback: Optional[str] = None, default: str = "") -> str:
    val = os.environ.get(primary)
    if val is not None and val != "":
        return val
    if fallback:
        val2 = os.environ.get(fallback)
        if val2 is not None and val2 != "":
            return val2
    return default


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name)
    if raw is None or raw == "":
        return default
    try:
        return int(raw)
    except ValueError:
        return default


def _env_float(name: str, default: float) -> float:
    raw = os.environ.get(name)
    if raw is None or raw == "":
        return default
    try:
        return float(raw)
    except ValueError:
        return default


def _env_bool(primary: str, fallback: Optional[str] = None, default: bool = False) -> bool:
    raw = _env_str(primary, fallback, "")
    if raw == "":
        return default
    return raw.strip().lower() in ("1", "true", "yes", "on")


@dataclass
class AppConfig:
    """Runtime configuration for the Poem2Image server and core modules."""

    # Web server
    host: str = "127.0.0.1"
    port: int = 7860

    # ComfyUI backend
    comfy_url: str = "http://127.0.0.1:8188"
    comfy_dir: str = ""
    comfy_output_dir: str = ""
    comfy_python: str = ""
    comfy_args: List[str] = field(
        default_factory=lambda: ["--listen", "127.0.0.1", "--port", "8188", "--lowvram"]
    )
    checkpoints_dir: str = ""
    lora_dir: str = ""
    default_lora: str = ""
    lora_strength: float = 0.8
    lora_presets_file: str = ""

    # Generation defaults (preserve 25 steps default)
    default_steps: int = DEFAULT_STEPS
    default_cfg: float = DEFAULT_CFG
    default_sampler: str = DEFAULT_SAMPLER
    default_scheduler: str = DEFAULT_SCHEDULER
    gen_timeout_sec: int = 1800
    ckpt_min_mb: int = 300
    batch_max: int = 100
    enhance_max_side: int = 2048
    enhance_default_model: str = DEFAULT_ENHANCE_MODEL

    # Optional LLM prompt writer
    # mode: "auto" (try OpenAI-compatible API -> local path -> rule fallback),
    #       "openai", "local", or "none"
    llm_mode: str = "auto"
    llm_api_base: str = ""
    llm_api_key: str = ""
    llm_model: str = "qwen2.5:1.5b"
    llm_local_path: str = ""
    llm_timeout_sec: int = 120
    storyboard_use_llm: bool = False
    low_mem: bool = False

    # Data & persistence directory (gallery, batch history, feedback, logs)
    data_dir: str = ""

    def __post_init__(self) -> None:
        self.comfy_url = self.comfy_url.rstrip("/")
        if not self.comfy_python:
            self.comfy_python = sys.executable
        if not self.data_dir:
            self.data_dir = str(Path.cwd() / "poem2image_data")
        if self.default_steps <= 0:
            self.default_steps = DEFAULT_STEPS

    @property
    def comfy_ws_url(self) -> str:
        if self.comfy_url.startswith("https://"):
            return "wss://" + self.comfy_url[len("https://") :]
        if self.comfy_url.startswith("http://"):
            return "ws://" + self.comfy_url[len("http://") :]
        return self.comfy_url

    @property
    def data_path(self) -> Path:
        return Path(self.data_dir)

    @property
    def gallery_file(self) -> Path:
        return self.data_path / "gallery.jsonl"

    @property
    def batch_history_file(self) -> Path:
        return self.data_path / "batch_history.json"

    @property
    def feedback_file(self) -> Path:
        return self.data_path / "feedback.jsonl"

    @property
    def log_file(self) -> Path:
        return self.data_path / "poem2image.log"

    @property
    def resolved_output_dir(self) -> Path:
        if self.comfy_output_dir:
            return Path(self.comfy_output_dir)
        if self.comfy_dir:
            return Path(self.comfy_dir) / "output"
        return self.data_path / "outputs"

    @property
    def resolved_checkpoints_dirs(self) -> List[Path]:
        dirs: List[Path] = []
        if self.checkpoints_dir:
            dirs.append(Path(self.checkpoints_dir))
        if self.comfy_dir:
            p = Path(self.comfy_dir) / "models" / "checkpoints"
            if p not in dirs:
                dirs.append(p)
        return dirs

    @property
    def resolved_lora_dir(self) -> Optional[Path]:
        if self.lora_dir:
            return Path(self.lora_dir)
        if self.comfy_dir:
            p = Path(self.comfy_dir) / "models" / "loras"
            if p.is_dir():
                return p
        return None

    @property
    def default_lora_path(self) -> Optional[Path]:
        if not self.default_lora:
            return None
        p = Path(self.default_lora)
        if p.is_absolute():
            return p
        ldir = self.resolved_lora_dir
        return (ldir / self.default_lora) if ldir else p

    def ensure_dirs(self) -> None:
        self.data_path.mkdir(parents=True, exist_ok=True)
        self.resolved_output_dir.mkdir(parents=True, exist_ok=True)

    def to_public_dict(self) -> Dict[str, Any]:
        """Return a sanitized summary safe to expose in /api/status."""
        return {
            "host": self.host,
            "port": self.port,
            "comfy_url": self.comfy_url,
            "comfy_dir_configured": bool(self.comfy_dir),
            "lora_dir_configured": self.resolved_lora_dir is not None,
            "default_steps": self.default_steps,
            "llm_mode": self.llm_mode,
            "llm_api_configured": bool(self.llm_api_base),
            "llm_local_configured": bool(self.llm_local_path),
            "low_mem": self.low_mem,
            "data_dir": str(self.data_path),
        }

    @classmethod
    def from_env(
        cls,
        config_file: Optional[str] = None,
        overrides: Optional[Dict[str, Any]] = None,
    ) -> "AppConfig":
        """Load configuration from optional JSON file, then env vars, then CLI overrides."""
        data: Dict[str, Any] = {}

        cfg_path = config_file or os.environ.get("POEM2IMAGE_CONFIG", "")
        if cfg_path and os.path.isfile(cfg_path):
            with open(cfg_path, "r", encoding="utf-8") as fh:
                loaded = json.load(fh)
                if isinstance(loaded, dict):
                    data.update(loaded)

        env_map: Dict[str, Any] = {
            "host": _env_str("POEM2IMAGE_HOST", default=""),
            "port": _env_int("POEM2IMAGE_PORT", 0) or None,
            "comfy_url": _env_str("POEM2IMAGE_COMFY_URL", default=""),
            "comfy_dir": _env_str("POEM2IMAGE_COMFY_DIR", default=""),
            "comfy_output_dir": _env_str("POEM2IMAGE_COMFY_OUTPUT_DIR", default=""),
            "comfy_python": _env_str("POEM2IMAGE_COMFY_PYTHON", default=""),
            "checkpoints_dir": _env_str("POEM2IMAGE_CHECKPOINTS_DIR", default=""),
            "lora_dir": _env_str("POEM2IMAGE_LORA_DIR", default=""),
            "default_lora": _env_str("POEM2IMAGE_DEFAULT_LORA", default=""),
            "lora_presets_file": _env_str("POEM2IMAGE_LORA_PRESETS", default=""),
            "default_steps": _env_int("POEM2IMAGE_STEPS", 0) or None,
            "gen_timeout_sec": _env_int("POEM2IMAGE_TIMEOUT", 0) or None,
            "ckpt_min_mb": _env_int("POEM2IMAGE_CKPT_MIN_MB", 0) or None,
            "llm_mode": _env_str("POEM2IMAGE_LLM_MODE", default=""),
            "llm_api_base": _env_str("POEM2IMAGE_LLM_API_BASE", default=""),
            "llm_api_key": _env_str("POEM2IMAGE_LLM_API_KEY", "OPENAI_API_KEY", ""),
            "llm_model": _env_str("POEM2IMAGE_LLM_MODEL", default=""),
            "llm_local_path": _env_str("POEM2IMAGE_LLM_LOCAL_PATH", "POEM_LLM_PATH", ""),
            "data_dir": _env_str("POEM2IMAGE_DATA_DIR", default=""),
        }

        for k, v in env_map.items():
            if v not in ("", None):
                data[k] = v

        if os.environ.get("POEM2IMAGE_LORA_STRENGTH"):
            data["lora_strength"] = _env_float("POEM2IMAGE_LORA_STRENGTH", 0.8)
        if os.environ.get("POEM2IMAGE_LOW_MEM") or os.environ.get("POEM_LOWMEM"):
            data["low_mem"] = _env_bool("POEM2IMAGE_LOW_MEM", "POEM_LOWMEM", False)
        if os.environ.get("POEM2IMAGE_STORYBOARD_LLM") or os.environ.get("STORYBOARD_USE_LLM"):
            data["storyboard_use_llm"] = _env_bool(
                "POEM2IMAGE_STORYBOARD_LLM", "STORYBOARD_USE_LLM", False
            )

        if overrides:
            for k, v in overrides.items():
                if v is not None and v != "":
                    data[k] = v

        valid_fields = set(cls.__dataclass_fields__.keys())
        filtered = {k: v for k, v in data.items() if k in valid_fields}
        return cls(**filtered)
