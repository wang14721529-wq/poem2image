"""Tests for AppConfig defaults, JSON file loading, and env/CLI overrides."""

from __future__ import annotations

import json
from pathlib import Path

from poem2image.config import AppConfig, DEFAULT_STEPS


def test_defaults_preserve_25_steps(tmp_path: Path):
    cfg = AppConfig(data_dir=str(tmp_path / "data"))
    assert DEFAULT_STEPS == 25
    assert cfg.default_steps == 25
    assert cfg.comfy_url == "http://127.0.0.1:8188"
    assert cfg.comfy_ws_url == "ws://127.0.0.1:8188"
    assert cfg.port == 7860


def test_https_comfy_url_derives_wss():
    cfg = AppConfig(comfy_url="https://comfy.example.com/")
    assert cfg.comfy_url == "https://comfy.example.com"
    assert cfg.comfy_ws_url == "wss://comfy.example.com"


def test_from_env_and_config_file(tmp_path: Path, monkeypatch):
    cfg_file = tmp_path / "poem2image.json"
    cfg_file.write_text(
        json.dumps({"port": 7900, "default_steps": 28, "comfy_url": "http://127.0.0.1:9188"}),
        encoding="utf-8",
    )
    monkeypatch.setenv("POEM2IMAGE_PORT", "7901")
    monkeypatch.setenv("POEM2IMAGE_LOW_MEM", "1")
    monkeypatch.setenv("POEM2IMAGE_LLM_MODE", "openai")

    cfg = AppConfig.from_env(
        config_file=str(cfg_file),
        overrides={"default_steps": 25, "data_dir": str(tmp_path / "data")},
    )
    assert cfg.port == 7901
    assert cfg.default_steps == 25
    assert cfg.comfy_url == "http://127.0.0.1:9188"
    assert cfg.low_mem is True
    assert cfg.llm_mode == "openai"

    pub = cfg.to_public_dict()
    assert pub["default_steps"] == 25
    assert "llm_api_key" not in pub
