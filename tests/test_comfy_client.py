"""Tests for ComfyClient against the localhost mock ComfyUI HTTP server."""

from __future__ import annotations

import threading
from pathlib import Path

from poem2image.comfy import ComfyClient
from poem2image.config import AppConfig
from poem2image.workflows import build_txt2img_workflow


def test_comfy_client_models_and_corrupt_check(tmp_path: Path, mock_comfy):
    url, state = mock_comfy
    ckpt_dir = tmp_path / "checkpoints"
    ckpt_dir.mkdir()
    # Small dummy file triggers corrupt flag (< ckpt_min_mb)
    (ckpt_dir / "sd_xl_base_1.0.safetensors").write_bytes(b"tiny")

    cfg = AppConfig(comfy_url=url, checkpoints_dir=str(ckpt_dir), ckpt_min_mb=1)
    client = ComfyClient(cfg, poll_interval=0.05)

    assert client.is_available() is True
    models = client.get_models()
    by_name = {m["name"]: m for m in models}
    assert "moxin_ink_wash_xl.safetensors" in by_name
    assert by_name["moxin_ink_wash_xl.safetensors"]["style"] == "国风水墨风"
    assert by_name["sd_xl_base_1.0.safetensors"].get("corrupt") is True

    # Also test newer ComfyUI object_info schema
    state.new_object_info_schema = True
    models_new = client.get_models()
    assert len(models_new) == 3

    assert "RealESRGAN_x4plus.pth" in client.get_upscale_models()
    assert len(client.list_loras()) == 2


def test_comfy_client_generate_multi_and_error_modes(mock_comfy):
    url, state = mock_comfy
    cfg = AppConfig(comfy_url=url)
    client = ComfyClient(cfg, poll_interval=0.02)

    wf = build_txt2img_workflow(
        prompt="ink wash mountains",
        negative="watermark",
        ckpt="moxin_ink_wash_xl.safetensors",
        seed=42,
        width=512,
        height=512,
        batch_size=4,
        use_lora=False,
    )
    imgs, fns, err = client.generate(wf, multi=True, use_ws=False)
    assert err is None
    assert len(imgs) == 4
    assert len(fns) == 4

    # Execution error reported immediately
    state.mode = "error"
    imgs_e, fns_e, err_e = client.generate(wf, use_ws=False)
    assert imgs_e == [] and fns_e == []
    assert err_e and "Simulated CUDA OOM" in err_e

    # Cache hit (completed with empty outputs)
    state.mode = "cache_hit"
    _, _, err_c = client.generate(wf, use_ws=False)
    assert err_c and "缓存" in err_c

    # Stop event before submit
    state.mode = "ok"
    stop = threading.Event()
    stop.set()
    _, _, err_s = client.generate(wf, stop_event=stop, use_ws=False)
    assert err_s == "已停止"

    assert client.interrupt() is True
    assert state.interrupted is True
