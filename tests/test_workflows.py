"""Tests for pure ComfyUI workflow builders and resolution parsing."""

from __future__ import annotations

from pathlib import Path

from poem2image.config import DEFAULT_STEPS
from poem2image.workflows import (
    build_enhance_workflow,
    build_img2img_workflow,
    build_inpaint_workflow,
    build_txt2img_workflow,
    build_upscale_workflow,
    est_seconds,
    parse_resolution,
)


def test_parse_resolution_presets_and_custom():
    assert parse_resolution("auto", "moxin_ink_wash_xl.safetensors")[:2] == (1024, 1024)
    assert parse_resolution("auto", "v1-5-pruned.ckpt")[:2] == (768, 768)
    assert parse_resolution("landscape_1024x576", "sdxl.safetensors")[:2] == (1024, 576)
    assert parse_resolution("1280x720", "sdxl.safetensors")[:2] == (1280, 720)
    # Non-multiple of 8 falls back to auto
    assert parse_resolution("1001x720", "sdxl.safetensors")[:2] == (1024, 1024)


def test_txt2img_default_25_steps_and_lora_chain(tmp_path: Path):
    lora_dir = tmp_path / "loras"
    lora_dir.mkdir()
    (lora_dir / "ink_a.safetensors").write_bytes(b"x")
    (lora_dir / "ink_b.safetensors").write_bytes(b"y")

    wf = build_txt2img_workflow(
        prompt="misty mountains",
        negative="watermark",
        ckpt="moxin_ink_wash_xl.safetensors",
        seed=123,
        width=1024,
        height=1024,
        use_lora=True,
        lora_list=[
            {"name": "ink_a.safetensors", "strength_model": 0.7, "strength_clip": 0.2},
            {"name": "ink_b.safetensors", "strength_model": 0.5, "strength_clip": 0.0},
            {"name": "missing.safetensors", "strength_model": 0.5},
        ],
        lora_dir=lora_dir,
    )
    assert wf["3"]["inputs"]["steps"] == DEFAULT_STEPS == 25
    assert wf["10"]["class_type"] == "LoraLoader"
    assert wf["11"]["class_type"] == "LoraLoader"
    assert "12" not in wf
    assert wf["11"]["inputs"]["model"] == ["10", 0]
    assert wf["3"]["inputs"]["model"] == ["11", 0]
    assert wf["6"]["inputs"]["clip"] == ["11", 1]
    assert est_seconds(wf) >= 8


def test_lora_skipped_for_sd15_checkpoint(tmp_path: Path):
    lora_dir = tmp_path / "loras"
    lora_dir.mkdir()
    (lora_dir / "ink_a.safetensors").write_bytes(b"x")

    wf = build_txt2img_workflow(
        prompt="misty mountains",
        negative="watermark",
        ckpt="v1-5-pruned.safetensors",
        seed=1,
        width=768,
        height=768,
        use_lora=True,
        lora_list=[{"name": "ink_a.safetensors", "strength_model": 0.8}],
        lora_dir=lora_dir,
    )
    assert wf["3"]["inputs"]["model"] == ["4", 0]
    assert not any(v["class_type"] == "LoraLoader" for v in wf.values())


def test_img2img_and_inpaint_workflows():
    i2i = build_img2img_workflow(
        init_name="base.png",
        prompt="ink wash river",
        negative="blurry",
        ckpt="moxin_ink_wash_xl.safetensors",
        seed=7,
        width=1024,
        height=768,
        denoise=0.65,
    )
    assert i2i["5"]["inputs"]["image"] == "base.png"
    assert i2i["3"]["inputs"]["steps"] == 25
    assert i2i["3"]["inputs"]["denoise"] == 0.65

    inp = build_inpaint_workflow(
        base_name="base.png",
        mask_name="mask.png",
        prompt="dusk crows",
        negative="text",
        seed=9,
        ckpt="sd-v1-5-inpainting.ckpt",
    )
    assert inp["3"]["inputs"]["steps"] == 25
    assert inp["10"]["class_type"] == "VAEEncodeForInpaint"
    assert inp["12"]["inputs"]["image"] == "mask.png"
    assert inp["13"]["inputs"]["channel"] == "red"


def test_upscale_and_enhance_workflows():
    wf_hr, note_hr = build_upscale_workflow(
        "img.png", "moxin_ink_wash_xl.safetensors", "p", "n", None, 1, 2.0, "hires", 512, 512
    )
    assert wf_hr["3b"]["inputs"]["steps"] == 25
    assert wf_hr["5"]["inputs"]["width"] == 1024
    assert "latent" in note_hr

    wf_sr, note_sr = build_upscale_workflow(
        "img.png", "", "", "", None, 1, 4.0, "esrgan", 512, 512
    )
    assert wf_sr["11"]["class_type"] == "ImageUpscaleWithModel"
    assert "RealESRGAN" in note_sr

    enh_2x = build_enhance_workflow("src.png", scale=2.0)
    assert "4" in enh_2x and enh_2x["4"]["inputs"]["scale_by"] == 0.5

    enh_4x = build_enhance_workflow("src.png", scale=4.0)
    assert "4" not in enh_4x
    assert enh_4x["9"]["inputs"]["images"] == ["3", 0]
