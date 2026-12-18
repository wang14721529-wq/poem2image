"""Pure ComfyUI workflow builders for Poem2Image.

All functions in this module are pure data builders (no network calls) so they
can be inspected, serialized from the CLI, and unit-tested without ComfyUI.
Default sampling steps is 25 (DPM++ 2M Karras, CFG 7.0).
"""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

from .config import DEFAULT_CFG, DEFAULT_ENHANCE_MODEL, DEFAULT_SAMPLER, DEFAULT_SCHEDULER, DEFAULT_STEPS


RES_PRESETS: List[Tuple[str, str, Optional[int], Optional[int], str]] = [
    ("auto", "自动（按模型选择）", None, None, "all"),
    ("sq_512", "512×512 方图", 512, 512, "sd"),
    ("sq_768", "768×768 方图", 768, 768, "sd"),
    ("portrait_512x768", "512×768 竖图", 512, 768, "sd"),
    ("portrait_768x1024", "768×1024 竖图", 768, 1024, "sd"),
    ("landscape_768x512", "768×512 横图", 768, 512, "sd"),
    ("landscape_1024x576", "1024×576 横图", 1024, 576, "sd-xl"),
    ("sq_1024", "1024×1024 方图 (SDXL)", 1024, 1024, "sd-xl"),
    ("portrait_832x1216", "832×1216 SDXL 竖图", 832, 1216, "sd-xl"),
    ("landscape_1216x832", "1216×832 SDXL 横图", 1216, 832, "sd-xl"),
]


def is_sdxl_model(ckpt_name: str) -> bool:
    return bool(re.search(r"xl|sdxl", ckpt_name or "", re.I))


def parse_resolution(value: Optional[str], ckpt_name: str = "") -> Tuple[int, int, str]:
    """Parse a preset key or ``WxH`` string into ``(width, height, label)``."""
    ckpt_lower = (ckpt_name or "").lower()
    m = re.match(r"^\s*(\d{2,4})\s*[x×]\s*(\d{2,4})\s*$", value or "", re.I)
    if m:
        w, h = int(m.group(1)), int(m.group(2))
        if w % 8 == 0 and h % 8 == 0 and 64 <= w <= 1536 and 64 <= h <= 1536:
            return w, h, f"{w}×{h}（自定义）"

    for key, label, w, h, _suit in RES_PRESETS:
        if key == value:
            if w is None or h is None:
                side = 1024 if ("xl" in ckpt_lower or "sdxl" in ckpt_lower) else 768
                return side, side, f"{label} → {side}×{side}"
            return w, h, label

    side = 1024 if ("xl" in ckpt_lower or "sdxl" in ckpt_lower) else 768
    return side, side, f"自动 → {side}×{side}"


def _inject_lora_chain(
    wf: Dict[str, Any],
    ckpt: str,
    use_lora: bool,
    lora_list: Optional[List[Dict[str, Any]]] = None,
    lora_path: Optional[Union[str, Path]] = None,
    lora_strength: float = 0.8,
    strength_clip: float = 0.0,
    lora_dir: Optional[Union[str, Path]] = None,
    validate_files: bool = True,
) -> Dict[str, Any]:
    """Chain one or more ``LoraLoader`` nodes after CheckpointLoaderSimple ("4").

    Only applies when ``use_lora`` is True and the checkpoint is SDXL (since
    SDXL LoRAs are incompatible with SD 1.5 UNets).
    """
    if not use_lora or not is_sdxl_model(ckpt):
        return wf

    loras: List[Dict[str, Any]] = list(lora_list or [])
    if not loras and lora_path:
        lp = Path(lora_path)
        if not validate_files or lp.exists():
            loras.append(
                {
                    "name": lp.name,
                    "strength_model": float(lora_strength),
                    "strength_clip": float(strength_clip),
                }
            )

    valid: List[Dict[str, Any]] = []
    ldir = Path(lora_dir) if lora_dir else None
    for lr in loras:
        if not isinstance(lr, dict):
            continue
        name = (lr.get("name") or "").strip()
        if not name:
            continue
        if validate_files and ldir is not None:
            if not (ldir / name).exists():
                continue
        valid.append(lr)

    if not valid:
        return wf

    prev_model: List[Any] = ["4", 0]
    prev_clip: List[Any] = ["4", 1]
    numeric_ids = [int(k) for k in wf.keys() if str(k).isdigit()]
    nid = (max(numeric_ids) if numeric_ids else 10) + 1

    for lr in valid:
        wf[str(nid)] = {
            "class_type": "LoraLoader",
            "inputs": {
                "model": prev_model,
                "clip": prev_clip,
                "lora_name": lr["name"].replace("/", os.sep),
                "strength_model": float(lr.get("strength_model", lora_strength)),
                "strength_clip": float(lr.get("strength_clip", strength_clip)),
            },
        }
        prev_model, prev_clip = [str(nid), 0], [str(nid), 1]
        nid += 1

    wf["3"]["inputs"]["model"] = prev_model
    wf["6"]["inputs"]["clip"] = prev_clip
    wf["7"]["inputs"]["clip"] = prev_clip
    return wf


def build_txt2img_workflow(
    prompt: str,
    negative: str,
    ckpt: str,
    seed: int,
    width: int,
    height: int,
    steps: Optional[int] = None,
    sampler: str = DEFAULT_SAMPLER,
    scheduler: str = DEFAULT_SCHEDULER,
    cfg: float = DEFAULT_CFG,
    batch_size: int = 1,
    use_lora: bool = True,
    lora_path: Optional[Union[str, Path]] = None,
    lora_strength: float = 0.8,
    lora_list: Optional[List[Dict[str, Any]]] = None,
    lora_dir: Optional[Union[str, Path]] = None,
    validate_lora_files: bool = True,
    filename_prefix: str = "poem2image",
) -> Dict[str, Any]:
    """Standard Stable Diffusion / SDXL txt2img workflow (default 25 steps)."""
    eff_steps = int(steps) if steps else DEFAULT_STEPS
    wf: Dict[str, Any] = {
        "3": {
            "class_type": "KSampler",
            "inputs": {
                "seed": int(seed),
                "steps": eff_steps,
                "cfg": float(cfg),
                "sampler_name": sampler,
                "scheduler": scheduler,
                "denoise": 1.0,
                "model": ["4", 0],
                "positive": ["6", 0],
                "negative": ["7", 0],
                "latent_image": ["5", 0],
            },
        },
        "4": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": ckpt}},
        "5": {
            "class_type": "EmptyLatentImage",
            "inputs": {
                "width": int(width),
                "height": int(height),
                "batch_size": max(1, int(batch_size)),
            },
        },
        "6": {"class_type": "CLIPTextEncode", "inputs": {"text": prompt, "clip": ["4", 1]}},
        "7": {"class_type": "CLIPTextEncode", "inputs": {"text": negative, "clip": ["4", 1]}},
        "8": {"class_type": "VAEDecode", "inputs": {"samples": ["3", 0], "vae": ["4", 2]}},
        "9": {
            "class_type": "SaveImage",
            "inputs": {"filename_prefix": filename_prefix, "images": ["8", 0]},
        },
    }
    return _inject_lora_chain(
        wf,
        ckpt=ckpt,
        use_lora=use_lora,
        lora_list=lora_list,
        lora_path=lora_path,
        lora_strength=lora_strength,
        lora_dir=lora_dir,
        validate_files=validate_lora_files,
    )


def build_img2img_workflow(
    init_name: str,
    prompt: str,
    negative: str,
    ckpt: str,
    seed: int,
    width: int,
    height: int,
    denoise: float = 0.7,
    steps: Optional[int] = None,
    use_lora: bool = False,
    lora_list: Optional[List[Dict[str, Any]]] = None,
    lora_dir: Optional[Union[str, Path]] = None,
    validate_lora_files: bool = True,
    sampler: str = DEFAULT_SAMPLER,
    scheduler: str = DEFAULT_SCHEDULER,
    cfg: float = DEFAULT_CFG,
) -> Dict[str, Any]:
    """Image-to-image workflow: LoadImage -> ImageScale -> VAEEncode -> KSampler."""
    eff_steps = int(steps) if steps else DEFAULT_STEPS
    wf: Dict[str, Any] = {
        "4": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": ckpt}},
        "5": {"class_type": "LoadImage", "inputs": {"image": init_name}},
        "5s": {
            "class_type": "ImageScale",
            "inputs": {
                "image": ["5", 0],
                "width": int(width),
                "height": int(height),
                "upscale_method": "bilinear",
                "crop": "disabled",
            },
        },
        "6": {"class_type": "CLIPTextEncode", "inputs": {"text": prompt, "clip": ["4", 1]}},
        "7": {"class_type": "CLIPTextEncode", "inputs": {"text": negative, "clip": ["4", 1]}},
        "10": {"class_type": "VAEEncode", "inputs": {"pixels": ["5s", 0], "vae": ["4", 2]}},
        "3": {
            "class_type": "KSampler",
            "inputs": {
                "seed": int(seed),
                "steps": eff_steps,
                "cfg": float(cfg),
                "sampler_name": sampler,
                "scheduler": scheduler,
                "denoise": max(0.0, min(1.0, float(denoise))),
                "model": ["4", 0],
                "positive": ["6", 0],
                "negative": ["7", 0],
                "latent_image": ["10", 0],
            },
        },
        "8": {"class_type": "VAEDecode", "inputs": {"samples": ["3", 0], "vae": ["4", 2]}},
        "9": {
            "class_type": "SaveImage",
            "inputs": {"filename_prefix": "poem_img2img", "images": ["8", 0]},
        },
    }
    return _inject_lora_chain(
        wf,
        ckpt=ckpt,
        use_lora=use_lora,
        lora_list=lora_list,
        lora_dir=lora_dir,
        validate_files=validate_lora_files,
    )


def build_inpaint_workflow(
    base_name: str,
    mask_name: str,
    prompt: str,
    negative: str,
    seed: int,
    steps: Optional[int] = None,
    ckpt: str = "sd-v1-5-inpainting.ckpt",
    denoise: float = 0.65,
    use_lora: bool = False,
    lora_path: Optional[Union[str, Path]] = None,
    lora_strength: float = 0.8,
    strength_clip: float = 0.0,
    lora_list: Optional[List[Dict[str, Any]]] = None,
    lora_dir: Optional[Union[str, Path]] = None,
    validate_lora_files: bool = True,
) -> Dict[str, Any]:
    """Inpainting workflow using a dedicated mask LoadImage + ImageToMask (red channel)."""
    eff_steps = int(steps) if steps else DEFAULT_STEPS
    wf: Dict[str, Any] = {
        "3": {
            "class_type": "KSampler",
            "inputs": {
                "seed": int(seed),
                "steps": eff_steps,
                "cfg": DEFAULT_CFG,
                "sampler_name": DEFAULT_SAMPLER,
                "scheduler": DEFAULT_SCHEDULER,
                "denoise": float(denoise),
                "model": ["4", 0],
                "positive": ["6", 0],
                "negative": ["7", 0],
                "latent_image": ["10", 0],
            },
        },
        "4": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": ckpt}},
        "5": {"class_type": "LoadImage", "inputs": {"image": base_name}},
        "6": {"class_type": "CLIPTextEncode", "inputs": {"text": prompt, "clip": ["4", 1]}},
        "7": {"class_type": "CLIPTextEncode", "inputs": {"text": negative, "clip": ["4", 1]}},
        "8": {"class_type": "VAEDecode", "inputs": {"samples": ["3", 0], "vae": ["4", 2]}},
        "9": {
            "class_type": "SaveImage",
            "inputs": {"filename_prefix": "poem_inpaint", "images": ["8", 0]},
        },
        "10": {
            "class_type": "VAEEncodeForInpaint",
            "inputs": {
                "pixels": ["5", 0],
                "vae": ["4", 2],
                "mask": ["13", 0],
                "grow_mask_by": 6,
            },
        },
        "12": {"class_type": "LoadImage", "inputs": {"image": mask_name}},
        "13": {
            "class_type": "ImageToMask",
            "inputs": {"image": ["12", 0], "channel": "red"},
        },
    }
    return _inject_lora_chain(
        wf,
        ckpt=ckpt,
        use_lora=use_lora,
        lora_list=lora_list,
        lora_path=lora_path,
        lora_strength=lora_strength,
        strength_clip=strength_clip,
        lora_dir=lora_dir,
        validate_files=validate_lora_files,
    )


def build_upscale_workflow(
    image_name: str,
    ckpt: str,
    prompt: str,
    negative: str,
    steps: Optional[int],
    seed: int,
    scale: float,
    method: str,
    orig_w: int,
    orig_h: int,
    esrgan_model: str = DEFAULT_ENHANCE_MODEL,
) -> Tuple[Dict[str, Any], str]:
    """High-res fix (latent upscale + KSampler) or pure 4x RealESRGAN upscale."""
    eff_steps = int(steps) if steps else DEFAULT_STEPS
    tw = max(8, round(orig_w * scale / 8) * 8)
    th = max(8, round(orig_h * scale / 8) * 8)

    if method == "esrgan":
        wf: Dict[str, Any] = {
            "2": {"class_type": "LoadImage", "inputs": {"image": image_name}},
            "10": {"class_type": "UpscaleModelLoader", "inputs": {"model_name": esrgan_model}},
            "11": {
                "class_type": "ImageUpscaleWithModel",
                "inputs": {"upscale_model": ["10", 0], "image": ["2", 0]},
            },
            "9": {
                "class_type": "SaveImage",
                "inputs": {"filename_prefix": "poem_sr", "images": ["11", 0]},
            },
        }
        return wf, f"4x 超分（RealESRGAN，{tw}×{th}）"

    wf = {
        "4": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": ckpt}},
        "2": {"class_type": "LoadImage", "inputs": {"image": image_name}},
        "3": {"class_type": "VAEEncode", "inputs": {"pixels": ["2", 0], "vae": ["4", 2]}},
        "5": {
            "class_type": "LatentUpscale",
            "inputs": {
                "samples": ["3", 0],
                "upscale_method": "nearest-exact",
                "width": tw,
                "height": th,
                "crop": "disabled",
            },
        },
        "6": {"class_type": "CLIPTextEncode", "inputs": {"text": prompt, "clip": ["4", 1]}},
        "7": {"class_type": "CLIPTextEncode", "inputs": {"text": negative, "clip": ["4", 1]}},
        "3b": {
            "class_type": "KSampler",
            "inputs": {
                "seed": int(seed),
                "steps": eff_steps,
                "cfg": DEFAULT_CFG,
                "sampler_name": DEFAULT_SAMPLER,
                "scheduler": DEFAULT_SCHEDULER,
                "denoise": 0.35,
                "model": ["4", 0],
                "positive": ["6", 0],
                "negative": ["7", 0],
                "latent_image": ["5", 0],
            },
        },
        "8": {"class_type": "VAEDecode", "inputs": {"samples": ["3b", 0], "vae": ["4", 2]}},
        "9": {
            "class_type": "SaveImage",
            "inputs": {"filename_prefix": "poem_hr", "images": ["8", 0]},
        },
    }
    return wf, f"高清修复（latent ×{scale:g} 重绘，{tw}×{th}）"


def build_enhance_workflow(
    image_name: str,
    model_name: str = DEFAULT_ENHANCE_MODEL,
    scale: float = 2.0,
) -> Dict[str, Any]:
    """Standalone super-resolution workflow for arbitrary uploaded images (1x/2x/4x)."""
    wf: Dict[str, Any] = {
        "1": {"class_type": "LoadImage", "inputs": {"image": image_name}},
        "2": {"class_type": "UpscaleModelLoader", "inputs": {"model_name": model_name}},
        "3": {
            "class_type": "ImageUpscaleWithModel",
            "inputs": {"upscale_model": ["2", 0], "image": ["1", 0]},
        },
    }
    last = "3"
    if abs(float(scale) - 4.0) > 0.01:
        wf["4"] = {
            "class_type": "ImageScaleBy",
            "inputs": {
                "image": ["3", 0],
                "upscale_method": "lanczos",
                "scale_by": round(float(scale) / 4.0, 4),
            },
        }
        last = "4"
    wf["9"] = {
        "class_type": "SaveImage",
        "inputs": {"filename_prefix": "poem_enhance", "images": [last, 0]},
    }
    return wf


def est_seconds(workflow: Dict[str, Any]) -> int:
    """Rough duration estimate (seconds) used for progress bar fallback."""
    ckpt = workflow.get("4", {}).get("inputs", {}).get("ckpt_name", "").lower()
    sampler = workflow.get("3", workflow.get("3b", {})).get("inputs", {})
    steps = int(sampler.get("steps", DEFAULT_STEPS))
    latent = workflow.get("5", {}).get("inputs", {})
    w = int(latent.get("width", 768))
    h = int(latent.get("height", 768))
    batch = int(latent.get("batch_size", 1))
    is_xl = "xl" in ckpt or "sdxl" in ckpt
    sec_per_step = 2.5 if is_xl else 0.7
    area_factor = (w * h) / (1024 * 1024 if is_xl else 768 * 768)
    return max(8, int(steps * sec_per_step * max(0.5, area_factor) * max(1, batch)))
