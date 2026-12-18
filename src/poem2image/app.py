"""Flask application factory and REST API routes for Poem2Image."""

from __future__ import annotations

import base64
import io
import json
import os
import random
import re
import sys
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional

from flask import Flask, Response, jsonify, render_template, request, send_from_directory
from PIL import Image

from .comfy import ComfyClient, ComfyProcessManager
from .config import AppConfig, DEFAULT_ENHANCE_MODEL
from .history import BatchStore, FeedbackStore, GalleryStore, LogBuffer
from .llm import LLMClient
from .prompts import (
    DEFAULT_NEGATIVE,
    GUOFENG_SUBSTYLES,
    IMAGERY_DICT,
    SAMPLE_POEMS,
    apply_weights,
    auto_negative_prompt,
    detect_imagery_cn,
    ensure_imagery,
    expand_prompt,
    optimize_prompt,
    pick_mood,
    plan_prompts,
    refine_prompt,
    storyboard,
    style_suffix,
)
from .tasks import TaskManager
from .workflows import (
    RES_PRESETS,
    build_enhance_workflow,
    build_inpaint_workflow,
    build_txt2img_workflow,
    build_upscale_workflow,
    is_sdxl_model,
    parse_resolution,
)


def _safe_filename(name: Optional[str]) -> Optional[str]:
    cleaned = (name or "").strip()
    if not cleaned or "/" in cleaned or "\\" in cleaned or ".." in cleaned or "\x00" in cleaned:
        return None
    if not re.match(r"^[\w\u4e00-\u9fff\-\.\(\) \[\]_]+$", cleaned, re.U):
        return None
    return cleaned


def _parse_lora_list(data: Dict[str, Any], default_strength: float) -> List[Dict[str, Any]]:
    raw_list = data.get("lora_list")
    loras: List[Dict[str, Any]] = []
    if isinstance(raw_list, list):
        for it in raw_list:
            if not isinstance(it, dict):
                continue
            name = (it.get("name") or "").strip()
            if not name:
                continue
            try:
                sm = float(it.get("strength_model", default_strength))
            except Exception:
                sm = default_strength
            try:
                sc = float(it.get("strength_clip", 0.0))
            except Exception:
                sc = 0.0
            loras.append({"name": name, "strength_model": sm, "strength_clip": sc})
    else:
        name = (data.get("lora_name") or "").strip()
        if name:
            try:
                sm = (
                    float(data["lora_strength"])
                    if data.get("lora_strength") not in (None, "")
                    else default_strength
                )
            except Exception:
                sm = default_strength
            try:
                sc = (
                    float(data["lora_strength_clip"])
                    if data.get("lora_strength_clip") not in (None, "")
                    else 0.0
                )
            except Exception:
                sc = 0.0
            loras.append({"name": name, "strength_model": sm, "strength_clip": sc})
    return loras


def _system_memory_info() -> Dict[str, Any]:
    mem_avail_mb = 0
    mem_pct = 0.0
    vram_mb = 0
    try:
        import psutil  # type: ignore

        vm = psutil.virtual_memory()
        mem_avail_mb = int(vm.available // (1024 * 1024))
        mem_pct = float(vm.percent)
    except Exception:
        pass
    try:
        torch_mod = sys.modules.get("torch")
        if torch_mod is not None and torch_mod.cuda.is_available():
            vram_mb = int(torch_mod.cuda.memory_allocated() // (1024 * 1024))
    except Exception:
        pass
    return {"mem_available_mb": mem_avail_mb, "mem_percent": mem_pct, "vram_mb": vram_mb}


def create_app(
    config: Optional[AppConfig] = None,
    comfy_client: Optional[ComfyClient] = None,
    llm_client: Optional[LLMClient] = None,
) -> Flask:
    """Create and wire a self-contained Poem2Image Flask application."""
    cfg = config or AppConfig.from_env()
    cfg.ensure_dirs()

    pkg_dir = Path(__file__).resolve().parent
    app = Flask(
        __name__,
        template_folder=str(pkg_dir / "templates"),
        static_folder=str(pkg_dir / "static"),
    )

    logs = LogBuffer(cfg.log_file)
    comfy = comfy_client or ComfyClient(cfg, log_fn=logs.write)
    comfy_proc = ComfyProcessManager(cfg, comfy, log_fn=logs.write)
    llm = llm_client or LLMClient(cfg, log_fn=logs.write)
    gallery = GalleryStore(cfg.gallery_file)
    batches = BatchStore(cfg.batch_history_file)
    feedback = FeedbackStore(cfg.feedback_file)
    tasks = TaskManager(cfg, comfy, comfy_proc, llm, gallery, batches, logs)

    # Expose components on app.extensions for tests & programmatic consumers
    app.extensions["poem2image"] = {
        "config": cfg,
        "comfy": comfy,
        "comfy_proc": comfy_proc,
        "llm": llm,
        "gallery": gallery,
        "batches": batches,
        "feedback": feedback,
        "tasks": tasks,
        "logs": logs,
    }

    @app.after_request
    def _add_cors(resp: Response) -> Response:
        resp.headers["Access-Control-Allow-Origin"] = "*"
        resp.headers["Access-Control-Allow-Methods"] = "GET, POST, DELETE, OPTIONS"
        resp.headers["Access-Control-Allow-Headers"] = "Content-Type"
        return resp

    # ---------------- Frontend ----------------
    @app.route("/")
    def index() -> str:
        return render_template("index.html", default_steps=cfg.default_steps)

    # ---------------- Status & Config ----------------
    @app.route("/api/status", methods=["GET"])
    def api_status() -> Any:
        mem = _system_memory_info()
        llm_st = llm.status_dict()
        comfy_ok = comfy.is_available(timeout=0.8)
        default_lora_ok = bool(cfg.default_lora_path and cfg.default_lora_path.is_file())
        return jsonify(
            {
                "comfy": comfy_ok,
                "comfy_state": "running" if comfy_ok else comfy_proc.state,
                "llm": llm_st["available"],
                "llm_loading": llm_st["loading"],
                "llm_info": llm_st,
                "lowmem": cfg.low_mem,
                "default_steps": cfg.default_steps,
                "lora_available": default_lora_ok,
                "config": cfg.to_public_dict(),
                **mem,
            }
        )

    @app.route("/api/set_lowmem", methods=["POST"])
    def api_set_lowmem() -> Any:
        data = request.get_json(silent=True) or {}
        cfg.low_mem = bool(data.get("on"))
        if cfg.low_mem:
            llm.unload()
        logs.write(f"Low-memory mode set to {cfg.low_mem}")
        return jsonify({"ok": True, "lowmem": cfg.low_mem})

    @app.route("/api/poems", methods=["GET"])
    def api_poems() -> Any:
        return jsonify(
            {
                "poems": SAMPLE_POEMS,
                "substyles": list(GUOFENG_SUBSTYLES.keys()),
                "imagery_count": len(IMAGERY_DICT),
            }
        )

    @app.route("/api/imagery", methods=["POST"])
    def api_imagery() -> Any:
        data = request.get_json(silent=True) or {}
        poem = (data.get("poem") or "").strip()
        items = detect_imagery_cn(poem)
        return jsonify(
            {
                "imagery": [{"cn": k, "en": IMAGERY_DICT.get(k, "")} for k in items],
                "mood": pick_mood(poem),
            }
        )

    # ---------------- Models / LoRAs / Resolutions ----------------
    @app.route("/api/models", methods=["GET"])
    def api_models() -> Any:
        return jsonify({"models": comfy.get_models()})

    @app.route("/api/loras/list", methods=["GET"])
    def api_loras_list() -> Any:
        items = comfy.list_loras()
        return jsonify({"items": items, "count": len(items)})

    @app.route("/api/loras/presets", methods=["GET"])
    def api_loras_presets() -> Any:
        view = (request.args.get("view") or "poem").strip().lower()
        if view not in ("poem", "pure", "inpaint"):
            view = "poem"
        presets: List[Dict[str, Any]] = []
        if cfg.lora_presets_file and os.path.isfile(cfg.lora_presets_file):
            try:
                loaded = json.loads(Path(cfg.lora_presets_file).read_text(encoding="utf-8"))
                presets = list(loaded.get(view) or [])
            except Exception as exc:
                logs.write(f"Failed to read lora_presets_file: {exc}")
        if not presets:
            presets = [
                {
                    "key": "default",
                    "label": "默认（无 LoRA）",
                    "lora": "",
                    "strength_model": cfg.lora_strength,
                    "strength_clip": 0.0,
                }
            ]
        return jsonify({"view": view, "presets": presets, "count": len(presets)})

    @app.route("/api/resolutions", methods=["GET"])
    def api_resolutions() -> Any:
        return jsonify(
            {"presets": [{"key": k, "label": label} for k, label, *_ in RES_PRESETS]}
        )

    # ---------------- Prompt Intelligence ----------------
    @app.route("/api/plan_prompts", methods=["POST"])
    def api_plan_prompts() -> Any:
        data = request.get_json(silent=True) or {}
        poem = (data.get("poem") or "").strip()
        if not poem:
            return jsonify({"error": "请输入诗歌内容"}), 400
        plans = plan_prompts(poem, llm=llm)
        return jsonify({"plans": plans})

    @app.route("/api/storyboard", methods=["POST"])
    def api_storyboard() -> Any:
        data = request.get_json(silent=True) or {}
        poem = (data.get("poem") or "").strip()
        if not poem:
            return jsonify({"error": "请输入诗歌内容"}), 400
        use_llm = bool(data.get("use_llm", cfg.storyboard_use_llm))
        frames = storyboard(poem, llm=llm, use_llm=use_llm, log_fn=logs.write)
        return jsonify({"frames": frames, "n": len(frames)})

    @app.route("/api/expand_prompt", methods=["POST"])
    def api_expand_prompt() -> Any:
        data = request.get_json(silent=True) or {}
        poem = (data.get("poem") or "").strip()
        if not poem:
            return jsonify({"error": "请输入诗歌内容"}), 400
        cn, en = expand_prompt(poem, llm=llm, log_fn=logs.write)
        return jsonify({"cn": cn, "en": en})

    @app.route("/api/auto_negative", methods=["POST"])
    def api_auto_negative() -> Any:
        data = request.get_json(silent=True) or {}
        poem = (data.get("poem") or "").strip()
        scene = (data.get("scene") or "").strip()
        mood = (data.get("mood") or "neutral").strip()
        if not poem:
            return jsonify({"error": "请输入诗歌内容"}), 400
        neg, used_llm = auto_negative_prompt(poem, mood=mood, scene_cn=scene, llm=llm)
        return jsonify(
            {
                "negative": neg,
                "used_llm": used_llm,
                "mood": pick_mood(poem) if mood == "neutral" else mood,
                "fallback": not used_llm,
            }
        )

    @app.route("/api/optimize", methods=["POST"])
    def api_optimize() -> Any:
        data = request.get_json(silent=True) or {}
        poem = (data.get("poem") or "").strip()
        prompt_cn = (data.get("prompt_cn") or "").strip()
        prompt_en = (data.get("prompt_en") or "").strip()
        mood = (data.get("mood") or "neutral").strip()
        if not poem:
            return jsonify({"error": "请输入诗歌内容"}), 400
        if not prompt_cn and not prompt_en:
            return jsonify({"error": "缺少当前 prompt（cn/en）"}), 400
        res = optimize_prompt(poem, prompt_cn=prompt_cn, prompt_en=prompt_en, mood=mood, llm=llm)
        return jsonify(res)

    # ---------------- Image Generation ----------------
    @app.route("/api/generate", methods=["POST"])
    def api_generate() -> Any:
        """Synchronous poem-to-image endpoint."""
        data = request.get_json(silent=True) or {}
        poem = (data.get("poem") or "").strip()
        ckpt = (data.get("model") or "").strip()
        resolution = str(data.get("resolution") or "auto").strip()
        steps = data.get("steps")
        if not poem:
            return jsonify({"error": "请输入诗歌内容"}), 400
        if not ckpt:
            return jsonify({"error": "请选择图像模型"}), 400
        if not comfy.is_available():
            return jsonify({"error": "绘画引擎未运行，请先启动 ComfyUI"}), 503

        prompt_en, note, _raw, trace = refine_prompt(poem, llm=llm, log_fn=logs.write)
        sfx = style_suffix(ckpt)
        if sfx:
            prompt_en = f"{prompt_en}, {sfx}"
        prompt_en = ensure_imagery(prompt_en, poem)

        w, h, res_label = parse_resolution(resolution, ckpt)
        negative = (data.get("negative") or "").strip() or DEFAULT_NEGATIVE
        try:
            eff_steps = int(steps) if steps else cfg.default_steps
        except Exception:
            eff_steps = cfg.default_steps
        try:
            seed = int(data["seed"]) if data.get("seed") not in (None, "") else random.randint(0, 2**32 - 1)
        except Exception:
            seed = random.randint(0, 2**32 - 1)
        seed = max(0, min(2**32 - 1, seed))

        wf = build_txt2img_workflow(
            prompt=prompt_en,
            negative=negative,
            ckpt=ckpt,
            seed=seed,
            width=w,
            height=h,
            steps=eff_steps,
            use_lora=is_sdxl_model(ckpt),
            lora_path=cfg.default_lora_path,
            lora_strength=cfg.lora_strength,
            lora_dir=cfg.resolved_lora_dir,
            validate_lora_files=cfg.resolved_lora_dir is not None,
        )
        imgs, fns, err = comfy.generate(wf, stop_event=tasks.stop_event)
        if err:
            return jsonify({"error": err}), 500
        tasks._save_output_copy(fns, imgs)
        return jsonify(
            {
                "prompt": prompt_en,
                "note": note,
                "image": "data:image/png;base64," + (imgs[0] if imgs else ""),
                "image_path": fns[0] if fns else "",
                "resolution": res_label,
                "steps": eff_steps,
                "seed": seed,
                "trace": trace,
            }
        )

    @app.route("/api/generate_async", methods=["POST"])
    def api_generate_async() -> Any:
        data = request.get_json(silent=True) or {}
        poem = (data.get("poem") or "").strip()
        ckpt = (data.get("model") or "").strip()
        resolution = str(data.get("resolution") or "auto").strip()
        prompt_override = (data.get("prompt_override") or "").strip() or None
        prompt_cn = (data.get("prompt_cn") or "").strip() or None
        negative = (data.get("negative") or "").strip() or None
        style_sub = data.get("style_sub") or None
        draft = bool(data.get("draft"))
        weights = data.get("weights") or None

        try:
            steps = int(data["steps"]) if data.get("steps") else cfg.default_steps
        except Exception:
            steps = cfg.default_steps

        use_lora_raw = data.get("use_lora")
        use_lora = True if use_lora_raw is None else bool(use_lora_raw)
        lora_list = _parse_lora_list(data, cfg.lora_strength)
        lora_name_req = (data.get("lora_name") or "").strip()
        lora_path_req = (
            str(cfg.resolved_lora_dir / lora_name_req)
            if (lora_name_req and cfg.resolved_lora_dir)
            else None
        )
        try:
            lora_strength_req = (
                float(data["lora_strength"])
                if data.get("lora_strength") not in (None, "")
                else None
            )
        except Exception:
            lora_strength_req = None

        if not poem and not prompt_override and not prompt_cn:
            return jsonify({"error": "请输入诗歌内容或提示词"}), 400
        if not ckpt:
            return jsonify({"error": "请选择图像模型"}), 400

        fp = comfy.find_checkpoint_path(ckpt)
        if fp and fp.is_file() and fp.stat().st_size < cfg.ckpt_min_mb * 1024 * 1024:
            mb = round(fp.stat().st_size / (1024 * 1024), 1)
            return jsonify({"error": f"所选模型「{ckpt}」文件不完整（仅 {mb}MB），请改用其他模型"}), 400

        tasks.stop_event.clear()
        tid = tasks.new_task(source="image")
        tasks.submit_generation(
            tid,
            poem,
            ckpt,
            resolution=resolution,
            steps=steps,
            weights=weights,
            prompt_override=prompt_override,
            prompt_cn=prompt_cn,
            negative=negative,
            style_sub=style_sub,
            draft=draft,
            use_lora=use_lora,
            lora_path=lora_path_req,
            lora_strength=lora_strength_req,
            lora_list=lora_list if lora_list else None,
            seed=data.get("seed"),
        )
        return jsonify({"task_id": tid})

    @app.route("/api/pure_generate", methods=["POST"])
    def api_pure_generate() -> Any:
        data = request.get_json(silent=True) or {}
        prompt = (data.get("prompt") or "").strip()
        ckpt = (data.get("model") or "").strip()
        resolution = str(data.get("resolution") or "1024x1024").strip()
        negative = (data.get("negative") or "").strip() or None
        try:
            steps = int(data["steps"]) if data.get("steps") else cfg.default_steps
        except Exception:
            steps = cfg.default_steps
        use_lora_raw = data.get("use_lora")
        use_lora = True if use_lora_raw is None else bool(use_lora_raw)
        lora_list = _parse_lora_list(data, cfg.lora_strength)

        if not prompt:
            return jsonify({"error": "请输入提示词"}), 400
        if not ckpt:
            return jsonify({"error": "请选择图像模型"}), 400

        tasks.stop_event.clear()
        tid = tasks.new_task(source="pure")
        tasks.submit_generation(
            tid,
            "",
            ckpt,
            resolution=resolution,
            steps=steps,
            prompt_override=prompt,
            negative=negative,
            use_lora=use_lora,
            lora_list=lora_list if use_lora else [],
            seed=data.get("seed"),
        )
        return jsonify({"task_id": tid})

    @app.route("/api/pure_stop", methods=["POST"])
    def api_pure_stop() -> Any:
        interrupted = tasks.stop_all()
        return jsonify({"ok": True, "stopped": True, "comfy_interrupt": interrupted})

    @app.route("/api/img2img", methods=["POST"])
    def api_img2img() -> Any:
        data = request.get_json(silent=True) or {}
        prompt = (data.get("prompt") or "").strip()
        ckpt = (data.get("model") or "").strip()
        resolution = str(data.get("resolution") or "auto").strip()
        negative = (data.get("negative") or "").strip() or None
        try:
            steps = int(data["steps"]) if data.get("steps") else cfg.default_steps
        except Exception:
            steps = cfg.default_steps
        try:
            denoise = float(data["denoise"]) if data.get("denoise") is not None else 0.7
        except Exception:
            denoise = 0.7
        denoise = max(0.0, min(1.0, denoise))

        img_b64 = (data.get("image") or "").strip()
        if img_b64.startswith("data:"):
            img_b64 = img_b64.split(",", 1)[1]

        if not prompt:
            return jsonify({"error": "请输入提示词"}), 400
        if not ckpt:
            return jsonify({"error": "请选择图像模型"}), 400
        if not img_b64:
            return jsonify({"error": "请上传底图"}), 400

        try:
            img_bytes = base64.b64decode(img_b64)
            with Image.open(io.BytesIO(img_bytes)) as im:
                ow, oh = im.size
        except Exception:
            return jsonify({"error": "底图解码失败"}), 400

        try:
            fname = comfy.upload_image(img_bytes, f"img2img_{uuid.uuid4().hex[:8]}.png")
        except Exception as exc:
            return jsonify({"error": f"底图上传失败：{str(exc)[:120]}"}), 500

        if resolution in ("auto", ""):
            scale = min(1.0, 1280.0 / max(ow, oh))
            w = max(64, round(ow * scale / 8) * 8)
            h = max(64, round(oh * scale / 8) * 8)
            resolution = f"{w}x{h}"

        use_lora_raw = data.get("use_lora")
        use_lora = False if use_lora_raw is None else bool(use_lora_raw)
        lora_list = _parse_lora_list(data, cfg.lora_strength)

        tasks.stop_event.clear()
        tid = tasks.new_task(source="img2img")
        tasks.submit_generation(
            tid,
            "",
            ckpt,
            resolution=resolution,
            steps=steps,
            prompt_override=prompt,
            negative=negative,
            use_lora=use_lora,
            lora_list=lora_list if use_lora else [],
            init_image=fname,
            denoise=denoise,
            seed=data.get("seed"),
        )
        return jsonify({"task_id": tid})

    @app.route("/api/inpaint", methods=["POST"])
    def api_inpaint() -> Any:
        data = request.get_json(silent=True) or {}
        img_b64 = (data.get("image") or "").strip()
        mask_b64 = (data.get("mask") or "").strip()
        poem = (data.get("poem") or "").strip()
        prompt_override = (data.get("prompt_override") or "").strip()
        weights = data.get("weights") or None
        model = (data.get("model") or "").strip()
        use_lora = bool(data.get("use_lora", False))
        lora_list = _parse_lora_list(data, cfg.lora_strength)

        try:
            steps = int(data["steps"]) if data.get("steps") else cfg.default_steps
        except Exception:
            steps = cfg.default_steps

        if not img_b64 or not mask_b64:
            return jsonify({"error": "请提供底图与遮罩"}), 400
        if not comfy.is_available():
            return jsonify({"error": "绘画引擎未运行，请先启动"}), 503

        if prompt_override:
            prompt_en = prompt_override
            note = "（使用自定义提示词）"
        elif poem:
            prompt_en, note, _raw, _tr = refine_prompt(poem, llm=llm, log_fn=logs.write)
            prompt_en = apply_weights(prompt_en, weights)
        else:
            return jsonify({"error": "请提供诗歌或提示词"}), 400

        prompt_en = ensure_imagery(prompt_en, poem)
        user_neg = (data.get("negative_prompt") or data.get("negative") or "").strip()
        negative = f"{user_neg}, {DEFAULT_NEGATIVE}" if user_neg else DEFAULT_NEGATIVE

        enable_lora = bool(use_lora and lora_list)
        if enable_lora:
            ckpt = model if (model and is_sdxl_model(model)) else "moxin_ink_wash_xl.safetensors"
        else:
            ckpt = model or "sd-v1-5-inpainting.ckpt"

        try:
            img_bytes = base64.b64decode(re.sub(r"^data:.*?;base64,", "", img_b64))
            mask_bytes = base64.b64decode(re.sub(r"^data:.*?;base64,", "", mask_b64))
            base_name = comfy.upload_image(img_bytes, f"inpaint_base_{uuid.uuid4().hex[:8]}.png")
            mask_name = comfy.upload_image(mask_bytes, f"inpaint_mask_{uuid.uuid4().hex[:8]}.png")
        except Exception as exc:
            return jsonify({"error": f"图片解码/上传失败：{exc}"}), 500

        seed = random.randint(0, 2**32 - 1)
        wf = build_inpaint_workflow(
            base_name=base_name,
            mask_name=mask_name,
            prompt=prompt_en,
            negative=negative,
            seed=seed,
            steps=steps,
            ckpt=ckpt,
            use_lora=enable_lora,
            lora_list=lora_list if enable_lora else None,
            lora_dir=cfg.resolved_lora_dir,
            validate_lora_files=cfg.resolved_lora_dir is not None,
        )
        imgs, fns, err = comfy.generate(wf, stop_event=tasks.stop_event)
        if err:
            return jsonify({"error": "重绘失败：" + err}), 500
        tasks._save_output_copy(fns, imgs)
        return jsonify(
            {
                "image": "data:image/png;base64," + (imgs[0] if imgs else ""),
                "image_path": fns[0] if fns else "",
                "prompt": prompt_en,
                "note": note,
                "ckpt": ckpt,
                "steps": steps,
            }
        )

    # ---------------- Upscale & Enhance ----------------
    @app.route("/api/upscale", methods=["POST"])
    def api_upscale() -> Any:
        d = request.get_json(silent=True) or {}
        name = _safe_filename(d.get("image_path"))
        if not name:
            return jsonify({"error": "image_path 必填且须为合法文件名"}), 400
        src = cfg.resolved_output_dir / name
        if not src.is_file():
            return jsonify({"error": "源图不存在"}), 404

        method = (d.get("method") or "hires").strip().lower()
        try:
            scale = float(d.get("scale") or 2.0)
        except Exception:
            scale = 2.0
        ckpt = (d.get("ckpt") or d.get("model") or "").strip()
        prompt = (d.get("prompt") or "").strip()
        negative = (d.get("negative") or "").strip() or DEFAULT_NEGATIVE
        try:
            steps = int(d.get("steps") or cfg.default_steps)
        except Exception:
            steps = cfg.default_steps
        seed = int(d.get("seed") or random.randint(0, 2**32 - 1))
        if method != "esrgan" and not ckpt:
            return jsonify({"error": "hires 模式需要 ckpt（底模名）"}), 400

        try:
            raw_bytes = src.read_bytes()
            with Image.open(io.BytesIO(raw_bytes)) as im:
                ow, oh = im.size
        except Exception:
            return jsonify({"error": "源图读取失败"}), 400

        try:
            uploaded = comfy.upload_image(raw_bytes, name)
        except Exception as exc:
            return jsonify({"error": f"源图上传失败：{str(exc)[:120]}"}), 500

        wf, note = build_upscale_workflow(
            uploaded,
            ckpt,
            prompt,
            negative,
            steps,
            seed,
            scale,
            method,
            ow,
            oh,
            esrgan_model=cfg.enhance_default_model,
        )
        tid = tasks.new_task(source="upscale")

        def _run_upscale() -> None:
            with tasks._tasks_lock:
                task = tasks._tasks[tid]
                task.update({"queued": False, "stage_index": 2, "stage": "高清修复中…", "pct": 20})
            imgs, fns, err = comfy.generate(wf, stop_event=tasks.stop_event)
            if err or not imgs:
                with tasks._tasks_lock:
                    tasks._tasks[tid].update(
                        {"error": "高清修复失败：" + (err or "未返回图像"), "done": True, "finished": time.time()}
                    )
                return
            tasks._save_output_copy(fns, imgs)
            tw = max(8, round(ow * scale / 8) * 8)
            th = max(8, round(oh * scale / 8) * 8)
            result = {
                "image": "data:image/png;base64," + imgs[0],
                "image_path": fns[0],
                "prompt": prompt,
                "note": note,
                "resolution": f"{tw}×{th}（{method} ×{scale:g}）",
                "steps": steps,
            }
            gallery.append(
                {
                    "ts": time.strftime("%Y-%m-%d %H:%M:%S"),
                    "poem": "（高清修复）" + prompt[:40],
                    "model": ckpt,
                    "resolution": result["resolution"],
                    "steps": steps,
                    "prompt_en": prompt,
                    "negative": negative,
                    "image": fns[0],
                    "images": fns,
                    "mode": "upscale",
                    "note": note,
                }
            )
            with tasks._tasks_lock:
                tasks._tasks[tid].update(
                    {"result": result, "pct": 100, "remaining": 0, "done": True, "finished": time.time()}
                )

        tasks.submit_custom(tid, _run_upscale)
        return jsonify({"task_id": tid})

    @app.route("/api/enhance/models", methods=["GET"])
    def api_enhance_models() -> Any:
        models = comfy.get_upscale_models()
        return jsonify({"models": models, "default": cfg.enhance_default_model})

    @app.route("/api/enhance", methods=["POST"])
    def api_enhance() -> Any:
        d = request.get_json(silent=True) or {}
        img_b64 = (d.get("image") or "").strip()
        if not img_b64:
            return jsonify({"error": "请先上传图片"}), 400
        try:
            scale = float(d.get("scale") or 2.0)
        except Exception:
            scale = 2.0
        scale = max(1.0, min(4.0, scale))
        model_name = (d.get("model") or "").strip() or cfg.enhance_default_model or DEFAULT_ENHANCE_MODEL

        try:
            blob = base64.b64decode(img_b64.split(",", 1)[-1])
        except Exception as exc:
            return jsonify({"error": f"图片解码失败：{str(exc)[:80]}"}), 400
        if len(blob) > 40 * 1024 * 1024:
            return jsonify({"error": "图片过大（>40MB），请先压缩"}), 400

        pre_shrunk = False
        try:
            im = Image.open(io.BytesIO(blob)).convert("RGB")
            ow, oh = im.size
            if max(ow, oh) > cfg.enhance_max_side:
                ratio = cfg.enhance_max_side / float(max(ow, oh))
                ow, oh = int(ow * ratio), int(oh * ratio)
                im = im.resize((ow, oh), Image.LANCZOS)
                pre_shrunk = True
            buf = io.BytesIO()
            im.save(buf, "PNG")
            png_bytes = buf.getvalue()
        except Exception as exc:
            return jsonify({"error": f"图片读取失败：{str(exc)[:100]}"}), 400

        try:
            fname = comfy.upload_image(png_bytes, f"enhance_src_{uuid.uuid4().hex[:8]}.png")
        except Exception as exc:
            return jsonify({"error": f"图片上传失败：{str(exc)[:100]}"}), 500

        wf = build_enhance_workflow(fname, model_name=model_name, scale=scale)
        tid = tasks.new_task(source="enhance")

        def _run_enhance() -> None:
            with tasks._tasks_lock:
                tasks._tasks[tid].update({"queued": False, "stage_index": 2, "stage": "AI 高清化中…", "pct": 15})
            imgs, fns, err = comfy.generate(wf, stop_event=tasks.stop_event)
            if err or not imgs:
                with tasks._tasks_lock:
                    tasks._tasks[tid].update(
                        {"error": "高清化失败：" + (err or "引擎未返回图像"), "done": True, "finished": time.time()}
                    )
                return
            tasks._save_output_copy(fns, imgs)
            tw, th = int(round(ow * scale)), int(round(oh * scale))
            note = f"{model_name.replace('.pth', '')} ×{scale:g}"
            if pre_shrunk:
                note += f"（原图过大，已预缩至 {ow}×{oh}）"
            with tasks._tasks_lock:
                tasks._tasks[tid].update(
                    {
                        "result": {
                            "image": "data:image/png;base64," + imgs[0],
                            "image_path": fns[0],
                            "note": note,
                            "resolution": f"{ow}×{oh} → {tw}×{th}",
                            "src_w": ow,
                            "src_h": oh,
                            "out_w": tw,
                            "out_h": th,
                            "scale": scale,
                            "model": model_name,
                        },
                        "pct": 100,
                        "stage_index": 3,
                        "stage": "完成",
                        "done": True,
                        "finished": time.time(),
                    }
                )

        tasks.submit_custom(tid, _run_enhance)
        return jsonify({"task_id": tid})

    # ---------------- Batch Generation ----------------
    @app.route("/api/batch_generate", methods=["POST"])
    def api_batch_generate() -> Any:
        data = request.get_json(silent=True) or {}
        raw = data.get("prompts")
        if isinstance(raw, str):
            prompts = [x.strip() for x in raw.splitlines() if x.strip()]
        elif isinstance(raw, list):
            prompts = [str(x).strip() for x in raw if str(x).strip()]
        else:
            prompts = []
        if not prompts and (data.get("prompt") or "").strip():
            prompts = [data["prompt"].strip()]
        prompts = prompts[: cfg.batch_max]
        if not prompts:
            return jsonify({"error": "请输入至少一个提示词"}), 400

        ckpt = (data.get("model") or "").strip()
        if not ckpt:
            return jsonify({"error": "请选择图像模型"}), 400

        resolution = str(data.get("resolution") or "1024x1024").strip()
        negative = (data.get("negative") or "").strip() or None
        try:
            steps = int(data["steps"]) if data.get("steps") else cfg.default_steps
        except Exception:
            steps = cfg.default_steps

        use_lora_raw = data.get("use_lora")
        use_lora = False if use_lora_raw is None else bool(use_lora_raw)
        lora_list = _parse_lora_list(data, cfg.lora_strength)

        info = tasks.submit_batch(
            prompts=prompts,
            ckpt=ckpt,
            resolution=resolution,
            negative=negative,
            steps=steps,
            use_lora=use_lora,
            lora_list=lora_list,
            seed=data.get("seed"),
            title=str(data.get("title") or ""),
            source_name=str(data.get("source_name") or ""),
        )
        return jsonify(info)

    @app.route("/api/batch/<bid>", methods=["GET"])
    def api_batch_status(bid: str) -> Any:
        bg = batches.get(bid)
        if not bg:
            return jsonify({"error": "批量任务不存在"}), 404
        return jsonify(bg)

    @app.route("/api/batches", methods=["GET"])
    def api_batches() -> Any:
        groups: Dict[str, Dict[str, Any]] = {}
        for bid, bg in batches.all_items():
            key = bg.get("source_name") or bg.get("title") or "未命名批次"
            g = groups.setdefault(
                key,
                {
                    "group": key,
                    "batches": [],
                    "total": 0,
                    "done": 0,
                    "failed": 0,
                    "stopped": 0,
                    "pending": 0,
                    "finished_batches": 0,
                },
            )
            c = tasks.batch_counts(bg)
            total = int(bg.get("total") or 0)
            rec = {
                "bid": bid,
                "title": bg.get("title") or "",
                "source_name": bg.get("source_name") or "",
                "total": total,
                "done": c["done"],
                "failed": c["failed"],
                "stopped": c["stopped"],
                "running": c["running"],
                "pending": c["pending"],
                "remaining": max(0, total - c["done"] - c["failed"] - c["stopped"]),
                "finished": bool(bg.get("finished")),
                "started": bg.get("started"),
                "finished_at": bg.get("finished_at"),
                "live": c["live"],
                "resolution": bg.get("resolution"),
                "steps": bg.get("steps"),
                "lora_count": bg.get("lora_count"),
            }
            g["batches"].append(rec)
            g["total"] += rec["total"]
            g["done"] += rec["done"]
            g["failed"] += rec["failed"]
            g["stopped"] += rec["stopped"]
            g["pending"] += rec["remaining"]
            if rec["finished"]:
                g["finished_batches"] += 1

        out = list(groups.values())
        for g in out:
            g["batches"].sort(key=lambda r: r.get("started") or 0, reverse=True)
            g["running"] = sum(b["running"] for b in g["batches"])
            g["pct"] = round(100.0 * g["done"] / g["total"], 1) if g["total"] else 0.0
        out.sort(
            key=lambda g: max([b.get("started") or 0 for b in g["batches"]] or [0]),
            reverse=True,
        )
        summary = {
            "groups": len(out),
            "batches": sum(len(g["batches"]) for g in out),
            "total": sum(g["total"] for g in out),
            "done": sum(g["done"] for g in out),
            "failed": sum(g["failed"] for g in out),
            "stopped": sum(g["stopped"] for g in out),
            "pending": sum(g["pending"] for g in out),
        }
        return jsonify({"groups": out, "summary": summary})

    @app.route("/api/batches/clear", methods=["POST"])
    def api_batches_clear() -> Any:
        data = request.get_json(silent=True) or {}
        bid = (data.get("bid") or "").strip() or None
        batches.clear(bid=bid)
        return jsonify({"ok": True})

    @app.route("/api/batch/<bid>/prompts", methods=["GET"])
    def api_batch_prompts(bid: str) -> Any:
        bg = batches.get(bid)
        if not bg:
            return jsonify({"error": "批次不存在"}), 404
        rows = tasks.batch_prompt_rows(bid)
        done = sum(1 for r in rows if r["status"] == "已生成")
        failed = sum(1 for r in rows if r["status"] == "失败")
        stopped = sum(1 for r in rows if r["status"] == "已停止")
        total = int(bg.get("total") or len(rows))
        return jsonify(
            {
                "bid": bid,
                "title": bg.get("title") or "",
                "source_name": bg.get("source_name") or "",
                "total": total,
                "done": done,
                "failed": failed,
                "stopped": stopped,
                "remaining": max(0, total - done - failed - stopped),
                "finished": bool(bg.get("finished")),
                "items": rows,
            }
        )

    @app.route("/api/batch/<bid>/resume_params", methods=["GET"])
    def api_batch_resume_params(bid: str) -> Any:
        bg = batches.get(bid)
        if not bg:
            return jsonify({"error": "批次不存在"}), 404
        p = dict(bg.get("params") or {})
        loras = list(p.get("lora_list") or [])
        return jsonify(
            {
                "bid": bid,
                "model": p.get("ckpt") or bg.get("ckpt") or "",
                "resolution": p.get("resolution") or bg.get("resolution") or "1024x1024",
                "steps": p.get("steps") or bg.get("steps") or cfg.default_steps,
                "negative": p.get("negative") or "",
                "lora_count": int(bg.get("lora_count") or len(loras)),
                "lora_list": loras,
                "seed": p.get("seed"),
                "use_lora": bool(loras),
            }
        )

    # ---------------- Tasks & Progress ----------------
    @app.route("/api/progress/<tid>", methods=["GET"])
    def api_progress(tid: str) -> Any:
        t = tasks.get_task(tid)
        if not t:
            return jsonify({"error": "任务不存在"}), 404
        return jsonify(t)

    @app.route("/api/tasks/status", methods=["GET"])
    def api_tasks_status() -> Any:
        return jsonify(tasks.list_tasks_status())

    @app.route("/api/tasks/recent/clear", methods=["POST"])
    def api_tasks_clear_recent() -> Any:
        return jsonify({"ok": True, "removed": tasks.clear_recent()})

    @app.route("/api/tasks/clear_all", methods=["POST"])
    def api_tasks_clear_all() -> Any:
        return jsonify({"ok": True, "removed": tasks.clear_all()})

    @app.route("/api/tasks/<tid>", methods=["DELETE"])
    def api_tasks_delete(tid: str) -> Any:
        ok, code, msg = tasks.delete_task(tid)
        return jsonify({"ok": ok, "error": None if ok else msg}), code

    # ---------------- Gallery & Outputs ----------------
    @app.route("/api/gallery", methods=["GET"])
    def api_gallery() -> Any:
        return jsonify({"items": gallery.list_items()})

    @app.route("/api/gallery/delete", methods=["POST"])
    def api_gallery_delete() -> Any:
        d = request.get_json(silent=True) or {}
        if d.get("all"):
            gallery.delete(delete_all=True)
            return jsonify({"ok": True})
        ts = d.get("ts")
        image = d.get("image")
        if not ts and not image:
            return jsonify({"error": "ts 或 image 必填"}), 400
        gallery.delete(ts=ts, image=image)
        return jsonify({"ok": True})

    @app.route("/api/outputs/list", methods=["GET"])
    def api_outputs_list() -> Any:
        out_dir = cfg.resolved_output_dir
        items: List[Dict[str, Any]] = []
        img_ext = (".png", ".jpg", ".jpeg", ".webp")
        if out_dir.is_dir():
            for fn in os.listdir(out_dir):
                fp = out_dir / fn
                if not fp.is_file() or not fn.lower().endswith(img_ext):
                    continue
                st = fp.stat()
                items.append(
                    {
                        "name": fn,
                        "mtime": int(st.st_mtime),
                        "size_kb": round(st.st_size / 1024.0, 1),
                        "url": "/api/outputs/file/" + fn,
                        "kind": "image",
                    }
                )
        items.sort(key=lambda x: x["mtime"], reverse=True)
        return jsonify(
            {
                "items": items[:500],
                "count": len(items),
                "truncated": len(items) > 500,
                "limit": 500,
            }
        )

    @app.route("/api/outputs/delete", methods=["POST"])
    def api_outputs_delete() -> Any:
        data = request.get_json(silent=True) or {}
        out_dir = cfg.resolved_output_dir
        if not out_dir.is_dir():
            return jsonify({"error": "output 目录不存在"}), 404
        removed: List[str] = []
        if data.get("all"):
            for fn in os.listdir(out_dir):
                if fn.lower().endswith((".png", ".jpg", ".jpeg", ".webp")):
                    try:
                        (out_dir / fn).unlink()
                        removed.append(fn)
                    except Exception:
                        pass
            return jsonify({"removed": removed, "count": len(removed)})

        names = data.get("names")
        if isinstance(names, list) and names:
            for raw_n in names:
                nm = _safe_filename(raw_n)
                if nm and (out_dir / nm).is_file():
                    try:
                        (out_dir / nm).unlink()
                        removed.append(nm)
                    except Exception:
                        pass
            return jsonify({"removed": removed, "count": len(removed)})

        name = _safe_filename(data.get("name"))
        if not name:
            return jsonify({"error": "非法文件名"}), 400
        fp = out_dir / name
        if not fp.is_file():
            return jsonify({"error": f"文件不存在: {name}"}), 404
        fp.unlink()
        return jsonify({"removed": [name], "count": 1})

    @app.route("/api/outputs/file/<path:fn>", methods=["GET"])
    def api_outputs_file(fn: str) -> Any:
        safe = _safe_filename(fn)
        if not safe:
            return jsonify({"error": "非法文件名"}), 400
        out_dir = cfg.resolved_output_dir
        if not (out_dir / safe).is_file():
            return jsonify({"error": "文件不存在"}), 404
        return send_from_directory(str(out_dir), safe)

    # ---------------- Feedback ----------------
    @app.route("/api/feedback", methods=["POST"])
    def api_feedback() -> Any:
        data = request.get_json(silent=True) or {}
        rating = data.get("rating")
        if rating not in ("good", "bad", "up", "down", 1, -1, True, False):
            return jsonify({"error": "rating 必须为 good/bad"}), 400
        entry = {
            "ts": time.strftime("%Y-%m-%d %H:%M:%S"),
            "rating": rating,
            "poem": (data.get("poem") or "").strip(),
            "prompt": (data.get("prompt") or "").strip(),
            "image_path": (data.get("image_path") or "").strip(),
            "note": (data.get("note") or "").strip(),
        }
        feedback.record(entry)
        return jsonify({"ok": True, "stats": feedback.stats()})

    @app.route("/api/feedback/stats", methods=["GET"])
    def api_feedback_stats() -> Any:
        return jsonify(feedback.stats())

    # ---------------- Logs & Engine Control ----------------
    @app.route("/api/logs", methods=["GET"])
    def api_logs() -> Any:
        try:
            lines = int(request.args.get("lines", 200))
        except Exception:
            lines = 200
        dedup = request.args.get("dedup", "0").lower() in ("1", "true", "yes")
        out = logs.tail(lines=lines, dedup=dedup)
        return jsonify(
            {
                "lines": out,
                "source": "poem2image",
                "buffer_size": logs.size,
                "deduped": dedup,
                "timeout_sec": cfg.gen_timeout_sec,
            }
        )

    @app.route("/api/logs/clear", methods=["POST"])
    def api_logs_clear() -> Any:
        logs.clear()
        return jsonify({"cleared": True})

    @app.route("/api/comfy/start", methods=["POST"])
    def api_comfy_start() -> Any:
        return jsonify({"state": comfy_proc.start()})

    @app.route("/api/comfy/stop", methods=["POST"])
    def api_comfy_stop() -> Any:
        return jsonify({"state": comfy_proc.stop()})

    @app.route("/api/llm/load", methods=["POST"])
    def api_llm_load() -> Any:
        return jsonify({"llm": llm.load_local(), "info": llm.status_dict()})

    @app.route("/api/llm/unload", methods=["POST"])
    def api_llm_unload() -> Any:
        llm.unload()
        return jsonify({"llm": False, "info": llm.status_dict()})

    return app
