"""Command-line interface for Poem2Image."""

from __future__ import annotations

import argparse
import json
import sys
import threading
import webbrowser
from typing import List, Optional

from . import __version__
from .app import create_app
from .config import AppConfig, DEFAULT_STEPS
from .llm import LLMClient
from .prompts import (
    DEFAULT_NEGATIVE,
    auto_negative_prompt,
    detect_imagery_cn,
    ensure_imagery,
    pick_mood,
    refine_prompt,
    storyboard,
    style_sub_words,
    style_suffix,
)
from .workflows import build_txt2img_workflow, parse_resolution


def _cmd_serve(args: argparse.Namespace) -> int:
    overrides = {
        "host": args.host,
        "port": args.port,
        "comfy_url": args.comfy_url,
        "comfy_dir": args.comfy_dir,
        "comfy_output_dir": args.output_dir,
        "checkpoints_dir": args.checkpoints_dir,
        "lora_dir": args.lora_dir,
        "data_dir": args.data_dir,
        "default_steps": args.steps,
        "llm_mode": args.llm_mode,
        "llm_api_base": args.llm_api_base,
        "llm_model": args.llm_model,
        "llm_local_path": args.llm_local_path,
        "low_mem": True if args.low_mem else None,
    }
    cfg = AppConfig.from_env(config_file=args.config, overrides=overrides)
    app = create_app(cfg)
    url = f"http://{cfg.host}:{cfg.port}"

    print("=" * 56)
    print(f"  Poem2Image (诗境 · AI 画意) v{__version__}")
    print(f"  Web UI  : {url}")
    print(f"  ComfyUI : {cfg.comfy_url}")
    print(f"  Steps   : {cfg.default_steps} (default)")
    print(f"  Data    : {cfg.data_path}")
    print("=" * 56, flush=True)

    if not args.no_browser:
        threading.Timer(1.5, lambda: webbrowser.open(url)).start()

    try:
        from waitress import serve as waitress_serve  # type: ignore

        waitress_serve(app, host=cfg.host, port=cfg.port, threads=4, channel_timeout=120)
    except ImportError:
        app.run(host=cfg.host, port=cfg.port, threaded=True, use_reloader=False)
    return 0


def _cmd_prompt(args: argparse.Namespace) -> int:
    cfg = AppConfig.from_env(
        config_file=args.config,
        overrides={
            "llm_mode": args.llm_mode,
            "llm_api_base": args.llm_api_base,
            "llm_model": args.llm_model,
        },
    )
    llm = LLMClient(cfg)
    poem = args.poem.strip()
    imagery = detect_imagery_cn(poem)
    mood = pick_mood(poem)
    prompt_en, reason, _raw, _trace = refine_prompt(poem, llm=llm)
    subw = style_sub_words(args.style_sub)
    if subw:
        prompt_en = f"{prompt_en}, {subw}"
    prompt_en = ensure_imagery(prompt_en, poem)
    neg, _used = auto_negative_prompt(poem, mood=mood, llm=None)
    frames = storyboard(poem, llm=llm, use_llm=False)

    result = {
        "poem": poem,
        "mood": mood,
        "imagery": imagery,
        "reason": reason,
        "prompt_en": prompt_en,
        "negative": neg,
        "storyboard": frames,
    }
    if args.json:
        print(json.dumps(result, ensure_ascii=False, indent=2))
    else:
        print(f"Poem     : {poem}")
        print(f"Mood     : {mood}")
        print(f"Imagery  : {', '.join(imagery) if imagery else '(none)'}")
        print(f"Mode     : {reason}")
        print(f"Prompt   : {prompt_en}")
        print(f"Negative : {neg}")
        print(f"Frames   : {len(frames)}")
        for f in frames:
            print(f"  [{f['key']}] ({f.get('role', '')}) {f['title']}: {f['cn']}")
    return 0


def _cmd_workflow(args: argparse.Namespace) -> int:
    poem = args.poem.strip()
    prompt_en, _reason, _raw, _trace = refine_prompt(poem, llm=None)
    sfx = style_suffix(args.model)
    if sfx:
        prompt_en = f"{prompt_en}, {sfx}"
    subw = style_sub_words(args.style_sub)
    if subw:
        prompt_en = f"{prompt_en}, {subw}"
    prompt_en = ensure_imagery(prompt_en, poem)

    w, h, _label = parse_resolution(args.resolution, args.model)
    wf = build_txt2img_workflow(
        prompt=prompt_en,
        negative=DEFAULT_NEGATIVE,
        ckpt=args.model,
        seed=args.seed,
        width=w,
        height=h,
        steps=args.steps,
        use_lora=False,
    )
    print(json.dumps(wf, ensure_ascii=False, indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="poem2image",
        description="Poem2Image (诗境 · AI 画意) -- Chinese classical poetry to ComfyUI paintings.",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = parser.add_subparsers(dest="command")

    # serve
    p_serve = sub.add_parser("serve", help="Start the Flask web application")
    p_serve.add_argument("--config", help="Optional JSON config file path")
    p_serve.add_argument("--host", default=None, help="Bind host (default: 127.0.0.1)")
    p_serve.add_argument("--port", type=int, default=None, help="Bind port (default: 7860)")
    p_serve.add_argument("--comfy-url", default=None, help="ComfyUI API base URL")
    p_serve.add_argument("--comfy-dir", default=None, help="Optional local ComfyUI install directory")
    p_serve.add_argument("--output-dir", default=None, help="Optional output images directory")
    p_serve.add_argument("--checkpoints-dir", default=None, help="Optional checkpoints directory")
    p_serve.add_argument("--lora-dir", default=None, help="Optional LoRA directory")
    p_serve.add_argument("--data-dir", default=None, help="Directory for gallery/batch/log files")
    p_serve.add_argument("--steps", type=int, default=None, help=f"Default KSampler steps (default: {DEFAULT_STEPS})")
    p_serve.add_argument("--llm-mode", choices=["auto", "openai", "local", "none"], default=None)
    p_serve.add_argument("--llm-api-base", default=None, help="OpenAI-compatible API base URL")
    p_serve.add_argument("--llm-model", default=None, help="LLM model name for API mode")
    p_serve.add_argument("--llm-local-path", default=None, help="Local HuggingFace model directory")
    p_serve.add_argument("--low-mem", action="store_true", help="Disable local LLM loading")
    p_serve.add_argument("--no-browser", action="store_true", help="Do not auto-open browser")
    p_serve.set_defaults(func=_cmd_serve)

    # prompt
    p_prompt = sub.add_parser("prompt", help="Analyze a poem and generate English prompt + storyboard")
    p_prompt.add_argument("poem", help="Chinese poem text")
    p_prompt.add_argument("--config", help="Optional JSON config file path")
    p_prompt.add_argument("--style-sub", default="", help="Guofeng substyle (水墨写意 / 宋画工笔 / 敦煌壁画)")
    p_prompt.add_argument("--llm-mode", choices=["auto", "openai", "local", "none"], default="none")
    p_prompt.add_argument("--llm-api-base", default=None)
    p_prompt.add_argument("--llm-model", default=None)
    p_prompt.add_argument("--json", action="store_true", help="Output JSON")
    p_prompt.set_defaults(func=_cmd_prompt)

    # workflow
    p_wf = sub.add_parser("workflow", help="Build and print a ComfyUI API workflow JSON for a poem")
    p_wf.add_argument("poem", help="Chinese poem text")
    p_wf.add_argument("--model", default="moxin_ink_wash_xl.safetensors", help="ComfyUI checkpoint filename")
    p_wf.add_argument("--resolution", default="auto", help="Preset key or WxH (default: auto)")
    p_wf.add_argument("--steps", type=int, default=DEFAULT_STEPS, help=f"KSampler steps (default: {DEFAULT_STEPS})")
    p_wf.add_argument("--seed", type=int, default=42, help="Random seed (default: 42)")
    p_wf.add_argument("--style-sub", default="", help="Guofeng substyle (水墨写意 / 宋画工笔 / 敦煌壁画)")
    p_wf.set_defaults(func=_cmd_workflow)

    return parser


def main(argv: Optional[List[str]] = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(encoding="utf-8", errors="replace")
            except Exception:
                pass
    parser = build_parser()
    args = parser.parse_args(argv)
    if not getattr(args, "command", None):
        # Default to serve when invoked with no subcommand, matching original UX
        args = parser.parse_args(["serve"])
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
