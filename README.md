# poem2image (诗境 · AI 画意)

[![CI](https://github.com/wang14721529-wq/poem2image/actions/workflows/ci.yml/badge.svg)](https://github.com/wang14721529-wq/poem2image/actions)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

**English** | [简体中文](README.zh-CN.md)

Turn Chinese classical poetry into ink-wash paintings using a local [ComfyUI](https://github.com/comfyanonymous/ComfyUI) backend and an optional LLM prompt writer (OpenAI-compatible API or local 4-bit Qwen2.5).

> **Why not feed Chinese poems straight into Stable Diffusion?**
> Diffusion text encoders trained primarily on English often render raw Chinese characters as garbled watermark text or miss classical motifs. `poem2image` extracts classical imagery, poetic mood, and narrative storyboard frames first, translates/expands them into structured English prompts, and guards against dropped motifs (such as dusk crows or lean horses) before submitting workflows to ComfyUI.

## Features

- **Poem-to-Image Studio**: Input a classical poem (or pick from built-in public-domain Tang/Song/Yuan presets), adjust per-imagery emphasis sliders `(motif:1.xx)` / `[motif]`, choose Guofeng substyles (`水墨写意`, `宋画工笔`, `敦煌壁画`), and generate with ComfyUI (default **25 steps**, DPM++ 2M Karras, CFG 7.0).
- **Zero-LLM Rule Engine + Optional LLM**: Works out of the box with no LLM or extra GPU memory using a 100+ classical imagery dictionary, mood detector, and 3-layer storyboard engine. Optionally connect any OpenAI-compatible endpoint (Ollama, llama.cpp server, vLLM, LM Studio, OpenAI/DeepSeek) or a local 4-bit `Qwen2.5-1.5B-Instruct` checkpoint for richer prompt rewriting.
- **Storyboard & Multi-Plan Drafting**: Automatically splits contrast/multi-scene poems into 1–4 narrative frames (`起 / 承 / 转 / 合`) or 3 Chinese visual angle plans (environment, character emotion, atmosphere).
- **Full ComfyUI Image Toolkit**: Pure txt2img, multi-LoRA chaining (SDXL), draft 4-up preview mode, FIFO batch queue with resume parameters, img2img, canvas mask inpainting, hires-fix upscaling, and standalone RealESRGAN super-resolution (1× / 2× / 4×).
- **Gallery, Feedback & Diagnostics**: Local JSONL gallery persistence, positive/negative rating tracking, task queue inspector, and deduplicated log viewer.
- **CLI & Python Library**: Inspect imagery/storyboards or export ready-to-run ComfyUI API workflow JSON straight from the terminal.

## Requirements

- Python **3.9+** (tested on 3.10 and 3.12 on Windows and Linux)
- A running local or reachable [ComfyUI](https://github.com/comfyanonymous/ComfyUI) instance for image generation (not required for prompt/storyboard/workflow CLI usage or running tests)
- **No third-party ComfyUI custom nodes are required** — all workflows use ComfyUI built-in nodes (`CheckpointLoaderSimple`, `LoraLoader`, `CLIPTextEncode`, `EmptyLatentImage`, `KSampler`, `VAEEncode`, `VAEEncodeForInpaint`, `VAEDecode`, `LoadImage`, `ImageScale`, `ImageScaleBy`, `ImageToMask`, `LatentUpscale`, `UpscaleModelLoader`, `ImageUpscaleWithModel`, `SaveImage`).

### External Models (Download Officially — Not Bundled)

Place downloaded models into your ComfyUI `models/` subdirectories:

| Purpose | Suggested Model | Target ComfyUI Folder | Official Source |
| --- | --- | --- | --- |
| Base ink-wash SDXL checkpoint | SDXL 1.0 Base or an SDXL Chinese ink-wash checkpoint (e.g. Moxin Ink Wash XL) | `ComfyUI/models/checkpoints/` | [Stability AI SDXL 1.0 (HuggingFace)](https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0) / [ModelScope](https://modelscope.cn/) / [Civitai](https://civitai.com/) |
| Inpainting checkpoint (optional) | `sd-v1-5-inpainting.ckpt` | `ComfyUI/models/checkpoints/` | [RunwayML SD 1.5 Inpainting (HuggingFace)](https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-inpainting) |
| Super-resolution (optional) | `RealESRGAN_x4plus.pth` | `ComfyUI/models/upscale_models/` | [Real-ESRGAN Releases (GitHub)](https://github.com/xinntao/Real-ESRGAN/releases) |
| Style LoRAs (optional, SDXL) | Any SDXL `.safetensors` LoRA | `ComfyUI/models/loras/` | Official model hubs (HuggingFace / Civitai / ModelScope) |
| Prompt LLM (optional) | `Qwen2.5-1.5B-Instruct` (via Ollama or local Transformers) | Ollama or local folder | [Qwen/Qwen2.5-1.5B-Instruct (HuggingFace)](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct) / [Ollama](https://ollama.com/library/qwen2.5) |

## Install

```bash
git clone https://github.com/wang14721529-wq/poem2image.git
cd poem2image

# Core web app + CLI (Flask + Pillow)
pip install -e .

# Recommended production server + memory telemetry + WebSocket progress
pip install -e ".[server]"

# Optional local 4-bit HuggingFace Transformers LLM support (CUDA GPU recommended)
pip install -e ".[local-llm]"
```

## Usage

### 1. Start the Web App

Start ComfyUI first (default `http://127.0.0.1:8188`), then launch Poem2Image:

```bash
poem2image serve --comfy-url http://127.0.0.1:8188 --port 7860
```

Open `http://127.0.0.1:7860` in your browser.

With an OpenAI-compatible local LLM (for example [Ollama](https://ollama.com/) running `qwen2.5:1.5b`):

```bash
poem2image serve \
  --comfy-url http://127.0.0.1:8188 \
  --llm-mode openai \
  --llm-api-base http://127.0.0.1:11434/v1 \
  --llm-model qwen2.5:1.5b
```

### 2. CLI Prompt & Workflow Inspection (No GPU Needed)

Analyze a classical poem into mood, imagery, English prompt, negative prompt, and storyboard:

```bash
poem2image prompt "枯藤老树昏鸦，小桥流水人家。古道西风瘦马，夕阳西下，断肠人在天涯。" --style-sub 水墨写意
```

Export a ready-to-submit ComfyUI API workflow JSON (default 25 steps):

```bash
poem2image workflow "床前明月光，疑是地上霜。" --model moxin_ink_wash_xl.safetensors --steps 25
```

## Configuration

Settings can be provided via CLI flags, environment variables, or a JSON file (`--config poem2image.json` or `POEM2IMAGE_CONFIG`).

| Environment Variable | Default | Description |
| --- | --- | --- |
| `POEM2IMAGE_HOST` | `127.0.0.1` | Bind host |
| `POEM2IMAGE_PORT` | `7860` | Bind port |
| `POEM2IMAGE_COMFY_URL` | `http://127.0.0.1:8188` | ComfyUI API base URL |
| `POEM2IMAGE_COMFY_DIR` | *(empty)* | Optional local ComfyUI install dir (enables start/stop & local output/model discovery) |
| `POEM2IMAGE_COMFY_OUTPUT_DIR` | `<data_dir>/outputs` | Output directory for saved images |
| `POEM2IMAGE_CHECKPOINTS_DIR` | *(empty)* | Optional checkpoints directory for truncated-file detection |
| `POEM2IMAGE_LORA_DIR` | *(empty)* | Optional LoRA directory (falls back to ComfyUI `/object_info/LoraLoader`) |
| `POEM2IMAGE_STEPS` | `25` | Default KSampler steps |
| `POEM2IMAGE_DATA_DIR` | `./poem2image_data` | Directory for `gallery.jsonl`, `batch_history.json`, `feedback.jsonl`, and logs |
| `POEM2IMAGE_LLM_MODE` | `auto` | `auto` \| `openai` \| `local` \| `none` |
| `POEM2IMAGE_LLM_API_BASE` | *(empty)* | OpenAI-compatible API base URL |
| `POEM2IMAGE_LLM_API_KEY` | *(empty)* | Optional API key (also reads `OPENAI_API_KEY`) |
| `POEM2IMAGE_LLM_MODEL` | `qwen2.5:1.5b` | Model name for OpenAI-compatible API mode |
| `POEM2IMAGE_LLM_LOCAL_PATH` | *(empty)* | Optional local HuggingFace model directory (also reads `POEM_LLM_PATH`) |
| `POEM2IMAGE_LOW_MEM` | `0` | Set `1` to skip local LLM loading and save RAM/VRAM |

## Limitations

- Image generation quality depends heavily on the SDXL/SD checkpoint and LoRAs installed in ComfyUI; no model weights are bundled.
- Without an LLM configured, prompt translation uses the built-in classical imagery dictionary (`IMAGERY_DICT`), which covers common Tang/Song/Yuan motifs well but may produce generic phrasing for uncommon idioms.
- Local 4-bit `transformers` LLM loading requires an NVIDIA CUDA environment with `torch`, `transformers`, and `bitsandbytes`; on CPU-only or tight-RAM machines, use `--llm-mode none` or point `--llm-api-base` at an external Ollama/llama.cpp server.
- Built-in gallery/task persistence is designed for single-user local deployment rather than multi-tenant production hosting.

## Development

```bash
pip install -e ".[dev]"
pytest -q
```

All tests run on CPU without a GPU or live ComfyUI installation by spinning up in-process localhost mock ComfyUI and OpenAI-compatible LLM HTTP servers.

## Roadmap

Tracked in [GitHub Issues](https://github.com/wang14721529-wq/poem2image/issues):

- [#1](https://github.com/wang14721529-wq/poem2image/issues/1) — Curated public-domain poem gallery examples and downloadable ComfyUI workflow JSON presets
- [#2](https://github.com/wang14721529-wq/poem2image/issues/2) — Multi-frame storyboard batch export as ZIP or vertical scroll sheet

## License

MIT
