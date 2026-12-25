# poem2image（诗境 · AI 画意）

[![CI](https://github.com/wang14721529-wq/poem2image/actions/workflows/ci.yml/badge.svg)](https://github.com/wang14721529-wq/poem2image/actions)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

[English](README.md) | **简体中文**

基于本地 [ComfyUI](https://github.com/comfyanonymous/ComfyUI) 与可选大语言模型（OpenAI 兼容接口或本地 4-bit Qwen2.5）的中国古典诗词国风生图网页工作台与命令行工具。

> **为什么不把中文古诗直接塞给 Stable Diffusion？**
> 英文为主的扩散模型文本编码器收到原始汉字后，容易在画面中渲染出乱码水印，或漏掉关键意象。`poem2image` 会先提取诗中意象、情感基调与分镜结构，转换为英文画面提示词，并通过意象确定性守卫补全易漏元素（如「昏鸦」「瘦马」），再交由 ComfyUI 出图。

## 核心功能

- **诗词画意工作台**：输入古诗词（内置公版唐宋元经典名篇示例），支持意象权重滑块（自动映射 `(词:1.xx)` 强化 / `[词]` 弱化）、国风子风格（水墨写意 / 宋画工笔 / 敦煌壁画）、草稿四宫格快筛，默认 **25 步**（DPM++ 2M Karras，CFG 7.0）。
- **零 LLM 可运行 + 可选大模型增强**：不装 LLM 也能借助内置 100+ 古典意象词典、情感基调规则与三层分镜引擎直接出图；也可接入任意 OpenAI 兼容接口（Ollama、llama.cpp、vLLM、LM Studio 等）或本地 4-bit `Qwen2.5-1.5B-Instruct` 润色提示词。
- **自动分镜与多方案**：按古今对比词或句式自动拆 1–4 帧「起 / 承 / 转 / 合」分镜，或生成场景 / 人物情绪 / 整体氛围 3 套中文方案。
- **完整 ComfyUI 绘图工具链**：纯生图、SDXL 多 LoRA 串联、FIFO 批量队列与断点参数恢复、图生图（Img2Img）、画布涂抹局部重绘（Inpaint）、高清修复（Hires Fix）与独立 RealESRGAN 图片高清化（1× / 2× / 4×）。
- **画廊、反馈与日志**：本地 JSONL 作品画廊、好评/差评统计、任务队列状态面板及重复行压缩日志查看器。
- **命令行与 Python 库**：无需 GPU 即可在终端解析诗词意象/分镜，或直接导出 ComfyUI API 工作流 JSON。

## 运行要求

- Python **3.9+**（已在 Windows 与 Linux 的 Python 3.10 / 3.12 通过测试）
- 生图需本地或可访问的 [ComfyUI](https://github.com/comfyanonymous/ComfyUI) 服务（仅跑命令行提示词/工作流或 pytest 测试无需 ComfyUI 与 GPU）
- **无需安装第三方 ComfyUI 自定义节点**：全部工作流均基于 ComfyUI 原生内置节点。

### 外部模型获取（请从官方渠道下载，本仓库不含权重）

将下载好的模型放入你的 ComfyUI `models/` 对应目录：

| 用途 | 推荐模型 | ComfyUI 目录 | 官方获取渠道 |
| --- | --- | --- | --- |
| 国风/水墨 SDXL 底模 | SDXL 1.0 Base 或 SDXL 国风水墨底模（如墨幽人造物 Moxin XL） | `ComfyUI/models/checkpoints/` | [HuggingFace SDXL 1.0](https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0) / [魔搭 ModelScope](https://modelscope.cn/) / [Civitai](https://civitai.com/) |
| 局部重绘底模（可选） | `sd-v1-5-inpainting.ckpt` | `ComfyUI/models/checkpoints/` | [HuggingFace SD 1.5 Inpainting](https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-inpainting) |
| 图片超分模型（可选） | `RealESRGAN_x4plus.pth` | `ComfyUI/models/upscale_models/` | [Real-ESRGAN GitHub Releases](https://github.com/xinntao/Real-ESRGAN/releases) |
| 风格 LoRA（可选，SDXL） | 任意 SDXL `.safetensors` LoRA | `ComfyUI/models/loras/` | HuggingFace / ModelScope / Civitai |
| 提示词润色 LLM（可选） | `Qwen2.5-1.5B-Instruct` | Ollama 或本地目录 | [HuggingFace Qwen2.5-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct) / [Ollama](https://ollama.com/library/qwen2.5) |

## 安装

```bash
git clone https://github.com/wang14721529-wq/poem2image.git
cd poem2image

# 核心网页服务 + CLI（Flask + Pillow）
pip install -e .

# 推荐：附带 waitress 生产服务器、内存监控与 WebSocket 步数进度
pip install -e ".[server]"

# 可选：本地 4-bit HuggingFace Transformers LLM 支持（建议 CUDA GPU）
pip install -e ".[local-llm]"
```

## 使用方式

### 1. 启动网页工作台

先启动 ComfyUI（默认 `http://127.0.0.1:8188`），再启动 Poem2Image：

```bash
poem2image serve --comfy-url http://127.0.0.1:8188 --port 7860
```

浏览器访问 `http://127.0.0.1:7860`。

如需接入 OpenAI 兼容 LLM（例如本机 [Ollama](https://ollama.com/) 跑的 `qwen2.5:1.5b`）：

```bash
poem2image serve \
  --comfy-url http://127.0.0.1:8188 \
  --llm-mode openai \
  --llm-api-base http://127.0.0.1:11434/v1 \
  --llm-model qwen2.5:1.5b
```

### 2. 命令行解析诗词与导出工作流（无需 GPU）

分析古诗意象、基调、英文提示词与自动分镜：

```bash
poem2image prompt "枯藤老树昏鸦，小桥流水人家。古道西风瘦马，夕阳西下，断肠人在天涯。" --style-sub 水墨写意
```

导出可直接提交给 ComfyUI 的 API 工作流 JSON（默认 25 步）：

```bash
poem2image workflow "床前明月光，疑是地上霜。" --model moxin_ink_wash_xl.safetensors --steps 25
```

## 配置项

支持 CLI 参数、环境变量或 JSON 配置文件（`--config poem2image.json` 或 `POEM2IMAGE_CONFIG`）：

| 环境变量 | 默认值 | 说明 |
| --- | --- | --- |
| `POEM2IMAGE_HOST` | `127.0.0.1` | 监听地址 |
| `POEM2IMAGE_PORT` | `7860` | 监听端口 |
| `POEM2IMAGE_COMFY_URL` | `http://127.0.0.1:8188` | ComfyUI API 地址 |
| `POEM2IMAGE_COMFY_DIR` | *(空)* | 可选：本地 ComfyUI 安装目录（用于网页启停与本地目录探测） |
| `POEM2IMAGE_COMFY_OUTPUT_DIR` | `<data_dir>/outputs` | 生成图片保存目录 |
| `POEM2IMAGE_CHECKPOINTS_DIR` | *(空)* | 可选：底模目录（用于损坏/截断文件检测） |
| `POEM2IMAGE_LORA_DIR` | *(空)* | 可选：LoRA 目录（未配置时自动从 ComfyUI API 拉取） |
| `POEM2IMAGE_STEPS` | `25` | 默认采样步数 |
| `POEM2IMAGE_DATA_DIR` | `./poem2image_data` | 画廊、批次、反馈与日志持久化目录 |
| `POEM2IMAGE_LLM_MODE` | `auto` | `auto` \| `openai` \| `local` \| `none` |
| `POEM2IMAGE_LLM_API_BASE` | *(空)* | OpenAI 兼容接口地址 |
| `POEM2IMAGE_LLM_API_KEY` | *(空)* | 可选接口密钥（同时兼容 `OPENAI_API_KEY`） |
| `POEM2IMAGE_LLM_MODEL` | `qwen2.5:1.5b` | 接口模式使用的模型名 |
| `POEM2IMAGE_LLM_LOCAL_PATH` | *(空)* | 可选本地 HuggingFace 模型目录（兼容 `POEM_LLM_PATH`） |
| `POEM2IMAGE_LOW_MEM` | `0` | 设为 `1` 关闭本地 LLM 加载，节省内存/显存 |

## 已知局限

- 出图质量取决于 ComfyUI 中安装的底模与 LoRA，本仓库不内置任何模型权重。
- 未配置 LLM 时完全依赖内置意象词典（`IMAGERY_DICT`）拼装英文提示词，对冷门典故表达较概括。
- 本地 4-bit Transformers 加载依赖 NVIDIA CUDA 环境；内存紧张或无独显环境建议使用 `--llm-mode none` 或接入独立运行的 Ollama / llama.cpp 服务。
- 面向本机单用户设计，未包含多用户鉴权。

## 开发与测试

```bash
pip install -e ".[dev]"
pytest -q
```

测试套件内置本地 Mock ComfyUI 与 Mock OpenAI 兼容 LLM HTTP 服务，全程 CPU 即可 100% 运行通过。

## 路线图（Roadmap）

对应追踪于 [GitHub Issues](https://github.com/wang14721529-wq/poem2image/issues)：

- [#1](https://github.com/wang14721529-wq/poem2image/issues/1) — 补充精选古诗词成图示例与可下载的 ComfyUI 工作流 JSON 预设
- [#2](https://github.com/wang14721529-wq/poem2image/issues/2) — 支持将分镜多图批量导出为压缩包或竖向长卷拼接图

## 许可证

MIT
