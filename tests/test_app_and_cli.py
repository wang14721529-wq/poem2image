"""End-to-end Flask API, HTML/CSS/JS asset serving, and CLI tests."""

from __future__ import annotations

import base64
import json
import time

from conftest import make_test_png
from poem2image.cli import main as cli_main


def _poll_until_done(client, task_id: str, timeout: float = 5.0):
    deadline = time.time() + timeout
    while time.time() < deadline:
        resp = client.get(f"/api/progress/{task_id}")
        assert resp.status_code == 200
        data = resp.get_json()
        if data.get("done"):
            return data
        time.sleep(0.03)
    raise AssertionError(f"Task {task_id} did not finish within {timeout}s")


def test_html_and_static_assets_serve_200(app_and_client):
    _app, client, _state = app_and_client
    r_html = client.get("/")
    assert r_html.status_code == 200
    body = r_html.get_data(as_text=True)
    assert "诗境 · AI 画意" in body
    assert "/static/style.css" in body
    assert "/static/app.js" in body
    assert 'value="25"' in body

    r_css = client.get("/static/style.css")
    assert r_css.status_code == 200
    assert "--accent" in r_css.get_data(as_text=True)

    r_js = client.get("/static/app.js")
    assert r_js.status_code == 200
    assert "/api/generate_async" in r_js.get_data(as_text=True)


def test_status_models_poems_and_prompt_routes(app_and_client):
    _app, client, _state = app_and_client
    st = client.get("/api/status").get_json()
    assert st["comfy"] is True
    assert st["default_steps"] == 25

    poems = client.get("/api/poems").get_json()
    assert len(poems["poems"]) >= 4

    models = client.get("/api/models").get_json()
    assert any(m["name"] == "moxin_ink_wash_xl.safetensors" for m in models["models"])

    loras = client.get("/api/loras/list").get_json()
    assert loras["count"] == 1
    assert client.get("/api/loras/presets?view=poem").status_code == 200
    assert client.get("/api/resolutions").status_code == 200

    poem = "枯藤老树昏鸦，小桥流水人家。古道西风瘦马，夕阳西下，断肠人在天涯。"
    sb = client.post("/api/storyboard", json={"poem": poem}).get_json()
    assert sb["n"] >= 1

    plans = client.post("/api/plan_prompts", json={"poem": poem}).get_json()
    assert len(plans["plans"]) == 3

    exp = client.post("/api/expand_prompt", json={"poem": poem}).get_json()
    assert "withered vine" in exp["en"].lower()

    neg = client.post("/api/auto_negative", json={"poem": poem}).get_json()
    assert "watermark" in neg["negative"]

    opt = client.post("/api/optimize", json={"poem": poem, "prompt_en": "ancient road"}).get_json()
    assert opt["diffs"]
    assert "ink wash" in opt["new_en"].lower()


def test_sync_and_async_poem_generation_gallery_and_outputs(app_and_client):
    _app, client, state = app_and_client
    poem = "床前明月光，疑是地上霜。举头望明月，低头思故乡。"

    # Sync generation
    r_sync = client.post(
        "/api/generate",
        json={"poem": poem, "model": "moxin_ink_wash_xl.safetensors", "seed": 42},
    )
    assert r_sync.status_code == 200
    d_sync = r_sync.get_json()
    assert d_sync["steps"] == 25
    assert d_sync["image"].startswith("data:image/png;base64,")
    assert state.submitted_workflows[-1]["3"]["inputs"]["steps"] == 25

    # Async generation with default 25 steps and draft=False
    r_async = client.post(
        "/api/generate_async",
        json={
            "poem": poem,
            "model": "moxin_ink_wash_xl.safetensors",
            "style_sub": "水墨写意",
            "weights": {"明月": 1.8},
            "use_lora": True,
            "lora_name": "guofeng_ink.safetensors",
        },
    )
    assert r_async.status_code == 200
    tid = r_async.get_json()["task_id"]
    done = _poll_until_done(client, tid)
    assert done["error"] is None
    assert done["result"]["steps"] == 25
    assert done["result"]["image"].startswith("data:image/png;base64,")
    img_name = done["result"]["image_path"]

    # Gallery recorded and output file retrievable
    gal = client.get("/api/gallery").get_json()
    assert len(gal["items"]) >= 1
    assert client.get(f"/api/outputs/file/{img_name}").status_code == 200
    assert client.get("/api/outputs/list").get_json()["count"] >= 1

    # Upscale generated output
    r_up = client.post(
        "/api/upscale",
        json={
            "image_path": img_name,
            "ckpt": "moxin_ink_wash_xl.safetensors",
            "prompt": "bright moon",
            "method": "hires",
            "scale": 2,
        },
    )
    assert r_up.status_code == 200
    up_done = _poll_until_done(client, r_up.get_json()["task_id"])
    assert up_done["error"] is None
    assert up_done["result"]["image"].startswith("data:image/png;base64,")

    # Feedback & logs & tasks
    fb = client.post("/api/feedback", json={"rating": "good", "poem": poem, "image_path": img_name})
    assert fb.status_code == 200
    assert client.get("/api/feedback/stats").get_json()["good"] == 1
    assert client.get("/api/logs?dedup=1").status_code == 200
    assert client.get("/api/tasks/status").get_json()["recent_count"] >= 1

    # Path traversal blocked on outputs delete/file
    assert client.post("/api/outputs/delete", json={"name": "../evil.png"}).status_code == 400
    assert client.get("/api/outputs/file/..%2Fevil.png").status_code == 400


def test_pure_batch_img2img_inpaint_and_enhance(app_and_client):
    _app, client, state = app_and_client
    png_b64 = "data:image/png;base64," + base64.b64encode(make_test_png()).decode("ascii")

    # Pure generate
    r_pure = client.post(
        "/api/pure_generate",
        json={"prompt": "misty river ink wash", "model": "moxin_ink_wash_xl.safetensors"},
    )
    assert r_pure.status_code == 200
    p_done = _poll_until_done(client, r_pure.get_json()["task_id"])
    assert p_done["error"] is None

    # Batch generate (2 prompts)
    r_batch = client.post(
        "/api/batch_generate",
        json={
            "prompts": ["ink mountain", "bamboo forest"],
            "model": "moxin_ink_wash_xl.safetensors",
            "title": "经典山水",
        },
    )
    assert r_batch.status_code == 200
    bid = r_batch.get_json()["batch_id"]
    for tid in r_batch.get_json()["tids"]:
        assert _poll_until_done(client, tid)["error"] is None
    assert client.get(f"/api/batch/{bid}/prompts").get_json()["done"] == 2
    assert client.get(f"/api/batch/{bid}/resume_params").get_json()["steps"] == 25
    assert client.get("/api/batches").get_json()["summary"]["total"] == 2

    # Img2Img
    r_i2i = client.post(
        "/api/img2img",
        json={
            "image": png_b64,
            "prompt": "ink wash adaptation",
            "model": "moxin_ink_wash_xl.safetensors",
            "denoise": 0.6,
        },
    )
    assert r_i2i.status_code == 200
    assert _poll_until_done(client, r_i2i.get_json()["task_id"])["error"] is None

    # Inpaint
    r_ip = client.post(
        "/api/inpaint",
        json={
            "image": png_b64,
            "mask": png_b64,
            "prompt_override": "dusk crows on branch",
            "model": "sd-v1-5-inpainting.ckpt",
        },
    )
    assert r_ip.status_code == 200
    assert r_ip.get_json()["steps"] == 25

    # Enhance
    assert client.get("/api/enhance/models").status_code == 200
    r_enh = client.post("/api/enhance", json={"image": png_b64, "scale": 2})
    assert r_enh.status_code == 200
    e_done = _poll_until_done(client, r_enh.get_json()["task_id"])
    assert e_done["error"] is None
    assert e_done["result"]["out_w"] == 128

    # Stop endpoint triggers ComfyUI /interrupt
    r_stop = client.post("/api/pure_stop")
    assert r_stop.status_code == 200
    assert state.interrupted is True


def test_cli_prompt_and_workflow_commands(capsys):
    rc = cli_main(["prompt", "床前明月光，疑是地上霜。举头望明月，低头思故乡。", "--json"])
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert out["mood"] == "homesick"
    assert "明月" in out["imagery"]
    assert len(out["storyboard"]) >= 1

    rc2 = cli_main(["workflow", "枯藤老树昏鸦，小桥流水人家。", "--model", "moxin_ink_wash_xl.safetensors"])
    assert rc2 == 0
    wf = json.loads(capsys.readouterr().out)
    assert wf["3"]["inputs"]["steps"] == 25
    assert wf["4"]["inputs"]["ckpt_name"] == "moxin_ink_wash_xl.safetensors"
