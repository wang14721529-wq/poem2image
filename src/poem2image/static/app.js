(function () {
  "use strict";

  const $ = (id) => document.getElementById(id);
  const state = {
    weights: {},
    lastResult: null,
    lastPoem: "",
    lastModel: "",
    lowmem: false,
    ipBaseDataUrl: "",
    ipDrawing: false,
    ipMaskCanvas: null,
  };

  function showBanner(msg) {
    const el = $("globalBanner");
    if (!msg) {
      el.hidden = true;
      el.textContent = "";
      return;
    }
    el.hidden = false;
    el.textContent = msg;
  }

  async function api(path, opts) {
    const r = await fetch(path, opts);
    const data = await r.json().catch(() => ({}));
    if (!r.ok) {
      throw new Error(data.error || `HTTP ${r.status}`);
    }
    return data;
  }

  // ---------------- Tabs ----------------
  document.querySelectorAll(".tab").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".tab").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      const target = btn.dataset.view;
      document.querySelectorAll(".view").forEach((sec) => {
        sec.hidden = sec.id !== `view-${target}`;
      });
      if (target === "gallery") loadGallery();
      if (target === "tasks") {
        loadTasks();
        loadLogs();
      }
      if (target === "settings") refreshStatus();
    });
  });

  // ---------------- Status & Init ----------------
  async function refreshStatus() {
    try {
      const st = await api("/api/status");
      state.lowmem = !!st.lowmem;
      const pComfy = $("pillComfy");
      pComfy.textContent = st.comfy ? "ComfyUI：在线" : "ComfyUI：离线";
      pComfy.className = "pill " + (st.comfy ? "ok" : "warn");

      const pLlm = $("pillLlm");
      const mode = (st.llm_info && st.llm_info.mode) || "auto";
      pLlm.textContent = st.llm ? `LLM：已就绪 (${mode})` : "LLM：规则引擎模式";
      pLlm.className = "pill " + (st.llm ? "ok" : "");

      $("pillMem").textContent = st.mem_available_mb
        ? `RAM 可用：${(st.mem_available_mb / 1024).toFixed(1)} GB`
        : `步数默认：${st.default_steps || 25}`;

      const list = $("settingsList");
      if (list) {
        const cfg = st.config || {};
        list.innerHTML = [
          ["ComfyUI 地址", cfg.comfy_url || ""],
          ["默认采样步数", String(cfg.default_steps || 25)],
          ["LLM 模式", `${cfg.llm_mode || "auto"}（API: ${cfg.llm_api_configured ? "已配置" : "未配置"} / 本地: ${cfg.llm_local_configured ? "已配置" : "未配置"}）`],
          ["低内存模式", st.lowmem ? "已开启" : "未开启"],
          ["数据目录", cfg.data_dir || ""],
        ]
          .map(([k, v]) => `<div class="row"><span>${k}</span><code>${v}</code></div>`)
          .join("");
      }
      showBanner("");
    } catch (e) {
      showBanner("无法连接 Poem2Image 后端服务：" + e.message);
    }
  }

  async function loadDropdowns() {
    try {
      const [poems, resData, modData, loraData, enhData] = await Promise.all([
        api("/api/poems"),
        api("/api/resolutions"),
        api("/api/models"),
        api("/api/loras/list"),
        api("/api/enhance/models"),
      ]);

      const qp = $("quickPoems");
      qp.innerHTML = "";
      (poems.poems || []).forEach((p) => {
        const b = document.createElement("button");
        b.textContent = p.title;
        b.title = p.author || "";
        b.addEventListener("click", () => {
          $("poemInput").value = p.poem;
          onPoemChange();
        });
        qp.appendChild(b);
      });

      const resOpts = (resData.presets || [])
        .map((p) => `<option value="${p.key}">${p.label}</option>`)
        .join("");
      $("poemRes").innerHTML = resOpts;
      $("pureRes").innerHTML = resOpts;

      const models = modData.models || [];
      const modOpts = models.length
        ? models
            .map(
              (m) =>
                `<option value="${m.name}">${m.name} (${m.style}${m.corrupt ? " · 疑似损坏" : ""})</option>`
            )
            .join("")
        : '<option value="moxin_ink_wash_xl.safetensors">moxin_ink_wash_xl.safetensors（离线占位）</option>';
      ["poemModel", "pureModel", "i2iModel", "ipModel"].forEach((id) => {
        $(id).innerHTML = modOpts;
      });

      const loras = loraData.items || [];
      const loraOpts =
        '<option value="">不使用 LoRA</option>' +
        loras.map((l) => `<option value="${l.name}">${l.name}</option>`).join("");
      $("poemLora").innerHTML = loraOpts;
      $("pureLora").innerHTML = loraOpts;

      $("enhModel").innerHTML = (enhData.models || [])
        .map((m) => `<option value="${m}">${m}</option>`)
        .join("");
    } catch (e) {
      showBanner("初始化选项失败：" + e.message);
    }
  }

  // ---------------- Poem Imagery ----------------
  let imageryTimer = null;
  function onPoemChange() {
    const text = $("poemInput").value;
    $("poemCount").textContent = String([...text].length);
    clearTimeout(imageryTimer);
    if (text.trim().length < 2) {
      $("imageryBox").hidden = true;
      return;
    }
    imageryTimer = setTimeout(async () => {
      try {
        const d = await api("/api/imagery", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ poem: text }),
        });
        $("poemMood").textContent = d.mood || "neutral";
        const items = d.imagery || [];
        if (!items.length) {
          $("imageryBox").hidden = true;
          return;
        }
        $("imageryBox").hidden = false;
        const box = $("imageryList");
        box.innerHTML = "";
        state.weights = {};
        items.slice(0, 10).forEach((it) => {
          state.weights[it.cn] = 1.0;
          const row = document.createElement("div");
          row.className = "imagery-item";
          row.innerHTML = `<span class="tag">${it.cn}</span><input type="range" min="0.4" max="2.0" step="0.1" value="1.0" /><span>1.0</span>`;
          const rng = row.querySelector("input");
          const val = row.querySelector("span:last-child");
          rng.addEventListener("input", () => {
            state.weights[it.cn] = parseFloat(rng.value);
            val.textContent = parseFloat(rng.value).toFixed(1);
          });
          box.appendChild(row);
        });
      } catch (_e) {}
    }, 300);
  }
  $("poemInput").addEventListener("input", onPoemChange);

  // ---------------- Prompt Tools ----------------
  $("btnStoryboard").addEventListener("click", async () => {
    const poem = $("poemInput").value.trim();
    if (!poem) return showBanner("请先输入古诗词");
    try {
      const d = await api("/api/storyboard", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ poem }),
      });
      $("storyboardBox").hidden = false;
      const grid = $("sbGrid");
      grid.innerHTML = "";
      (d.frames || []).forEach((f) => {
        const card = document.createElement("div");
        card.className = "sb-card";
        card.innerHTML = `<b>[${f.key}] ${f.title}</b> ${f.role ? `(${f.role})` : ""}<br><span class="muted">${f.quote || ""}</span><br>${f.cn}`;
        card.addEventListener("click", () => {
          $("poemPromptCn").value = f.cn;
        });
        grid.appendChild(card);
      });
    } catch (e) {
      showBanner("分镜失败：" + e.message);
    }
  });

  $("btnPlan").addEventListener("click", async () => {
    const poem = $("poemInput").value.trim();
    if (!poem) return showBanner("请先输入古诗词");
    try {
      const d = await api("/api/plan_prompts", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ poem }),
      });
      $("planBox").hidden = false;
      const grid = $("planGrid");
      grid.innerHTML = "";
      (d.plans || []).forEach((p) => {
        const card = document.createElement("div");
        card.className = "sb-card";
        card.innerHTML = `<b>方案 ${p.key}</b><br>${p.cn}`;
        card.addEventListener("click", () => {
          $("poemPromptCn").value = p.cn;
        });
        grid.appendChild(card);
      });
    } catch (e) {
      showBanner("方案生成失败：" + e.message);
    }
  });

  $("btnExpand").addEventListener("click", async () => {
    const poem = $("poemInput").value.trim();
    if (!poem) return showBanner("请先输入古诗词");
    try {
      const d = await api("/api/expand_prompt", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ poem }),
      });
      $("poemPromptOverride").value = d.en || "";
    } catch (e) {
      showBanner("扩写失败：" + e.message);
    }
  });

  $("btnAutoNeg").addEventListener("click", async () => {
    const poem = $("poemInput").value.trim();
    if (!poem) return showBanner("请先输入古诗词");
    try {
      const d = await api("/api/auto_negative", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ poem, scene: $("poemPromptCn").value.trim() }),
      });
      $("poemNegative").value = d.negative || "";
    } catch (e) {
      showBanner("生成负向词失败：" + e.message);
    }
  });

  $("btnOptimize").addEventListener("click", async () => {
    const poem = $("poemInput").value.trim();
    if (!poem) return showBanner("请先输入古诗词");
    try {
      const d = await api("/api/optimize", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          poem,
          prompt_cn: $("poemPromptCn").value.trim(),
          prompt_en: $("poemPromptOverride").value.trim() || (state.lastResult && state.lastResult.prompt) || "",
        }),
      });
      if (d.new_cn) $("poemPromptCn").value = d.new_cn;
      if (d.new_en) $("poemPromptOverride").value = d.new_en;
      if (d.extra_negative) $("poemNegative").value = d.extra_negative;
    } catch (e) {
      showBanner("优化提示词失败：" + e.message);
    }
  });

  // ---------------- Poll Helper ----------------
  async function pollTask(tid, onProgress) {
    while (true) {
      const t = await api(`/api/progress/${tid}`);
      if (onProgress) onProgress(t);
      if (t.done) {
        if (t.error) throw new Error(t.error);
        return t.result;
      }
      await new Promise((res) => setTimeout(res, 700));
    }
  }

  function renderPreview(stageEl, result) {
    stageEl.innerHTML = "";
    if (result.images && result.images.length) {
      stageEl.classList.add("draft-grid");
      result.images.forEach((src) => {
        const img = document.createElement("img");
        img.src = src;
        stageEl.appendChild(img);
      });
    } else if (result.image) {
      stageEl.classList.remove("draft-grid");
      const img = document.createElement("img");
      img.src = result.image;
      stageEl.appendChild(img);
    }
  }

  // ---------------- Poem Generate ----------------
  $("btnGenerate").addEventListener("click", async () => {
    const poem = $("poemInput").value.trim();
    const prompt_cn = $("poemPromptCn").value.trim();
    const prompt_override = $("poemPromptOverride").value.trim();
    if (!poem && !prompt_cn && !prompt_override) return showBanner("请输入古诗词或提示词");
    const model = $("poemModel").value;
    const weights = {};
    for (const [k, v] of Object.entries(state.weights)) {
      if (Math.abs(v - 1.0) > 0.01) weights[k] = v;
    }
    showBanner("");
    $("progressWrap").hidden = false;
    $("progressStage").textContent = "已提交队列…";
    $("progressPct").textContent = "0%";
    $("progressBar").style.width = "0%";

    try {
      const { task_id } = await api("/api/generate_async", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          poem,
          model,
          resolution: $("poemRes").value,
          steps: parseInt($("poemSteps").value, 10) || 25,
          style_sub: $("poemStyleSub").value,
          weights,
          prompt_cn,
          prompt_override,
          negative: $("poemNegative").value.trim(),
          draft: $("poemDraft").checked,
          use_lora: !!$("poemLora").value,
          lora_name: $("poemLora").value,
          seed: $("poemSeed").value.trim() || null,
        }),
      });
      const res = await pollTask(task_id, (t) => {
        $("progressStage").textContent = t.stage || "生成中…";
        $("progressPct").textContent = `${Math.round(t.pct || 0)}%`;
        $("progressBar").style.width = `${Math.round(t.pct || 0)}%`;
      });
      state.lastResult = res;
      state.lastPoem = poem;
      state.lastModel = model;
      renderPreview($("previewStage"), res);
      $("genMeta").textContent = `${res.resolution || ""} · ${res.steps || 25}步 · seed ${res.seed ?? ""}`;
      $("promptOut").hidden = false;
      $("promptOutText").textContent = res.prompt || "";
    } catch (e) {
      showBanner(e.message);
    }
  });

  $("btnStopGen").addEventListener("click", async () => {
    try {
      await api("/api/pure_stop", { method: "POST" });
      showBanner("已发送停止指令");
    } catch (e) {
      showBanner(e.message);
    }
  });

  async function sendFeedback(rating) {
    if (!state.lastResult) return;
    await api("/api/feedback", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        rating,
        poem: state.lastPoem,
        prompt: state.lastResult.prompt || "",
        image_path: state.lastResult.image_path || "",
      }),
    });
    showBanner("已记录反馈");
  }
  $("btnFeedbackGood").addEventListener("click", () => sendFeedback("good"));
  $("btnFeedbackBad").addEventListener("click", () => sendFeedback("bad"));

  $("btnUpscaleLast").addEventListener("click", async () => {
    if (!state.lastResult || !state.lastResult.image_path) return;
    try {
      const { task_id } = await api("/api/upscale", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          image_path: state.lastResult.image_path,
          ckpt: state.lastModel,
          prompt: state.lastResult.prompt || "",
          method: "hires",
          scale: 2,
        }),
      });
      const res = await pollTask(task_id);
      state.lastResult = res;
      renderPreview($("previewStage"), res);
      $("genMeta").textContent = res.resolution || "高清修复完成";
    } catch (e) {
      showBanner("高清修复失败：" + e.message);
    }
  });

  // ---------------- Pure / Batch ----------------
  $("btnPureGen").addEventListener("click", async () => {
    const prompt = $("purePrompt").value.trim();
    if (!prompt) return showBanner("请输入提示词");
    $("pureStatus").textContent = "提交中…";
    try {
      const lora = $("pureLora").value;
      const { task_id } = await api("/api/pure_generate", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          prompt,
          negative: $("pureNegative").value.trim(),
          model: $("pureModel").value,
          resolution: $("pureRes").value,
          steps: parseInt($("pureSteps").value, 10) || 25,
          use_lora: !!lora,
          lora_name: lora,
          lora_strength: parseFloat($("pureLoraStrength").value) || 0.8,
        }),
      });
      const res = await pollTask(task_id, (t) => {
        $("pureStatus").textContent = `${t.stage || "生成中"} (${Math.round(t.pct || 0)}%)`;
      });
      renderPreview($("purePreview"), res);
      $("pureStatus").textContent = `完成：${res.resolution || ""}`;
    } catch (e) {
      $("pureStatus").textContent = "失败：" + e.message;
    }
  });

  $("btnPureBatch").addEventListener("click", async () => {
    const prompts = $("purePrompt").value.trim();
    if (!prompts) return showBanner("请按行输入提示词");
    try {
      const lora = $("pureLora").value;
      const d = await api("/api/batch_generate", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          prompts,
          negative: $("pureNegative").value.trim(),
          model: $("pureModel").value,
          resolution: $("pureRes").value,
          steps: parseInt($("pureSteps").value, 10) || 25,
          use_lora: !!lora,
          lora_name: lora,
          title: $("pureBatchTitle").value.trim(),
        }),
      });
      $("pureStatus").textContent = `已提交批次 ${d.batch_id}（共 ${d.total} 条），可在「任务与日志」查看进度`;
    } catch (e) {
      $("pureStatus").textContent = "批量提交失败：" + e.message;
    }
  });

  // ---------------- Img2Img ----------------
  function readFileDataUrl(input) {
    return new Promise((resolve, reject) => {
      const file = input.files && input.files[0];
      if (!file) return reject(new Error("请先选择图片"));
      const fr = new FileReader();
      fr.onload = () => resolve(String(fr.result));
      fr.onerror = () => reject(new Error("读取文件失败"));
      fr.readAsDataURL(file);
    });
  }

  $("i2iDenoise").addEventListener("input", () => {
    $("i2iDenoiseVal").textContent = parseFloat($("i2iDenoise").value).toFixed(2);
  });

  $("btnI2iGen").addEventListener("click", async () => {
    try {
      const image = await readFileDataUrl($("i2iFile"));
      $("i2iStatus").textContent = "生成中…";
      const { task_id } = await api("/api/img2img", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          image,
          prompt: $("i2iPrompt").value.trim(),
          model: $("i2iModel").value,
          denoise: parseFloat($("i2iDenoise").value),
          steps: parseInt($("i2iSteps").value, 10) || 25,
        }),
      });
      const res = await pollTask(task_id);
      renderPreview($("i2iPreview"), res);
      $("i2iStatus").textContent = "完成";
    } catch (e) {
      $("i2iStatus").textContent = "失败：" + e.message;
    }
  });

  // ---------------- Inpaint Canvas ----------------
  const ipCanvas = $("ipCanvas");
  const ipCtx = ipCanvas.getContext("2d");
  state.ipMaskCanvas = document.createElement("canvas");
  state.ipMaskCanvas.width = 512;
  state.ipMaskCanvas.height = 512;
  const maskCtx = state.ipMaskCanvas.getContext("2d");
  maskCtx.fillStyle = "#000000";
  maskCtx.fillRect(0, 0, 512, 512);

  $("ipFile").addEventListener("change", async () => {
    try {
      const url = await readFileDataUrl($("ipFile"));
      state.ipBaseDataUrl = url;
      const img = new Image();
      img.onload = () => {
        ipCanvas.width = img.width;
        ipCanvas.height = img.height;
        state.ipMaskCanvas.width = img.width;
        state.ipMaskCanvas.height = img.height;
        ipCtx.drawImage(img, 0, 0);
        maskCtx.fillStyle = "#000000";
        maskCtx.fillRect(0, 0, img.width, img.height);
      };
      img.src = url;
    } catch (_e) {}
  });

  function drawMaskDot(evt) {
    const rect = ipCanvas.getBoundingClientRect();
    const x = ((evt.clientX - rect.left) / rect.width) * ipCanvas.width;
    const y = ((evt.clientY - rect.top) / rect.height) * ipCanvas.height;
    const r = parseInt($("ipBrush").value, 10) || 24;
    ipCtx.fillStyle = "rgba(255, 255, 255, 0.55)";
    ipCtx.beginPath();
    ipCtx.arc(x, y, r, 0, Math.PI * 2);
    ipCtx.fill();

    maskCtx.fillStyle = "#ffffff";
    maskCtx.beginPath();
    maskCtx.arc(x, y, r, 0, Math.PI * 2);
    maskCtx.fill();
  }

  ipCanvas.addEventListener("mousedown", (e) => { state.ipDrawing = true; drawMaskDot(e); });
  ipCanvas.addEventListener("mousemove", (e) => { if (state.ipDrawing) drawMaskDot(e); });
  window.addEventListener("mouseup", () => { state.ipDrawing = false; });

  $("btnIpClear").addEventListener("click", () => {
    maskCtx.fillStyle = "#000000";
    maskCtx.fillRect(0, 0, state.ipMaskCanvas.width, state.ipMaskCanvas.height);
    if (state.ipBaseDataUrl) {
      const img = new Image();
      img.onload = () => ipCtx.drawImage(img, 0, 0);
      img.src = state.ipBaseDataUrl;
    }
  });

  $("btnIpRun").addEventListener("click", async () => {
    if (!state.ipBaseDataUrl) return showBanner("请先上传底图");
    $("ipStatus").textContent = "重绘中…";
    try {
      const d = await api("/api/inpaint", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          image: state.ipBaseDataUrl,
          mask: state.ipMaskCanvas.toDataURL("image/png"),
          prompt_override: $("ipPrompt").value.trim(),
          model: $("ipModel").value,
          steps: parseInt($("ipSteps").value, 10) || 25,
        }),
      });
      renderPreview($("ipPreview"), d);
      $("ipStatus").textContent = `完成 (${d.ckpt || ""})`;
    } catch (e) {
      $("ipStatus").textContent = "失败：" + e.message;
    }
  });

  // ---------------- Enhance ----------------
  $("btnEnhRun").addEventListener("click", async () => {
    try {
      const image = await readFileDataUrl($("enhFile"));
      $("enhStatus").textContent = "高清化处理中…";
      const { task_id } = await api("/api/enhance", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          image,
          model: $("enhModel").value,
          scale: parseFloat($("enhScale").value),
        }),
      });
      const res = await pollTask(task_id);
      renderPreview($("enhPreview"), res);
      $("enhStatus").textContent = res.resolution || "完成";
    } catch (e) {
      $("enhStatus").textContent = "失败：" + e.message;
    }
  });

  // ---------------- Gallery ----------------
  async function loadGallery() {
    try {
      const d = await api("/api/gallery");
      const grid = $("galleryGrid");
      const items = d.items || [];
      if (!items.length) {
        grid.innerHTML = '<div class="muted">暂无画廊记录</div>';
        return;
      }
      grid.innerHTML = items
        .map(
          (it) =>
            `<div class="gal-card"><img src="${it.img_url}" loading="lazy" alt="" /><div class="meta"><b>${(it.poem || "无标题").slice(0, 28)}</b><br><span class="muted">${it.ts || ""} · ${it.resolution || ""}</span></div></div>`
        )
        .join("");
    } catch (e) {
      showBanner("加载画廊失败：" + e.message);
    }
  }
  $("btnRefreshGallery").addEventListener("click", loadGallery);
  $("btnClearGallery").addEventListener("click", async () => {
    await api("/api/gallery/delete", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ all: true }),
    });
    loadGallery();
  });

  // ---------------- Tasks & Logs ----------------
  async function loadTasks() {
    try {
      const d = await api("/api/tasks/status");
      const box = $("tasksBox");
      const rows = [...(d.active || []), ...(d.recent || [])];
      if (!rows.length) {
        box.innerHTML = '<div class="muted">暂无任务</div>';
        return;
      }
      box.innerHTML = rows
        .map(
          (t) =>
            `<div class="task-row"><b>[${t.source}]</b> ${t.tid} · ${t.stage || (t.done ? "完成" : "运行中")} (${Math.round(t.pct || 0)}%)${t.error ? ` · <span style="color:var(--danger)">${t.error}</span>` : ""}</div>`
        )
        .join("");
    } catch (_e) {}
  }

  async function loadLogs() {
    try {
      const d = await api("/api/logs?lines=150&dedup=1");
      $("logBox").textContent = (d.lines || []).join("\n") || "(暂无日志)";
    } catch (_e) {}
  }

  $("btnRefreshTasks").addEventListener("click", loadTasks);
  $("btnClearRecentTasks").addEventListener("click", async () => {
    await api("/api/tasks/recent/clear", { method: "POST" });
    loadTasks();
  });
  $("btnRefreshLogs").addEventListener("click", loadLogs);
  $("btnClearLogs").addEventListener("click", async () => {
    await api("/api/logs/clear", { method: "POST" });
    loadLogs();
  });

  // ---------------- Settings ----------------
  $("btnToggleLowmem").addEventListener("click", async () => {
    await api("/api/set_lowmem", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ on: !state.lowmem }),
    });
    refreshStatus();
  });
  $("btnStartComfy").addEventListener("click", async () => {
    const d = await api("/api/comfy/start", { method: "POST" });
    showBanner("ComfyUI 启动结果：" + d.state);
    refreshStatus();
  });
  $("btnStopComfy").addEventListener("click", async () => {
    await api("/api/comfy/stop", { method: "POST" });
    refreshStatus();
  });
  $("btnUnloadLlm").addEventListener("click", async () => {
    await api("/api/llm/unload", { method: "POST" });
    refreshStatus();
  });

  // Boot
  refreshStatus();
  loadDropdowns();
})();
