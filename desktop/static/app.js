"use strict";

const $ = id => document.getElementById(id);
const key = location.hash.slice(1) || sessionStorage.getItem("nedo-key");
if (key) sessionStorage.setItem("nedo-key", key);
if (location.hash) history.replaceState(null, "", "/");
const simulation = $("simulation-form");
const training = $("training-form");
const names = {
  sphere: "旋转球上的五层布", "two-layers": "双层服装上楼", basketball: "篮球",
  breakdancing: "街舞", jump: "跳跃", ballet: "芭蕾", franka: "机械臂叠衣",
  rumba: "伦巴裁片缝合", kick: "多层裙装高抬腿", twist: "扭转布片",
  "squishy-ball": "软球落地", "teapot-random": "茶壶 · 随机初态",
  "teapot-flat": "茶壶 · 压平初态", "beam-mass-ratio": "梁 · 质量比",
  "beam-stiffness-ratio": "梁 · 刚度比"
};
const phases = {running: "运行中", complete: "已完成", failed: "失败", cancelled: "已停止", interrupted: "已中断"};
const jobs = {simulate: "仿真", train: "训练", render: "导出视频", prepare: "准备数据",
  import: "导入资源", inspect: "检查训练数据", unknown: "后台任务"};
let tab = "simulate";
let selected;
let active;
let info;
let selectionSignature;
let logJob;
let exiting = false;
let previewJob = null;
let timeline;
let timelineRequest;
let updateId = 0;
let historySignature;
let historyLimit = 30;
let saving = Promise.resolve();

async function api(route, body) {
  const response = await fetch(route, {
    method: body === undefined ? "GET" : "POST",
    headers: {"X-NeDO-Token": key || "", "Content-Type": "application/json"},
    body: body === undefined ? undefined : JSON.stringify(body)
  });
  const data = await response.json();
  if (!response.ok) throw Error(data.error || response.statusText);
  return data;
}

function onWork(fn) {
  return async () => {
    try { await fn(); }
    catch (error) { $("message").textContent = error.message; }
  };
}

function file(job, name) {
  return `/files/${job.id}/${encodeURIComponent(name)}?key=${encodeURIComponent(key)}`;
}

function addAction(label, fn) {
  const button = document.createElement("button");
  button.type = "button";
  button.textContent = label;
  button.onclick = onWork(fn);
  $("job-actions").append(button);
}

function showTab(name) {
  tab = name;
  if (tab !== "history" && info) {
    const types = tab === "train" ? ["train", "prepare", "import", "inspect"] : ["simulate", "render"];
    selected = info.jobs.find(job => types.includes(job.request.kind))?.id;
    showResult(info.jobs.find(job => job.id === selected));
  }
  for (const button of document.querySelectorAll("[data-tab]")) {
    const current = button.dataset.tab === name;
    button.setAttribute("aria-pressed", current);
    $(button.dataset.tab).hidden = !current;
  }
  refreshControls();
}

function refreshControls() {
  $("run").hidden = tab === "history";
  $("run").disabled = Boolean(active) || !info;
  $("run").textContent = tab === "train" ? "开始训练 / 续训" : "开始仿真";
  $("prepare").hidden = tab !== "train";
  $("prepare").disabled = Boolean(active) || !info;
  $("inspect").disabled = Boolean(active) || !info;
  for (const button of document.querySelectorAll(".archive")) button.disabled = Boolean(active) || !info;
  $("stop").hidden = !active;
  $("stop").disabled = Boolean(active?.stopping);
  $("stop").textContent = active?.request.kind === "train" ? "保存并停止" : "取消";
  const progress = $("progress");
  progress.max = active?.total || 1;
  progress.value = active?.current || 0;
  $("progress-text").textContent = active?.stopping ? "已请求停止，等待当前步骤结束…" : active ?
    `${jobs[active.request.kind]} · ${active.phase || "运行中"}${active.total ? ` · ${active.current || 0} / ${active.total}` : ""}` :
    (info ? `就绪 · ${info.output}` : "正在连接工作台…");
}

function describe(job) {
  const scene = job.request.options.config && job.request.kind === "simulate" ?
    job.request.options.config.split(/[\\/]/).pop() : job.request.options.preset;
  return `${jobs[job.request.kind]}${scene ? " · " + (names[scene] || scene) : ""} · ${phases[job.state]}`;
}

function showInventory(inventory) {
  const list = $("inventory");
  list.replaceChildren();
  list.hidden = !inventory;
  if (!inventory) return;
  const missing = inventory.garment_missing;
  const rows = [
    ["HOOD 源档", inventory.hood_source_found ? "已找到" : inventory.hood_source],
    ["服装缓存", (inventory.garment_total - missing.length) + " / " + inventory.garment_total +
      (missing.length ? " · 缺少 " + missing.join("、") : "")],
    ["VTO 动作", "源文件 " + inventory.vto_sources + " · 缓存 " + inventory.motions],
    ["SMPL", Object.keys(inventory.smpl_models).join("、") || "未找到 " + inventory.smpl_root],
    ["训练设置", "目标 " + inventory.target_steps + " 步 · 每 " + inventory.save_every + " 步保存"],
  ];
  for (const garment of inventory.ccraft) rows.push([garment.name, garment.status]);
  for (const [label, value] of rows) {
    const term = document.createElement("dt");
    const detail = document.createElement("dd");
    term.textContent = label;
    detail.textContent = value;
    list.append(term, detail);
  }
}

function showFrame(index, loadImage) {
  if (!timeline) return;
  const slider = $("frame-index");
  slider.value = index;
  $("previous-frame").disabled = index === 0;
  $("next-frame").disabled = index >= timeline.steps.length - 1;
  $("frame-time").textContent = (index + 1) + " / " + timeline.steps.length + " · 第 " +
    timeline.steps[index] + " 步 · " + timeline.times[index].toFixed(3) + " 秒";
  if (loadImage) {
    const img = $("preview");
    img.src = "/api/rollout/" + previewJob + "/" + index + "?key=" + encodeURIComponent(key);
    img.hidden = false;
  }
}

async function loadTimeline() {
  if (!previewJob || timeline) return;
  if (timelineRequest) return timelineRequest;
  const id = previewJob;
  const request = api("/api/rollout/" + id).then(result => {
    if (id !== previewJob) return;
    timeline = result;
    $("frame-index").max = Math.max(0, timeline.steps.length - 1);
    $("frame-index").disabled = timeline.steps.length === 0;
    if (timeline.steps.length) showFrame(timeline.steps.length - 1, $("preview").hidden);
  });
  timelineRequest = request;
  try {
    await request;
  } finally {
    if (timelineRequest === request) timelineRequest = null;
  }
}

function showResult(job) {
  const signature = JSON.stringify([job, Boolean(active), tab]);
  if (selectionSignature === signature) return;
  selectionSignature = signature;
  if (logJob !== job?.id) {
    $("log").textContent = "";
    logJob = job?.id;
  }
  $("job-actions").replaceChildren();
  $("files").replaceChildren();
  $("metrics").replaceChildren();
  showInventory(job?.inventory);
  $("logs").hidden = !job;
  $("export-settings").hidden = !job?.can_render;
  const video = $("video");
  const videoUrl = job?.files.includes("rollout.mp4") ? file(job, "rollout.mp4") : "";
  if (videoUrl && video.getAttribute("src") !== videoUrl) video.setAttribute("src", videoUrl);
  if (!videoUrl && video.hasAttribute("src")) {
    video.removeAttribute("src");
    video.load();
  }
  video.hidden = !videoUrl;
  const id = job?.can_render ? job.id : null;
  $("timeline").hidden = !id;
  if (previewJob !== id || !id) {
    previewJob = id;
    timeline = null;
    timelineRequest = null;
    $("frame-index").disabled = true;
    $("previous-frame").disabled = $("next-frame").disabled = true;
    $("frame-time").textContent = "";
    $("timeline").open = false;
  }
  if (!timeline || !id) {
    const previewUrl = !videoUrl && job?.files.includes("preview.png") ? file(job, "preview.png") : "";
    if (previewUrl) $("preview").setAttribute("src", previewUrl);
    else $("preview").removeAttribute("src");
    $("preview").hidden = !previewUrl;
  }
  if (!job) {
    $("message").textContent = tab === "train" ? "准备数据后即可开始训练。" : "运行仿真或在历史中选择任务。";
    return;
  }
  $("message").textContent = describe(job) + (job.message ? " · " + job.message : "");
  if (job.checkpoint_warning) $("message").textContent += " · " + job.checkpoint_warning;
  if (job.files.includes("rollout.npz") && !job.can_render) {
    $("message").textContent += " · 缺少 plan.yaml，仍可下载轨迹。恢复该文件后即可逐帧预览和导出视频。";
  }
  const summary = {...job.summary, ...job.metrics};
  const savedStretch = job.summary?.saved_frame_stretch;
  const savedIssue = savedStretch?.first_excessive_frame;
  const checkpointIssue = job.summary?.first_excessive_stretch_step;
  const peakStretch = savedStretch?.peak_fraction ?? job.summary?.max_bad_edge_fraction;
  if (Number.isInteger(savedIssue)) {
    $("message").textContent += " · " + savedStretch.excessive_frames + " 个保存帧有明显拉伸，最早在第 " +
      savedStretch.first_excessive_step + " 步。";
  } else if (Number.isInteger(checkpointIssue)) {
    $("message").textContent += " · 第 " + job.summary.first_excessive_stretch_step +
      " 步的检查指标检测到明显拉伸。";
  }
  const values = [
    ["步数", job.total ? `${job.current || 0} / ${job.total}` : summary.steps],
    ["损失", summary.loss], ["接受样本", summary.accepted], ["重置", summary.resets],
    ["学习率", summary.learning_rate], ["接触比例", summary.contact_scale], ["耗时（秒）", summary.seconds],
    [savedStretch ? "保存帧的拉伸峰值" : "检查步的拉伸峰值",
      peakStretch == null ? null : (100 * peakStretch).toFixed(1) + "% 的边超过原长 4 倍"]
  ];
  for (const [label, value] of values) {
    if (value === undefined || value === null) continue;
    const term = document.createElement("dt");
    const detail = document.createElement("dd");
    term.textContent = label;
    detail.textContent = String(value);
    $("metrics").append(term, detail);
  }
  addAction("打开任务目录", () => api("/api/open", {id: job.id}));
  if (id && Number.isInteger(savedIssue)) {
    addAction("查看最早拉伸帧", async () => {
      await loadTimeline();
      if (previewJob !== id || !timeline || savedIssue >= timeline.steps.length) return;
      $("timeline").open = true;
      showFrame(savedIssue, true);
    });
  }
  if (job.can_render && !active) {
    addAction("导出 MP4", () => {
      const width = Number($("export-width").value);
      const height = Number($("export-height").value);
      if (($("export-width").value || $("export-height").value) &&
          (!(width > 0 && height > 0) || width % 2 || height % 2)) {
        throw Error("自定义视频宽高必须同时填写正偶数。");
      }
      return submit("render", {source: job.id, render: width ? {resolution: [width, height]} : {}});
    });
  }
  if (job.request.kind === "prepare" && job.config_path) {
    addAction("使用已准备数据", async () => {
      training.reset();
      training.elements.config.value = job.config_path;
      refreshTrainingHints();
      $("training-advanced").open = true;
      showTab("train");
      await saveForm(training);
    });
  }
  if (job.checkpoint) {
    addAction("从此断点续训", async () => {
      training.reset();
      training.elements.resume.value = job.checkpoint;
      training.elements.config.value = job.config_path;
      training.elements.steps.value = "";
      refreshTrainingHints();
      $("training-advanced").open = true;
      showTab("train");
      training.elements.steps.focus();
      const step = job.checkpoint_step ?? (!job.checkpoint_warning && ["complete", "cancelled"].includes(job.state) ? job.current : null);
      $("message").textContent = Number.isInteger(step)
        ? "已选择断点，请输入大于 " + step + " 的目标总步数。"
        : "已选择断点，请输入大于断点实际步数的目标总步数。";
      await saveForm(training);
    });
  }
  if (job.weights) {
    addAction("使用此权重试跑", async () => {
      simulation.elements.weights.value = job.weights;
      showTab("simulate");
      await saveForm(simulation);
    });
  }
  for (const name of job.files) {
    const link = document.createElement("a");
    link.textContent = name;
    link.href = file(job, name);
    link.download = name;
    $("files").append(link);
  }
}

function refreshTrainingHints() {
  for (const [name, fallback] of Object.entries({steps: 500000, save_every: 10000, batch_size: 8, pool_size: 12, log_every: 100})) {
    training.elements[name].placeholder = training.elements.config.value.trim() ? "沿用训练 YAML" : String(fallback);
  }
}

function saveForm(form) {
  if (form === training) refreshTrainingHints();
  const values = Object.fromEntries(new FormData(form));
  if (form === simulation) values.preset = $("scenes").value;
  delete values.trusted_sources;
  saving = saving.catch(() => {}).then(() => api("/api/preferences", {form: form.id, values}));
  return saving;
}

function showUpdates(state) {
  $("release").hidden = !state;
  if (!state || exiting) return;
  $("version").textContent = "v" + state.version;
  $("auto-update").checked = state.auto;
  $("check-update").disabled = state.busy;
  $("update-message").textContent = state.message || (state.auto ? "更新将在下次启动时安装" : "已关闭自动更新");
}

$("check-update").onclick = onWork(async () => {
  showUpdates(await api("/api/updates", {}));
});
$("auto-update").onchange = onWork(async () => {
  showUpdates(await api("/api/updates", {auto: $("auto-update").checked}));
});

async function update() {
  const request = ++updateId;
  const next = await api(historyLimit === 30 ? "/api/info" : "/api/info?limit=" + historyLimit);
  if (request !== updateId || exiting) return;
  showUpdates(next.updates);
  if (!info) {
    for (const scene of next.presets) $("scenes").add(new Option(names[scene] || scene, scene));
    $("scenes").value = "sphere";
    for (const weight of next.weights) $("weights").append(new Option(weight));
    simulation.elements.weights.value = next.weights[0] || "";
    for (const form of [simulation, training]) {
      const saved = next.preferences?.[form.id] || {};
      for (const [name, value] of Object.entries(saved)) {
        const field = form.elements.namedItem(name);
        if (!field || name === "trusted_sources" || typeof value !== "string") continue;
        if (field.tagName === "SELECT" && !Array.from(field.options).some(o => o.value === value)) continue;
        field.value = value;
      }
      if (form === training) refreshTrainingHints();
      if (form === simulation) refreshSceneMode();
      if (form === simulation && (saved.config || saved.asset_root || saved.solver_mode || saved.overrides)) {
        simulation.querySelector("details").open = true;
      }
      if (form === training && (saved.resume || saved.config || saved.training_mode ||
          saved.batch_size || saved.pool_size || saved.log_every)) $("training-advanced").open = true;
      form.addEventListener("change", onWork(() => saveForm(form)));
    }
  }
  info = next;
  active = info.jobs.find(job => job.state === "running");
  if (!selected && active && (tab === "history" || (
    tab === "train" ? ["train", "prepare", "import", "inspect"].includes(active.request.kind) :
      ["simulate", "render"].includes(active.request.kind)
  ))) selected = active.id;
  refreshControls();
  const list = $("jobs");
  $("more-jobs").hidden = !info.more_jobs;
  const signature = JSON.stringify(info.jobs.map(j => [j.id, describe(j)]));
  if (tab === "history" && historySignature !== signature) {
    historySignature = signature;
    const focused = list.contains(document.activeElement) ? document.activeElement.dataset.jobId : null;
    list.replaceChildren();
    for (const job of info.jobs) {
      const item = document.createElement("li");
      const button = document.createElement("button");
      button.type = "button";
      button.dataset.jobId = job.id;
      button.textContent = describe(job);
      button.onclick = () => {
        selected = job.id;
        showResult(info.jobs.find(item => item.id === selected));
        if ($("logs").open) onWork(update)();
      };
      item.append(button);
      list.append(item);
      if (focused === job.id) button.focus({preventScroll: true});
    }
  }
  const job = info.jobs.find(item => item.id === selected);
  showResult(job);
  if (job && $("logs").open && job.files.includes("work.log")) {
    const response = await fetch(file(job, "work.log"), {headers: {Range: "bytes=-16384"}});
    const content = response.ok ? await response.text() : "";
    if (selected === job.id && request === updateId) $("log").textContent = content;
  } else if (!job || !job.files.includes("work.log")) {
    $("log").textContent = "";
  }
}

function options(form) {
  if (!form.reportValidity()) throw Error("请填写必填设置。");
  const result = {};
  for (const [name, value] of new FormData(form)) {
    if (!value.trim()) continue;
    result[name] = form.elements[name].type === "number" ? Number(value) :
      name === "overrides" ? value.trim() : value.trim().replace(/^"(.*)"$/, "$1");
  }
  if (form === training) result.trusted_sources = training.elements.trusted_sources.checked;
  if (form === simulation) {
    // Preserve repeated keys until the shared scene parser checks them.
    result.overrides_json = result.overrides || "{}";
    result.disable_cuda_graph = result.solver_mode === "eager";
    delete result.overrides;
    delete result.solver_mode;
  }
  return result;
}

async function submit(kind, value) {
  const job = await api("/api/jobs", {kind, options: value});
  selected = job.id;
  await update();
}

function refreshSceneMode() {
  const custom = Boolean(simulation.elements.config.value.trim().replace(/^"(.*)"$/, "$1"));
  $("scenes").disabled = custom;
  $("use-preset").hidden = !custom;
}

for (const event of ["input", "change"]) simulation.elements.config.addEventListener(event, refreshSceneMode);
$("use-preset").onclick = onWork(async () => {
  simulation.elements.config.value = "";
  refreshSceneMode();
  $("scenes").focus();
  await saveForm(simulation);
});
$("logs").addEventListener("toggle", onWork(async () => {
  if ($("logs").open && !exiting) await update();
}));

for (const button of document.querySelectorAll("[data-tab]")) {
  button.onclick = onWork(async () => { showTab(button.dataset.tab); await update(); });
}
$("run").onclick = onWork(() => tab === "train" ? submit("train", options(training)) : submit("simulate", options(simulation)));
$("prepare").onclick = onWork(() => submit("prepare", options(training)));
$("inspect").onclick = onWork(() => submit("inspect", options(training)));
$("more-jobs").onclick = onWork(async () => {
  $("more-jobs").disabled = true;
  try {
    historyLimit += 30;
    await update();
  } finally {
    $("more-jobs").disabled = false;
  }
});
$("scene-check").onclick = onWork(async () => {
  const detail = await api("/api/scene", options(simulation));
  $("message").textContent = "已找到权重、场景配置和所需资产 · " + (detail.sequence || detail.config);
});
$("timeline").addEventListener("toggle", onWork(async () => {
  if ($("timeline").open) await loadTimeline();
}));
$("frame-index").oninput = () => showFrame(Number($("frame-index").value), false);
$("frame-index").onchange = () => showFrame(Number($("frame-index").value), true);
$("previous-frame").onclick = () => showFrame(Number($("frame-index").value) - 1, true);
$("next-frame").onclick = () => showFrame(Number($("frame-index").value) + 1, true);
$("stop").onclick = onWork(async () => {
  if (active) {
    await api("/api/stop", {id: active.id});
    await update();
  }
});
$("open-output").onclick = onWork(() => api("/api/open", {}));
$("exit").onclick = onWork(async () => {
  await saving.catch(() => {});
  await api("/api/exit", {});
  exiting = true;
  $("progress-text").textContent = "工作台已退出，可以关闭此页面。";
  for (const element of document.querySelectorAll("button, input, select, textarea")) element.disabled = true;
  $("stop").hidden = true;
  $("exit").disabled = true;
});
for (const button of document.querySelectorAll(".archive")) {
  button.onclick = onWork(async () => {
    const {path} = await api("/api/pick", {mode: "zip"});
    if (path) await submit("import", {category: button.dataset.category, archive: path});
  });
}
$("smoke").onclick = onWork(async () => {
  training.elements.resume.value = "";
  for (const [name, value] of Object.entries({steps: 4, save_every: 2, log_every: 1, batch_size: 1, pool_size: 2})) {
    training.elements[name].value = value;
  }
  $("training-advanced").open = true;
  await saveForm(training);
  $("message").textContent = "已填入 4 步短程参数并清空续训路径，将新建训练任务。";
});
for (const form of [simulation, training]) form.onsubmit = event => event.preventDefault();
for (const form of [simulation, training]) {
  const groups = {weights: ["weights", "resume"], yaml: ["config"],
    folder: ["asset_root", "hood_root", "ccraft_root", "vto_root", "smpl_root", "cache_root", "motion_root"]};
  for (const [mode, names] of Object.entries(groups)) {
    for (const name of names) {
      const input = form.elements[name];
      if (!input) continue;
      const wrapper = document.createElement("span");
      wrapper.className = "picker";
      const button = document.createElement("button");
      button.type = "button";
      button.textContent = "浏览";
      button.setAttribute("aria-label", "浏览" + input.parentNode.firstChild.textContent.trim());
      input.replaceWith(wrapper);
      wrapper.append(input, button);
      button.onclick = onWork(async () => {
        button.disabled = true;
        try {
          const {path} = await api("/api/pick", {mode});
          if (path) {
            input.value = path;
            input.dispatchEvent(new Event("change", {bubbles: true}));
          }
        } finally {
          button.disabled = false;
        }
      });
    }
  }
}

(async function poll() {
  if (exiting) return;
  await onWork(update)();
  setTimeout(poll, 1500);
})();
