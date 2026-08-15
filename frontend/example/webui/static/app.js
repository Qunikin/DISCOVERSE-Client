"use strict";

/* ---------------- 工具 ---------------- */
const $ = (id) => document.getElementById(id);
const CAP_META = {
  expert1:   { label: "专家模型1",  cls: "c1" },
  expert2:   { label: "专家模型2",  cls: "c2" },
  expert3:   { label: "专家模型3",  cls: "c3" },
  expert4:   { label: "专家模型5",  cls: "c4" },
  transport: { label: "专家模型4",  cls: "ct" },
};

const ui = {
  ws: null,
  auto: true,
  status: "idle",        // idle | running | paused
  plan: [],
  current: -1,
  retry: 0,
};

/* ---------------- WebSocket ---------------- */
function connect() {
  const proto = location.protocol === "https:" ? "wss" : "ws";
  const ws = new WebSocket(`${proto}://${location.host}/ws`);
  // 关键: 浏览器默认以 Blob 接收二进制帧, 必须显式声明为 ArrayBuffer,
  // 否则 onmessage 里 instanceof ArrayBuffer 永远不成立, 画面黑屏。
  ws.binaryType = "arraybuffer";
  ui.ws = ws;

  ws.onopen = () => {
    setConn("已连接", true);
  };
  ws.onmessage = (ev) => {
    if (ev.data instanceof ArrayBuffer) {
      handleFrame(ev.data);
      return;
    }
    if (typeof Blob !== "undefined" && ev.data instanceof Blob) {
      ev.data.arrayBuffer().then(handleFrame).catch(() => { /* ignore */ });
      return;
    }
    try {
      handleEvent(JSON.parse(ev.data));
    } catch (e) { /* ignore */ }
  };
  ws.onclose = () => {
    setConn("连接断开,重连中…", false);
    setTimeout(connect, 2000);
  };
  ws.onerror = () => ws.close();
}

function send(type, payload) {
  if (ui.ws && ui.ws.readyState === WebSocket.OPEN) {
    ui.ws.send(JSON.stringify({ type, payload: payload || {} }));
  }
}

/* ---------------- 事件处理 ---------------- */
function handleEvent(ev) {
  const p = ev.payload || {};
  switch (ev.type) {
    case "state":        applyState(p); break;
    case "plan_update":  renderPlan(p.plan); break;
    case "subtask_start":
      ui.current = p.index; ui.retry = p.retry || 0;
      updateCard(p.index, { cls: "run", statusText: "执行中", note: "" });
      setCurrent(p.index);
      break;
    case "subtask_end": {
      let cls, statusText;
      if (p.skipped)          { cls = "skip"; statusText = "已跳过"; }
      else if (p.interrupted) { cls = "stop"; statusText = "已中断"; }
      else if (p.status === "已完成" && String(p.result).includes("成功")) {
        cls = "ok"; statusText = "成功";
      } else if (p.status === "已完成") {
        cls = "fail"; statusText = "失败";
      } else {
        cls = "fail"; statusText = "失败" + (p.retry ? `(重试${p.retry})` : "");
      }
      updateCard(p.index, {
        cls, statusText,
        note: String(p.result || "").slice(0, 120),
      });
      break;
    }
    case "paused":
      if (!ui.auto) showPausedCtl(true);
      break;
    case "log":        appendLog(p.line); break;
    case "error":      appendLog("[错误] " + p.message); break;
    case "run_finished": {
      setStatus("idle", "空闲");
      ui.current = -1;
      showPausedCtl(false);
      if (p.status === "stopped") appendLog("[ui] 运行已停止");
      else if (p.status === "error") appendLog("[ui] 运行异常结束");
      else appendLog("[ui] 运行结束");
      refreshDiag();
      break;
    }
    case "ack":
      if (p.ok === false && p.message) appendLog("[ui] " + p.message);
      break;
  }
}

function applyState(s) {
  ui.status = s.status;
  ui.auto = !!s.auto;
  $("auto-toggle").checked = ui.auto;
  const map = { idle: ["空闲", "idle"], running: ["执行中", "run"], paused: ["等待操作", "paused"] };
  const [txt, cls] = map[s.status] || map.idle;
  setStatus(cls, txt);
  $("btn-submit").disabled = s.status !== "idle";
  $("btn-stop").disabled = s.status === "idle";
  showPausedCtl(s.status === "paused" && !ui.auto);
  if (s.current != null && s.current.index !== ui.current) {
    ui.current = s.current.index;
    setCurrent(ui.current);
  }
}

function setStatus(cls, text) {
  const pill = $("status-pill");
  pill.className = "pill " + cls;
  pill.textContent = text;
}

function setConn(text, ok) {
  const pill = $("conn-pill");
  pill.className = "pill conn " + (ok ? "ok" : "err");
  pill.textContent = text;
}

/* ---------------- 计划面板 ---------------- */
function renderPlan(plan) {
  ui.plan = plan || [];
  const list = $("plan-list");
  list.innerHTML = "";
  ui.plan.forEach((it, i) => {
    const li = document.createElement("li");
    li.className = "plan-item";
    li.id = `plan-${i}`;
    const meta = CAP_META[it.capability] || { label: it.capability || "?", cls: "c0" };
    li.innerHTML = `
      <div class="pi-head">
        <span class="pi-idx">${i + 1}</span>
        <span class="badge ${meta.cls}">${meta.label}</span>
        ${it.auto ? '<span class="badge auto">自动</span>' : ""}
        ${it.invalid ? '<span class="badge bad">不可执行</span>' : ""}
        <span class="pi-status wait">等待</span>
      </div>
      <div class="pi-raw">${escapeHtml(it.raw)}</div>
      <div class="pi-en muted">${escapeHtml(it.english || "")}</div>
      <div class="pi-note"></div>`;
    list.appendChild(li);
  });
  $("plan-progress").textContent = plan.length ? `共 ${plan.length} 步` : "";
}

function updateCard(index, { cls, statusText, note }) {
  const li = $("plan-" + index);
  if (!li) return;
  const st = li.querySelector(".pi-status");
  if (st) { st.className = "pi-status " + cls; st.textContent = statusText; }
  const nd = li.querySelector(".pi-note");
  if (nd) nd.textContent = note || "";
}

function setCurrent(index) {
  document.querySelectorAll(".plan-item").forEach((li) => li.classList.remove("current"));
  const li = $("plan-" + index);
  if (li) li.classList.add("current");
}

function showPausedCtl(show) {
  $("paused-ctl").classList.toggle("hidden", !show);
}

/* ---------------- 视频帧 ---------------- */
let agentUrl = null, sideUrl = null;
function handleFrame(buf) {
  const arr = new Uint8Array(buf);
  const ch = arr[0];
  const jpeg = arr.slice(1);
  const blob = new Blob([jpeg], { type: "image/jpeg" });
  const url = URL.createObjectURL(blob);
  if (ch === 0x00) {
    if (agentUrl) URL.revokeObjectURL(agentUrl);
    agentUrl = url;
    $("vid-agent").src = url;
  } else if (ch === 0x02) {
    if (sideUrl) URL.revokeObjectURL(sideUrl);
    sideUrl = url;
    $("vid-side").src = url;
  }
  // 0x01 (wristview) 已按需求移除, 直接忽略
}

/* ---------------- 日志 ---------------- */
const MAX_LOG = 800;
function appendLog(line) {
  const pane = $("log-pane");
  pane.textContent += line + "\n";
  const lines = pane.textContent.split("\n");
  if (lines.length > MAX_LOG) {
    pane.textContent = lines.slice(-MAX_LOG).join("\n");
  }
  pane.scrollTop = pane.scrollHeight;
}

/* ---------------- 诊断面板 ---------------- */
async function refreshDiag() {
  const pane = $("diag-pane");
  try {
    const r = await fetch("/api/diag?limit=5");
    const data = await r.json();
    const runs = data.runs || [];
    if (!runs.length) { pane.innerHTML = '<div class="muted small">暂无诊断记录</div>'; return; }
    pane.innerHTML = "";
    for (let i = 0; i < runs.length; i++) {
      const run = runs[i];
      const s = run.summary || {};
      const card = document.createElement("div");
      card.className = "diag-card";
      const ok = s.success == null ? "—" : (s.success ? "成功" : "失败");
      card.innerHTML = `
        <div class="diag-head">
          <b>${escapeHtml(run.name)}</b>
          <span class="pi-status ${s.success ? "ok" : "fail"}">${ok}</span>
        </div>
        <div class="muted small">
          步数: ${s.steps ?? "—"} / ${s.max_steps ?? "—"} ·
          掉落: ${s.drop_detected ? `检测@${s.drop_step}` : "无"}
        </div>`;
      pane.appendChild(card);
      if (i === 0) loadThumbs(run.name, card);
    }
  } catch (e) { /* ignore */ }
}

async function loadThumbs(name, hostEl) {
  try {
    const r = await fetch(`/api/diag/${encodeURIComponent(name)}/frames?limit=6`);
    const data = await r.json();
    const frames = data.frames || [];
    if (!frames.length) return;
    const wrap = document.createElement("div");
    wrap.className = "thumbs";
    frames.forEach((f) => {
      const img = document.createElement("img");
      img.loading = "lazy";
      img.src = `/api/diag/${encodeURIComponent(name)}/frames/${encodeURIComponent(f)}`;
      wrap.appendChild(img);
    });
    hostEl.appendChild(wrap);
  } catch (e) { /* ignore */ }
}

function escapeHtml(s) {
  return String(s ?? "").replace(/[&<>"']/g, (c) => ({
    "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;",
  }[c]));
}

/* ---------------- 按钮绑定 ---------------- */
$("btn-submit").addEventListener("click", () => {
  const text = $("task-input").value.trim();
  if (!text) { appendLog("[ui] 请输入任务内容"); return; }
  send("submit", { text });
});
$("btn-stop").addEventListener("click", () => send("stop"));
$("btn-execute").addEventListener("click", () => { showPausedCtl(false); send("execute"); });
$("btn-skip").addEventListener("click", () => { showPausedCtl(false); send("skip"); });
$("btn-clear-log").addEventListener("click", () => { $("log-pane").textContent = ""; });
$("auto-toggle").addEventListener("change", (e) => {
  send("auto", { enabled: e.target.checked });
});

$("task-input").addEventListener("keydown", (e) => {
  if (e.key === "Enter" && (e.ctrlKey || e.metaKey)) $("btn-submit").click();
});

connect();
