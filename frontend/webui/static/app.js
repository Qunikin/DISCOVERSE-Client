"use strict";

/* ---------------- 工具 ---------------- */
const $ = (id) => document.getElementById(id);

const ui = {
  ws: null,
  agentEnabled: false,   // 初始 false, /api/health 刷新
  logCount: 0,
};

/* ---------------- WebSocket ---------------- */
function connect() {
  const proto = location.protocol === "https:" ? "wss" : "ws";
  const ws = new WebSocket(`${proto}://${location.host}/ws`);
  // 关键: 浏览器默认以 Blob 接收二进制帧, 必须显式声明为 ArrayBuffer
  ws.binaryType = "arraybuffer";
  ui.ws = ws;

  ws.onopen = () => {
    setConn(true);
    setCamState("wait");   // 已连接 → 橙色 (等待首帧)
    $("cam-wait").classList.remove("hidden");   // 重连后重新显示 DISCOVERSE
  };
  ws.onmessage = (ev) => {
    if (ev.data instanceof ArrayBuffer) { handleFrame(ev.data); return; }
    if (typeof Blob !== "undefined" && ev.data instanceof Blob) {
      ev.data.arrayBuffer().then(handleFrame).catch(() => { /* ignore */ });
      return;
    }
    try { handleEvent(JSON.parse(ev.data)); } catch (e) { /* ignore */ }
  };
  ws.onclose = () => {
    setConn(false);
    setCamState("off");   // 断线 → 红色 (不可用)
    setTimeout(connect, 2000);
  };
  ws.onerror = () => ws.close();
}

function send(type, payload) {
  if (ui.ws && ui.ws.readyState === WebSocket.OPEN) {
    ui.ws.send(JSON.stringify({ type, payload: payload || {} }));
  }
}

/* ---------------- 帧 (通道字节 + JPEG) ---------------- */
const FRAME_IMGS = { 0x00: "vid-head", 0x01: "vid-left", 0x02: "vid-right" };

function handleFrame(buf) {
  // ArrayBuffer 无数字索引, 必须转 Uint8Array 才能取首字节 (通道号)
  const arr = new Uint8Array(buf);
  const imgId = FRAME_IMGS[arr[0]];
  if (!imgId) return;
  const blob = new Blob([arr.slice(1)], { type: "image/jpeg" });
  $(imgId).src = URL.createObjectURL(blob);
  if (imgId === "vid-head") {
    setCamState("running");      // 首帧到达 → 蓝 (运行中)
    $("cam-wait").classList.add("hidden");   // 隐藏 DISCOVERSE
  }
}

/* ---------------- Head Camera 状态圆点 ---------------- */
// 红=不可用 (断线)  橙=等待中 (已连接未收帧)  蓝=运行中 (画面流动)
const CAM_STATE = {
  off:     { cls: "dot off",     title: "不可用" },
  wait:    { cls: "dot wait",    title: "等待中" },
  running: { cls: "dot running", title: "运行中" },
};

function setCamState(state) {
  const s = CAM_STATE[state] || CAM_STATE.off;
  const dot = $("cam-dot");
  dot.className = s.cls;
  dot.title = s.title;
}

/* ---------------- 事件 ---------------- */
function handleEvent(ev) {
  switch (ev.type) {
    case "state":   applyState(ev.payload || {}); break;
    case "log":     appendLog(ev.payload && ev.payload.line); break;
    case "ack":     handleAck(ev.payload || {}); break;
  }
}

function applyState(s) {
  ui.agentEnabled = !!s.agent_enabled;
  const dot = $("agent-dot");
  if (s.agent_enabled) {
    const running = s.agent_state === "running";
    dot.className = running ? "dot running" : "dot idle";
    dot.title = running ? "运行中" : "空闲";
    $("agent-input").disabled = running;
    $("agent-input").placeholder = "等待任务指令输入。。。";
    $("btn-submit").disabled = running;
    $("btn-interrupt").disabled = !running;
  } else {
    dot.className = "dot off";
    dot.title = "不可用";
    $("agent-input").disabled = true;
    $("agent-input").placeholder = "agent 不可用";
    $("btn-submit").disabled = true;
    $("btn-interrupt").disabled = true;
  }
}

function handleAck(p) {
  if (p.ok === false && p.message) appendLog("[webui] " + p.message);
  else if (p.ok && p.message) appendLog("[webui] " + p.message);
}

/* ---------------- 日志 ---------------- */
const MAX_LOG_LINES = 500;

function appendLog(line) {
  if (!line) return;
  const pane = $("log-pane");
  pane.textContent += line + "\n";
  ui.logCount++;
  // 截断: 保留最后 MAX_LOG_LINES 行
  while (ui.logCount > MAX_LOG_LINES) {
    const idx = pane.textContent.indexOf("\n");
    if (idx < 0) break;
    pane.textContent = pane.textContent.slice(idx + 1);
    ui.logCount--;
  }
  pane.scrollTop = pane.scrollHeight;
}

/* ---------------- 连接状态 ---------------- */
function setConn(online) {
  const pill = $("conn-pill");
  pill.textContent = online ? "已连接" : "连接断开,重连中…";
  pill.className = online ? "pill conn online" : "pill conn";
}

/* ---------------- 操作 ---------------- */
$("btn-submit").addEventListener("click", () => {
  const line = $("agent-input").value.trim();
  if (!line) return;
  appendLog("[webui] 提交: " + line);
  send("agent_submit", { line });
  $("agent-input").value = "";
});

$("agent-input").addEventListener("keydown", (ev) => {
  if (ev.key === "Enter" && (ev.ctrlKey || ev.metaKey)) {
    ev.preventDefault();
    $("btn-submit").click();
  }
});

$("btn-interrupt").addEventListener("click", () => {
  appendLog("[webui] 发送中断请求");
  send("agent_interrupt", {});
});

$("btn-clear-log").addEventListener("click", () => {
  $("log-pane").textContent = "";
  ui.logCount = 0;
});

/* ---------------- 项目说明 (README markdown 渲染) ---------------- */
function escHtml(s) {
  return s.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;")
          .replace(/"/g, "&quot;");
}

/* 轻量 markdown → HTML (离线环境无 CDN, 覆盖 README 常用语法) */
function mdToHtml(src) {
  const lines = src.replace(/\r\n/g, "\n").split("\n");
  const out = [];
  let i = 0;
  let inCode = false, codeBuf = [];
  while (i < lines.length) {
    const ln = lines[i];
    // 代码块
    if (/^\s*```/.test(ln)) {
      if (inCode) {
        out.push("<pre><code>" + escHtml(codeBuf.join("\n")) + "</code></pre>");
        codeBuf = [];
      }
      inCode = !inCode;
      i++;
      continue;
    }
    if (inCode) { codeBuf.push(ln); i++; continue; }
    // 标题
    const h = ln.match(/^(#{1,4})\s+(.*)$/);
    if (h) {
      const level = h[1].length;
      out.push(`<h${level}>${inlineMd(h[2])}</h${level}>`);
      i++;
      continue;
    }
    // 分隔线
    if (/^\s*(---|\*\*\*)\s*$/.test(ln)) { out.push("<hr>"); i++; continue; }
    // 列表
    if (/^\s*[-*]\s+/.test(ln)) {
      const items = [];
      while (i < lines.length && /^\s*[-*]\s+/.test(lines[i])) {
        items.push("<li>" + inlineMd(lines[i].replace(/^\s*[-*]\s+/, "")) + "</li>");
        i++;
      }
      out.push("<ul>" + items.join("") + "</ul>");
      continue;
    }
    if (/^\s*\d+\.\s+/.test(ln)) {
      const items = [];
      while (i < lines.length && /^\s*\d+\.\s+/.test(lines[i])) {
        items.push("<li>" + inlineMd(lines[i].replace(/^\s*\d+\.\s+/, "")) + "</li>");
        i++;
      }
      out.push("<ol>" + items.join("") + "</ol>");
      continue;
    }
    // 引用
    if (/^\s*>\s?/.test(ln)) {
      const quotes = [];
      while (i < lines.length && /^\s*>\s?/.test(lines[i])) {
        quotes.push(inlineMd(lines[i].replace(/^\s*>\s?/, "")));
        i++;
      }
      out.push("<blockquote>" + quotes.join("<br>") + "</blockquote>");
      continue;
    }
    // 表格 (表头 --- 行之后的数据行)
    if (/\|/.test(ln) && i + 1 < lines.length && /^\s*\|?[\s:|-]+\|?\s*$/.test(lines[i + 1]) && lines[i + 1].includes("-")) {
      const head = ln.split("|").map(s => s.trim()).filter(Boolean);
      i += 2;
      const rows = [];
      while (i < lines.length && /\|/.test(lines[i]) && lines[i].trim()) {
        const cells = lines[i].split("|").map(s => s.trim()).filter(Boolean);
        rows.push("<tr>" + cells.map(c => "<td>" + inlineMd(c) + "</td>").join("") + "</tr>");
        i++;
      }
      out.push("<table><thead><tr>" + head.map(h => "<th>" + inlineMd(h) + "</th>").join("") +
               "</tr></thead><tbody>" + rows.join("") + "</tbody></table>");
      continue;
    }
    // 空行
    if (!ln.trim()) { i++; continue; }
    out.push("<p>" + inlineMd(ln) + "</p>");
    i++;
  }
  if (inCode) out.push("<pre><code>" + escHtml(codeBuf.join("\n")) + "</code></pre>");
  return out.join("\n");
}

/* 行内语法: 代码 / 粗体 / 链接 */
function inlineMd(s) {
  const esc = escHtml(s);
  return esc
    .replace(/`([^`]+)`/g, "<code>$1</code>")
    .replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>")
    .replace(/\[([^\]]+)\]\((https?:[^)\s]+)\)/g,
             '<a href="$2" target="_blank" rel="noopener">$1</a>');
}

function openReadme() {
  openDoc("readme", "/api/readme");
}
$("btn-readme").addEventListener("click", openReadme);
$("btn-close-readme").addEventListener("click", () => {
  $("readme-overlay").classList.add("hidden");
});
$("readme-overlay").addEventListener("click", (ev) => {
  if (ev.target === $("readme-overlay")) {
    $("readme-overlay").classList.add("hidden");
  }
});

/* ---------------- 文档弹层 (项目说明 / 任务指令说明) ---------------- */
function openDoc(id, url) {
  const overlay = $(id + "-overlay"), pane = $(id + "-pane");
  overlay.classList.remove("hidden");
  pane.textContent = "加载中…";
  fetch(url).then((r) => r.json()).then((d) => {
    if (d && d.ok) {
      pane.innerHTML = mdToHtml(d.text);
    } else {
      pane.textContent = "加载失败: " + ((d && d.message) || "未知错误");
    }
  }).catch(() => { pane.textContent = "加载失败: 网络错误"; });
}

/* ---------------- 任务指令说明 (Agent 标题点击) ---------------- */
function openGuide() {
  $("agent-tip").classList.add("hidden");   // 打开后隐藏冒泡
  openDoc("guide", "/api/task_guide");
}
$("agent-title").addEventListener("click", openGuide);
$("btn-close-guide").addEventListener("click", () => {
  $("guide-overlay").classList.add("hidden");
});
$("guide-overlay").addEventListener("click", (ev) => {
  if (ev.target === $("guide-overlay")) {
    $("guide-overlay").classList.add("hidden");
  }
});

/* ---------------- 启动 ---------------- */
// 首次打开: 冒泡提示点击查看指令说明 (0.5s 后出现, 4s 后或点击后消失)
setTimeout(() => $("agent-tip").classList.remove("hidden"), 500);
setTimeout(() => $("agent-tip").classList.add("hidden"), 4000);
fetch("/api/health").then((r) => r.json()).then((s) => {
  if (s && typeof s.agent_enabled !== "undefined") applyState(s);
}).catch(() => { /* 等 ws 连接后的 state 事件 */ });

connect();
