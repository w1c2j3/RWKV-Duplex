"use strict";

const $ = id => document.getElementById(id);
const player = new Set();

const CTRL_NAMES = ["IDLE", "KEEP", "TURN_END", "BACKCH", "BARGE"];
const TOKEN_STORAGE_KEY = "rwkv_duplex_token";

let authToken = sessionStorage.getItem(TOKEN_STORAGE_KEY) || "";
let authRequired = false;
{
  try {
    const url = new URL(location.href);
    const urlToken = url.searchParams.get("token");
    if (urlToken !== null) {
      authToken = urlToken.trim();
      if (authToken) sessionStorage.setItem(TOKEN_STORAGE_KEY, authToken);
      else sessionStorage.removeItem(TOKEN_STORAGE_KEY);
      url.searchParams.delete("token");
      history.replaceState(null, "", url.pathname + url.search + url.hash);
    }
  } catch {}
}

let socket = null;
let ctx = null;
let gain = null;
let turnGain = null;
let aiAnalyser = null;
let userAnalyser = null;
let stream = null;
let capture = null;
let source = null;
let timer = null;
let ready = null;
let current = null;

let muted = false;
let pendingMic = false;
let submittingText = false;
let configDebounceTimer = null;
let nextTime = 0;
let inputLevel = 0;
let aiLevel = 0;
let gateHoldFrames = 0;
let currentGain = 1.0;
let scheduledGain = 1.0;
let softDucking = false;
let stageMode = "idle"; // idle | listening | thinking | speaking | overlap | barge
let bargeFlash = 0;
let compactStage = false;
let voiceCatalog = [];
let activeVoiceId = "";

// Ring buffers for smooth dual-track mirror oscilloscope (User top, AI bottom)
const WAVE_POINTS = 128;
const userWave = new Float32Array(WAVE_POINTS);
const aiWave = new Float32Array(WAVE_POINTS);
let aiTimeBuf = null;
let userTimeBuf = null;

function authHeaders() {
  return authToken ? { Authorization: "Bearer " + authToken } : {};
}

function promptForAccessToken(promptText = "此服务需要访问令牌（--token），请输入访问令牌：") {
  const entered = window.prompt(promptText, authToken || "");
  if (entered === null) return false;
  authToken = entered.trim();
  if (authToken) {
    sessionStorage.setItem(TOKEN_STORAGE_KEY, authToken);
    authRequired = false;
    return true;
  }
  sessionStorage.removeItem(TOKEN_STORAGE_KEY);
  return false;
}

function ensureCtxRunning() {
  if (ctx && ctx.state !== "running") {
    ctx.resume().catch(() => {});
  }
}

function log(text, level = "") {
  const line = document.createElement("div");
  const stamp = document.createElement("time");
  stamp.textContent = new Date().toLocaleTimeString("zh-CN", { hour12: false });
  line.append(stamp, document.createTextNode(text));
  if (level === true || level === "accent") line.className = "accent";
  else if (level === "warn") line.className = "warn";
  else if (level === "danger") line.className = "danger";
  const list = $("logs");
  list.append(line);
  if (list.children.length > 160) list.firstChild.remove();
  list.scrollTop = list.scrollHeight;
}

function notice(text = "") {
  $("notice").textContent = text;
  $("notice").hidden = !text;
}

function setStageMode(mode) {
  stageMode = mode;
  $("stage").dataset.mode = mode;
}

function status(name, tone = "") {
  const el = $("state");
  el.textContent = name;
  el.className = "";
  if (tone) el.classList.add(tone);
  else if (socket) el.classList.add("on");
  $("interrupt").disabled = !current;
}

function setDuckBadge(active, gVal) {
  softDucking = active;
  currentGain = gVal;
  $("gainVal").textContent = gVal.toFixed(2) + "×";
  const badge = $("duckBadge");
  if (active && gVal < 0.98) {
    badge.textContent = `礼貌压音 ${gVal.toFixed(2)}×`;
    badge.hidden = false;
  } else {
    badge.hidden = true;
  }
}

function idle() {
  setDuckBadge(false, 1.0);
  if (stream && !muted) {
    status("聆听中", "on");
    setStageMode("listening");
  } else if (socket) {
    status("已就绪", "on");
    setStageMode("idle");
  } else {
    status("待机");
    setStageMode("idle");
  }
}

function controls() {
  $("resetBtn").disabled = !socket || socket.readyState !== 1;
  $("hang").hidden = !socket;
  $("call").disabled = $("micBtn").disabled = $("start").disabled = pendingMic;
  const label = stream ? (muted ? "恢复麦克风" : "静音") : "开启麦克风";
  const callLabel = stream || socket ? label : "开始通话";
  $("call").querySelector("span").textContent = callLabel;
  $("call").title = callLabel;
  $("call").setAttribute("aria-label", callLabel);
  $("micBtn").title = label;
  $("micBtn").setAttribute("aria-label", label);
  $("micBtn").classList.toggle("live", !!stream && !muted);
  $("micBtn").innerHTML = `<svg><use href="#${stream && muted ? "micOff" : "mic"}"/></svg>`;
  $("level").textContent = stream ? (muted ? "已静音" : inputLevel.toFixed(3)) : "未开启";
  $("start").hidden = !!stream;
  $("stageTitle").textContent = stream ? (muted ? "麦克风已静音" : "全双工聆听中") : "全双工实时语音";
  $("stageSub").textContent = stream
    ? "语音直入 RWKV-7（Zero-ASR）· 随时开口附和或打断"
    : "Zero-ASR 端到端语音直连 · 支持附和不打断与随时插话";
}

function send(data) {
  if (socket?.readyState === 1) socket.send(JSON.stringify(data));
}

function sendVadConfigNow() {
  const thresh = Number($("threshold").value);
  if (Number.isFinite(thresh)) {
    send({ type: "config", vad_threshold: thresh });
  }
}

function scheduleVadConfigSync() {
  clearTimeout(configDebounceTimer);
  configDebounceTimer = setTimeout(() => {
    configDebounceTimer = null;
    sendVadConfigNow();
  }, 120);
}

function setHasChat(yes) {
  document.querySelector(".conversation").classList.toggle("has-chat", yes);
}

function bubble(role, label) {
  setHasChat(true);
  $("suggestions").hidden = true;
  const row = document.createElement("div");
  row.className = "message " + role;
  const name = document.createElement("small");
  name.textContent = label;
  const body = document.createElement("div");
  body.className = "body";
  row.append(name, body);
  $("chatList").append(row);
  return { name, body };
}

function appendSessionDivider(text) {
  const list = $("chatList");
  if (!list.children.length) return;
  const div = document.createElement("div");
  div.className = "session-divider";
  div.textContent = text;
  list.append(div);
  scrollChat();
}

function scrollChat() {
  const el = $("chatList");
  el.scrollTop = el.scrollHeight;
}

function updateCaptionFromTurn(turn) {
  if (!turn) return;
  const bar = $("captionBar");
  const textEl = $("captionText");
  $("captionEmo").textContent = turn.emotion || "自然";
  textEl.replaceChildren();
  for (const span of turn.body.children) {
    const c = document.createElement("span");
    c.textContent = span.textContent;
    c.className = span.className;
    textEl.append(c);
  }
  bar.hidden = textEl.children.length === 0;
}

function ensureSegmentSpan(turn, index, text) {
  if (turn.placeholder) {
    turn.body.replaceChildren();
    turn.placeholder = false;
  }
  while (turn.body.children.length <= index) {
    const part = document.createElement("span");
    part.className = "pending";
    turn.body.append(part);
  }
  const span = turn.body.children[index];
  if (typeof text === "string" && text.length) span.textContent = text;
  return span;
}

function setMetricClass(id, ms) {
  const el = $(id);
  el.className = "";
  if (ms < 380) el.classList.add("fast");
  else if (ms < 750) el.classList.add("mid");
  else el.classList.add("slow");
}

function updateProbBars(probs, action) {
  if (!Array.isArray(probs) || probs.length < 5) return;
  let best = 0;
  for (let i = 1; i < 5; i++) if (probs[i] > probs[best]) best = i;
  const actIdx = Number.isInteger(action) && action >= 0 && action < 5 ? action : best;
  $("ctrlAction").textContent = CTRL_NAMES[actIdx] || "IDLE";
  const rows = document.querySelectorAll(".prob-row");
  for (let i = 0; i < 5; i++) {
    const pct = Math.max(0, Math.min(100, Math.round(probs[i] * 100)));
    $("p" + i).style.width = pct + "%";
    $("v" + i).textContent = pct + "%";
    if (rows[i]) rows[i].classList.toggle("top", i === actIdx);
  }
}

function ensureTurnGain() {
  if (!ctx || !gain) return null;
  if (!turnGain) {
    turnGain = ctx.createGain();
    turnGain.gain.value = 1;
    turnGain.connect(gain);
  }
  return turnGain;
}

function flush() {
  if (current) current.cancelled = true;
  const fadingNodes = [...player];
  player.clear();
  nextTime = 0;
  aiLevel = 0;
  aiWave.fill(0);

  if (ctx && turnGain && fadingNodes.length) {
    // Smooth 30ms click-free fade-out on barge-in/interrupt (eliminates abrupt pop!)
    const oldGain = turnGain;
    turnGain = null;
    const now = ctx.currentTime;
    try {
      oldGain.gain.cancelScheduledValues(now);
      oldGain.gain.setValueAtTime(Math.max(0.0001, oldGain.gain.value), now);
      oldGain.gain.linearRampToValueAtTime(0.0001, now + 0.03);
    } catch {}
    for (const node of fadingNodes) node.onended = null;
    setTimeout(() => {
      for (const node of fadingNodes) {
        try { node.stop(); } catch {}
      }
      try { oldGain.disconnect(); } catch {}
    }, 36);
  } else {
    for (const node of fadingNodes) {
      node.onended = null;
      try { node.stop(); } catch {}
    }
  }

  if (gain && ctx) {
    const now = ctx.currentTime;
    gain.gain.cancelScheduledValues(now);
    gain.gain.setTargetAtTime(1, now, 0.015);
  }
  scheduledGain = 1.0;
  setDuckBadge(false, 1.0);
}

function play(msg) {
  const turn = current;
  if (!turn || turn.id !== msg.id || turn.cancelled) return;
  const raw = msg.pcm ? atob(msg.pcm) : "";
  const bytes = new Uint8Array(raw.length);
  for (let i = 0; i < raw.length; i++) bytes[i] = raw.charCodeAt(i);
  const samples = new Int16Array(bytes.buffer, 0, Math.floor(bytes.byteLength / 2));
  const isLastChunk = msg.is_last !== false;

  if (!samples.length) {
    if (isLastChunk) {
      send({ type: "played", id: turn.id, index: msg.index });
      if (turn.body.children[msg.index]) {
        turn.body.children[msg.index].className = "played";
      }
      turn.played = Math.max(turn.played || 0, msg.index + 1);
      updateCaptionFromTurn(turn);
    }
    return;
  }

  if (!ctx) return;
  ensureCtxRunning();

  const now = ctx.currentTime;
  const isFirstChunkOfTurn = !turn.firstAudioMeasured;
  const isUnderrun = !isFirstChunkOfTurn && nextTime < now;

  const buf = ctx.createBuffer(1, samples.length, 24000);
  const output = buf.getChannelData(0);
  for (let i = 0; i < samples.length; i++) output[i] = samples[i] / 32768;

  if (isUnderrun) {
    // 2.7 ms (64 samples @ 24 kHz) cosine micro-fade-in prevents click after underrun gap
    const fadeN = Math.min(output.length, 64);
    for (let i = 0; i < fadeN; i++) {
      output[i] *= 0.5 * (1 - Math.cos((Math.PI * i) / fadeN));
    }
  }

  const node = ctx.createBufferSource();
  node.buffer = buf;
  node.connect(ensureTurnGain() || gain);
  player.add(node);

  // 35ms initial jitter cushion on chunk 0, and 30ms re-buffer cushion on mid-stream underrun
  if (isFirstChunkOfTurn) {
    nextTime = Math.max(now + 0.035, nextTime);
  } else if (isUnderrun) {
    nextTime = now + 0.030;
  } else {
    nextTime = Math.max(now, nextTime);
  }
  const startAt = nextTime;

  const segSpan = turn.body.children[msg.index];
  if (segSpan && segSpan.className === "pending") {
    const delayMs = Math.max(0, (startAt - now) * 1000);
    setTimeout(() => {
      if (current === turn && !turn.cancelled && segSpan.className === "pending") {
        segSpan.className = "speaking";
        updateCaptionFromTurn(turn);
      }
    }, delayMs);
  }

  node.onended = () => {
    player.delete(node);
    if (current !== turn || turn.cancelled) return;
    if (isLastChunk) {
      send({ type: "played", id: turn.id, index: msg.index });
      if (turn.body.children[msg.index]) {
        turn.body.children[msg.index].className = "played";
      }
      turn.played = Math.max(turn.played || 0, msg.index + 1);
      updateCaptionFromTurn(turn);
    }
  };

  node.start(startAt);
  nextTime = startAt + buf.duration;

  if (isFirstChunkOfTurn) {
    turn.firstAudioMeasured = true;
    const ttfa = Math.round(performance.now() - turn.started);
    $("first").textContent = ttfa + " ms";
    setMetricClass("first", ttfa);
    log(`首块语音排入播放 (TTFA ${ttfa} ms)`, "accent");
  }
  status(softDucking ? "重叠播放" : "播放中", "speaking");
  setStageMode(softDucking ? "overlap" : "speaking");
}

function markEnd(played, aborted, reason = "", turnId = undefined) {
  if (!current) return;
  if (turnId !== undefined && current.id !== turnId) return;
  const { name, body } = current;
  if (current.placeholder || !body.children.length) {
    if (reason === "error") body.textContent = "本轮生成失败，请重试";
    else if (reason === "empty") body.textContent = "未生成可播报语音";
    else if (reason === "reset") body.textContent = "已切换会话并取消";
    else body.textContent = aborted ? "已打断取消" : "本轮结束";
  } else {
    for (const [index, part] of [...body.children].entries()) {
      part.className = index < played ? "played" : "discard";
    }
  }
  updateCaptionFromTurn(current);
  let tagLabel = current.emotion || "自然";
  if (aborted) {
    if (reason === "error") tagLabel = "生成异常";
    else if (reason === "empty") tagLabel = "无语音内容";
    else if (reason === "reset") tagLabel = "已取消";
    else tagLabel = "已打断回滚";
  }
  name.textContent = "RWKV-7 · " + tagLabel;
  current = null;
  idle();
}

function updateVoiceUi(voices, activeId) {
  if (Array.isArray(voices)) voiceCatalog = voices;
  if (activeId) activeVoiceId = activeId;
  const picker = $("voicePicker");
  const sel = $("voiceSelect");
  if (!voiceCatalog.length) {
    picker.hidden = true;
    $("aiVoiceLabel").textContent = "AI";
    return;
  }
  sel.replaceChildren();
  for (const v of voiceCatalog) {
    const opt = document.createElement("option");
    opt.value = v.id;
    opt.textContent = v.tag ? `${v.name} · ${v.tag}` : v.name;
    sel.append(opt);
  }
  if (activeVoiceId) sel.value = activeVoiceId;
  picker.hidden = false;
  const cur = voiceCatalog.find(v => v.id === sel.value) || voiceCatalog[0];
  $("aiVoiceLabel").textContent = cur ? `AI · ${cur.name}` : "AI";
}

function formatModelBadge(m) {
  const parts = [];
  const name = (m.model_name || "").toLowerCase();
  if (name.includes("1.5b") || m.model_layers === 24) parts.push("RWKV-7 · 1.5B");
  else if (name.includes("2.9b") || m.model_layers === 32) parts.push("RWKV-7 · 2.9B");
  else parts.push("RWKV-7");
  if (m.quantized) parts.push("W8A16");
  else if (m.model_layers) parts.push("FP16");
  if (m.vram_used_mib > 0) parts.push((m.vram_used_mib / 1024).toFixed(2) + " GiB");
  $("modelBadge").textContent = parts.join(" · ");

  const cs = Number(m.tts_chunk_size);
  if (m.tts_backend === "zipvoice") {
    $("streamBadge").textContent = "ZipVoice CPU · 子句流式";
  } else if (cs > 0) {
    const ms = Math.round((cs / 12) * 1000);
    $("streamBadge").textContent = `Qwen3-TTS ${m.tts_size || ""} · ${ms}ms 块流式`.trim();
  } else {
    $("streamBadge").textContent = `Qwen3-TTS ${m.tts_size || ""} · 句级流式`.trim();
  }
  $("stackFooter").textContent = `SenseVoice Enc (Zero-ASR)  /  ${parts[0]}  /  ${m.tts_backend === "zipvoice" ? "ZipVoice INT8" : "Qwen3-TTS Stream"}`;
}

function receive(m) {
  switch (m.type) {
    case "listening":
      status("聆听中", "on");
      setStageMode("listening");
      break;

    case "begin":
      bubble("user", "我").body.textContent = m.text;
      current = {
        ...bubble("assistant", "RWKV-7"),
        id: m.id,
        started: performance.now(),
        emotion: "自然",
        placeholder: true,
        firstAudioMeasured: false,
        firstSegMeasured: false,
        played: 0,
      };
      current.body.textContent = "正在思考…";
      $("first").textContent = "—";
      $("first").className = "";
      $("ttfs").textContent = "—";
      $("ttfs").className = "";
      status("思考中", "thinking");
      setStageMode("thinking");
      scrollChat();
      log("收到输入，开始零转写流式生成");
      break;

    case "segment":
      if (!current || m.id !== current.id || current.cancelled) break;
      if (m.emotion) {
        current.emotion = m.emotion;
        current.name.textContent = "RWKV-7 · " + m.emotion;
      }
      ensureSegmentSpan(current, m.index, m.text);
      updateCaptionFromTurn(current);
      if (!current.firstSegMeasured) {
        current.firstSegMeasured = true;
        const ttfs = Math.round(performance.now() - current.started);
        $("ttfs").textContent = ttfs + " ms";
        setMetricClass("ttfs", ttfs);
        log(`首句流式产出 (TTFS ${ttfs} ms) · 开始块级合成`, "accent");
      }
      if (!current.firstAudioMeasured) status("流式合成中", "thinking");
      scrollChat();
      break;

    case "answer":
      if (!current || m.id !== current.id || current.cancelled) break;
      $("preFooter").textContent = "预填充 " + Math.round(m.prefill) + " ms";
      $("speed").textContent = (1000 * m.tokens / Math.max(m.decode, 1)).toFixed(1) + " t/s";
      if (!current.firstSegMeasured && typeof m.first_segment === "number") {
        const ttfs = Math.round(m.prefill + m.first_segment);
        $("ttfs").textContent = ttfs + " ms";
        setMetricClass("ttfs", ttfs);
      }
      if (m.emotion) {
        current.emotion = m.emotion;
        current.name.textContent = "RWKV-7 · " + m.emotion;
      }
      for (let i = 0; i < m.segments.length; i++) {
        ensureSegmentSpan(current, i, m.segments[i]);
      }
      updateCaptionFromTurn(current);
      if (!current.firstAudioMeasured) status("合成中", "thinking");
      scrollChat();
      log(`LLM 完成 (${m.tokens} tok · ${m.segments.length} 子句)`);
      break;

    case "audio":
      play(m);
      break;

    case "control":
      $("ctrl").textContent = m.ms.toFixed(1) + " ms";
      updateProbBars(m.probs, m.action);
      if (gain && ctx && Math.abs(m.gain - scheduledGain) > 0.004) {
        scheduledGain = m.gain;
        const now = ctx.currentTime;
        gain.gain.cancelScheduledValues(now);
        gain.gain.setTargetAtTime(m.gain, now, 0.015);
      }
      setDuckBadge(!!m.soft_ducking || m.gain < 0.98, m.gain);
      if (m.backchannel) {
        log(m.gain < 0.98 ? `检测到附和 · 礼貌压音至 ${m.gain.toFixed(2)}×` : "检测到附和 · 持续播放", "warn");
      }
      if (current && current.firstAudioMeasured) {
        setStageMode(m.gain < 0.98 || m.backchannel ? "overlap" : "speaking");
      }
      break;

    case "stop": {
      if (!current || current.id !== m.id) break;
      flush();
      const reason = m.reason || "barge_in";
      if (reason === "barge_in" || reason === "interrupt") {
        bargeFlash = 1.0;
        status("打断回滚", "barge");
        setStageMode("barge");
        log("触发即时打断 · 清空音频队列并回滚 S_confirmed", "danger");
      } else if (reason === "error") {
        status("生成异常", "thinking");
      } else if (reason === "empty") {
        status("无播报内容");
      }
      break;
    }

    case "finish": {
      if (current && m.id !== undefined && current.id !== m.id) break;
      const reason = m.reason || (m.aborted ? "barge_in" : "done");
      markEnd(m.played, m.aborted, reason, m.id);
      if (typeof m.history === "number") $("turns").textContent = m.history;
      if (typeof m.parity === "number") {
        $("parity").textContent = m.parity.toFixed(6);
        $("parity").className = m.parity === 0 ? "fast" : "mid";
      }
      const summary = !m.aborted
        ? "本轮播放完成"
        : reason === "error"
          ? "生成异常已回滚"
          : reason === "empty"
            ? "空回复已回滚"
            : reason === "reset"
              ? "会话切换已回滚"
              : "打断回滚完成";
      const parityStr = typeof m.parity === "number" ? m.parity.toFixed(6) : "0.000000";
      log(
        `${summary} · 确认 ${m.played} 段 · 误差 ${parityStr}`,
        m.aborted ? (reason === "error" ? "danger" : "warn") : "accent"
      );
      break;
    }

    case "voice": {
      updateVoiceUi(null, m.voice);
      const cur = voiceCatalog.find(v => v.id === m.voice);
      const vLabel = cur ? `${cur.name} (${cur.tag || cur.id})` : m.voice;
      if (m.context_reset) {
        $("turns").textContent = "0";
        $("captionBar").hidden = true;
        appendSessionDivider(`已切换至 ${cur ? cur.name : m.voice} · 新会话`);
      }
      const suffix = m.context_reset ? " · 已同步人设并开启新会话" : "";
      log(`声线已切换为 · ${vLabel}${suffix}`, "accent");
      break;
    }

    case "notice":
      log(m.text, "warn");
      if (current && !current.cancelled && typeof m.text === "string") {
        if (m.text.includes("正在联网搜索") || m.text.includes("正在读取网页")) {
          status(m.text, "thinking");
          if (current.placeholder) {
            current.body.textContent = m.text + "…";
          }
        }
      }
      break;

    case "idle":
      idle();
      break;

    case "reset":
      $("chatList").replaceChildren();
      $("captionBar").hidden = true;
      $("suggestions").hidden = false;
      setHasChat(false);
      resetMetrics();
      idle();
      log("会话状态已重置");
      break;
  }
}

function resetMetrics() {
  for (const id of ["ctrl", "first", "ttfs", "speed", "parity"]) {
    $(id).textContent = "—";
    $(id).className = "";
  }
  $("preFooter").textContent = "预填充 —";
  $("turns").textContent = "0";
  updateProbBars([1, 0, 0, 0, 0], 0);
}

function disconnect() {
  clearTimeout(configDebounceTimer);
  configDebounceTimer = null;
  flush();
  markEnd(current?.played || 0, true, "reset");
  const old = socket;
  socket = ready = null;
  old?.close();
  stream?.getTracks().forEach(t => t.stop());
  source?.disconnect();
  capture?.disconnect();
  userAnalyser?.disconnect();
  aiAnalyser?.disconnect();
  ctx?.close();
  ctx = gain = turnGain = aiAnalyser = userAnalyser = stream = source = capture = null;
  aiTimeBuf = userTimeBuf = null;
  muted = pendingMic = false;
  inputLevel = 0;
  aiLevel = 0;
  gateHoldFrames = 0;
  scheduledGain = 1.0;
  userWave.fill(0);
  aiWave.fill(0);
  $("fill").style.width = "0";
  clearInterval(timer);
  $("timer").textContent = "00:00";
  $("connection").textContent = "未连接";
  $("connection").className = "";
  controls();
  idle();
  log("会话已断开");
}

function connect() {
  if (authRequired && !authToken) {
    if (!promptForAccessToken()) {
      notice("需要访问令牌（--token）才能连接服务。");
      return Promise.reject(new Error("需要访问令牌"));
    }
  }
  if (!ctx) {
    ctx = new AudioContext();
    gain = ctx.createGain();
    aiAnalyser = ctx.createAnalyser();
    aiAnalyser.fftSize = 256;
    aiAnalyser.smoothingTimeConstant = 0.72;
    aiTimeBuf = new Float32Array(aiAnalyser.fftSize);
    gain.connect(aiAnalyser);
    aiAnalyser.connect(ctx.destination);
  }
  ensureCtxRunning();
  if (ready) return ready;
  notice();
  const wsProto = location.protocol === "https:" ? "wss://" : "ws://";
  const tokenQuery = authToken ? "?token=" + encodeURIComponent(authToken) : "";
  const ws = socket = new WebSocket(wsProto + location.host + "/ws" + tokenQuery);
  let openedReady = false;
  controls();
  status("连接中", "thinking");
  ready = new Promise((resolve, reject) => {
    ws.onmessage = event => {
      if (ws !== socket) return;
      let m;
      try {
        m = JSON.parse(event.data);
      } catch {
        return;
      }
      if (m.type !== "ready") return receive(m);
      openedReady = true;
      authRequired = false;
      $("chatList").replaceChildren();
      $("captionBar").hidden = true;
      $("suggestions").hidden = false;
      setHasChat(false);
      const desiredVoice = activeVoiceId;
      formatModelBadge(m);
      updateVoiceUi(m.voices || [], desiredVoice || m.voice || "");
      sendVadConfigNow();
      if (desiredVoice && desiredVoice !== m.voice && (m.voices || []).some(v => v.id === desiredVoice)) {
        send({ type: "voice", voice: desiredVoice });
      }
      const start = Date.now();
      resetMetrics();
      timer = setInterval(() => {
        const t = Math.floor((Date.now() - start) / 1000);
        $("timer").textContent = [Math.floor(t / 60), t % 60].map(n => String(n).padStart(2, "0")).join(":");
      }, 500);
      $("connection").textContent = "已连接";
      $("connection").className = "on";
      controls();
      idle();
      log("引擎已连接 · " + (m.search ? "联网搜索已开启" : "本地 Zero-ASR 流式推理"), "accent");
      resolve(ws);
    };
    ws.onclose = async e => {
      const wasActiveSocket = socket === ws;
      reject(new Error(e.reason || "连接已断开"));
      if (!wasActiveSocket) return;
      disconnect();
      if (!openedReady) {
        try {
          const probe = await fetch("/api/info", { headers: authHeaders() });
          if (probe.status === 401) {
            authRequired = true;
            if (promptForAccessToken("访问令牌无效或缺失，请重新输入 --token 访问令牌：")) {
              prefetchServerInfo();
              notice("令牌已更新，请再次点击“开始通话”或发送消息。");
              return;
            }
            notice("鉴权失败（HTTP 401）：需要有效的访问令牌（--token）。");
            return;
          }
        } catch {}
      }
      notice(e.reason || "连接中断，请确认服务运行后重新连接。");
    };
  });
  return ready;
}

async function toggleMic() {
  if (stream) {
    ensureCtxRunning();
    muted = !muted;
    stream.getAudioTracks()[0].enabled = !muted;
    if (muted) {
      inputLevel = 0;
      userWave.fill(0);
    }
    controls();
    if (!current) idle();
    return;
  }
  pendingMic = true;
  controls();
  let active, local;
  try {
    active = await connect();
    ensureCtxRunning();
    if (!navigator.mediaDevices?.getUserMedia || !ctx.audioWorklet) {
      throw new Error("请用 localhost 或 HTTPS 打开页面");
    }
    if (!capture) {
      await ctx.audioWorklet.addModule("/static/capture.js");
      if (active !== socket) return;
      capture = new AudioWorkletNode(ctx, "capture");
      capture.port.onmessage = ({ data }) => {
        if (socket !== active || !stream || active.readyState !== 1) return;
        let energy = 0;
        for (const s of data) energy += s * s;
        inputLevel = muted ? 0 : Math.sqrt(energy / data.length) / 32768;
        $("fill").style.width = Math.min(100, inputLevel * 700) + "%";
        if (!muted) $("level").textContent = inputLevel.toFixed(3);
        const thresh = Number($("threshold").value);
        if (muted) {
          data.fill(0);
          gateHoldFrames = 0;
        } else if (inputLevel >= thresh) {
          gateHoldFrames = 3; // 240ms hangover preserves soft sentence tails
        } else if (gateHoldFrames > 0) {
          gateHoldFrames--;
        } else {
          // Soft ambient attenuation (0.18x) instead of abrupt digital-zero chopping
          for (let i = 0; i < data.length; i++) data[i] = Math.round(data[i] * 0.18);
        }
        if (active.bufferedAmount < 64000) active.send(data.buffer);
      };
      capture.connect(ctx.destination);
    }
    local = await navigator.mediaDevices.getUserMedia({
      audio: {
        channelCount: 1,
        echoCancellation: true,
        noiseSuppression: true,
        autoGainControl: true,
      },
    });
    if (active !== socket) {
      local.getTracks().forEach(t => t.stop());
      return;
    }
    muted = false;
    gateHoldFrames = 0;
    stream = local;
    source = ctx.createMediaStreamSource(stream);
    userAnalyser = ctx.createAnalyser();
    userAnalyser.fftSize = 256;
    userAnalyser.smoothingTimeConstant = 0.72;
    userTimeBuf = new Float32Array(userAnalyser.fftSize);
    source.connect(userAnalyser);
    source.connect(capture);
    stream.getAudioTracks()[0].onended = () => {
      stream = null;
      muted = false;
      gateHoldFrames = 0;
      inputLevel = 0;
      userWave.fill(0);
      $("fill").style.width = "0";
      source?.disconnect();
      userAnalyser?.disconnect();
      controls();
      if (!current) idle();
      notice("麦克风已断开，可重新开启或使用文字输入。");
    };
    notice();
    log("麦克风已开启 · 16 kHz PCM 实时推流", "accent");
    if (!current) idle();
  } catch (err) {
    local?.getTracks().forEach(t => t.stop());
    if (socket && active === socket) {
      stream = null;
      muted = false;
      notice("无法开启麦克风，请检查录音权限和设备。仍可使用文字输入。");
      log(err.message, "warn");
    }
  } finally {
    pendingMic = false;
    controls();
  }
}

$("form").onsubmit = async event => {
  event.preventDefault();
  if (submittingText) return;
  const text = $("text").value.trim();
  if (!text) return;
  submittingText = true;
  $("send").disabled = true;
  try {
    await connect();
  } catch {
    submittingText = false;
    $("send").disabled = !$("text").value.trim();
    return;
  }
  try {
    ensureCtxRunning();
    flush();
    send({ type: "text", text });
    $("text").value = "";
    $("send").disabled = true;
    $("text").focus();
  } finally {
    submittingText = false;
  }
};
$("text").oninput = () => {
  $("send").disabled = submittingText || !$("text").value.trim();
};
for (const button of $("suggestions").children) {
  button.onclick = () => {
    if (submittingText) return;
    $("text").value = button.textContent;
    $("form").requestSubmit();
  };
}
$("threshold").oninput = e => {
  $("limit").value = Number(e.target.value).toFixed(3);
  if (socket?.readyState === 1) scheduleVadConfigSync();
};
$("resetBtn").onclick = () => { ensureCtxRunning(); flush(); send({ type: "reset" }); };
$("interrupt").onclick = () => { ensureCtxRunning(); flush(); send({ type: "interrupt" }); };
$("clear").onclick = () => $("logs").replaceChildren();
$("call").onclick = $("start").onclick = $("micBtn").onclick = toggleMic;
$("hang").onclick = disconnect;
$("viewToggle").onclick = () => {
  compactStage = !compactStage;
  document.querySelector(".conversation").classList.toggle("compact-stage", compactStage);
  $("viewToggle").querySelector("span").textContent = compactStage ? "展开舞台" : "紧凑舞台";
};
$("voiceSelect").onchange = e => {
  const vid = e.target.value;
  if (!vid) return;
  activeVoiceId = vid;
  const cur = voiceCatalog.find(v => v.id === vid);
  $("aiVoiceLabel").textContent = cur ? `AI · ${cur.name}` : "AI";
  flush();
  if (socket?.readyState === 1) send({ type: "voice", voice: vid });
};
window.addEventListener("keydown", e => {
  if (e.key === "Escape" && current) {
    flush();
    send({ type: "interrupt" });
  }
});
window.addEventListener("pagehide", disconnect);

async function prefetchServerInfo(allowPrompt = true) {
  try {
    const resp = await fetch("/api/info", { headers: authHeaders() });
    if (resp.status === 401) {
      authRequired = true;
      if (allowPrompt && promptForAccessToken()) {
        return prefetchServerInfo(false);
      }
      notice("服务已启用访问令牌（--token）：点击“开始通话”输入令牌，或在 URL 附加 ?token=…");
      return;
    }
    if (!resp.ok) return;
    authRequired = false;
    const info = await resp.json();
    if (info && info.ok) {
      formatModelBadge(info);
      updateVoiceUi(info.voices || [], activeVoiceId || info.voice || "");
    }
  } catch {}
}

log("控制台就绪 · 支持零转写流式语音与即时打断");
controls();
prefetchServerInfo(true);

/* ============================================================================
 * Frame-Rate-Independent Full-Duplex Visualizer:
 *   1. Reactive Organic Orb (GPT-4o Realtime / Gemini Live style)
 *   2. Mirrored Dual-Track Live Oscilloscope (Moshi / PersonaPlex style)
 * ========================================================================== */
const stageCanvas = $("stageCanvas");
const g = stageCanvas.getContext("2d");

let smoothUser = 0;
let smoothAi = 0;
let phase = 0;
let lastFrameTs = 0;

document.addEventListener("visibilitychange", () => {
  if (!document.hidden) lastFrameTs = 0;
});

function sampleAudioLevels(dtScale) {
  const blendKeep = Math.pow(0.45, dtScale);
  const blendNew = 1 - blendKeep;
  const idleDecay = Math.pow(0.82, dtScale);

  // Sample AI playback waveform directly from WebAudio AnalyserNode
  if (aiAnalyser && aiTimeBuf && player.size > 0) {
    aiAnalyser.getFloatTimeDomainData(aiTimeBuf);
    let sq = 0;
    const step = aiTimeBuf.length / WAVE_POINTS;
    for (let i = 0; i < WAVE_POINTS; i++) {
      const v = aiTimeBuf[Math.floor(i * step)];
      aiWave[i] = aiWave[i] * blendKeep + v * blendNew;
      sq += v * v;
    }
    aiLevel = Math.min(1, Math.sqrt(sq / WAVE_POINTS) * 3.8);
  } else {
    aiLevel *= idleDecay;
    for (let i = 0; i < WAVE_POINTS; i++) aiWave[i] *= idleDecay;
  }

  // Sample User mic waveform directly from WebAudio AnalyserNode
  if (userAnalyser && userTimeBuf && stream && !muted) {
    userAnalyser.getFloatTimeDomainData(userTimeBuf);
    const step = userTimeBuf.length / WAVE_POINTS;
    for (let i = 0; i < WAVE_POINTS; i++) {
      const v = userTimeBuf[Math.floor(i * step)];
      userWave[i] = userWave[i] * blendKeep + v * blendNew;
    }
  } else {
    for (let i = 0; i < WAVE_POINTS; i++) userWave[i] *= idleDecay;
  }

  const uTarget = Math.min(1, inputLevel * 9.5);
  const kUser = 1 - Math.pow(1 - 0.22, dtScale);
  const kAi = 1 - Math.pow(1 - 0.24, dtScale);
  smoothUser += (uTarget - smoothUser) * kUser;
  smoothAi += (aiLevel - smoothAi) * kAi;
  if (bargeFlash > 0.005) bargeFlash *= Math.pow(0.91, dtScale);
  else bargeFlash = 0;
}

function getPalette() {
  if (bargeFlash > 0.15 || stageMode === "barge") {
    return { c1: "#ff5c7c", c2: "#ff9e44", glow: "rgba(255, 92, 124, 0.45)" };
  }
  if (stageMode === "overlap") {
    return { c1: "#34dfb5", c2: "#f59e0b", glow: "rgba(245, 158, 11, 0.38)" };
  }
  if (stageMode === "speaking") {
    return { c1: "#38d6f5", c2: "#8b5cf6", glow: "rgba(56, 214, 245, 0.42)" };
  }
  if (stageMode === "thinking") {
    return { c1: "#818cf8", c2: "#c084fc", glow: "rgba(139, 92, 246, 0.40)" };
  }
  if (stageMode === "listening") {
    return { c1: "#34dfb5", c2: "#38bdf8", glow: "rgba(52, 223, 181, 0.36)" };
  }
  return { c1: "#4f7cff", c2: "#38bdf8", glow: "rgba(79, 124, 255, 0.25)" };
}

function drawOrganicBlob(cx, cy, baseR, amp, seed, color1, color2, alpha) {
  const pts = 72;
  g.save();
  g.globalAlpha = alpha;
  g.beginPath();
  for (let i = 0; i <= pts; i++) {
    const a = (i / pts) * Math.PI * 2;
    const n1 = Math.sin(a * 3 + phase * 1.4 + seed) * amp;
    const n2 = Math.cos(a * 5 - phase * 2.1 + seed * 1.7) * (amp * 0.55);
    const n3 = Math.sin(a * 7 + phase * 3.0) * (amp * 0.25);
    const r = baseR + n1 + n2 + n3;
    const x = cx + Math.cos(a) * r;
    const y = cy + Math.sin(a) * r;
    if (i === 0) g.moveTo(x, y);
    else g.lineTo(x, y);
  }
  g.closePath();
  const grad = g.createRadialGradient(cx - baseR * 0.25, cy - baseR * 0.25, baseR * 0.1, cx, cy, baseR + amp + 8);
  grad.addColorStop(0, color1);
  grad.addColorStop(1, color2);
  g.fillStyle = grad;
  g.fill();
  g.restore();
}

function renderStage(ts = performance.now()) {
  if (document.hidden) {
    lastFrameTs = 0;
    requestAnimationFrame(renderStage);
    return;
  }

  const dtMs = lastFrameTs > 0 ? Math.min(50, Math.max(1, ts - lastFrameTs)) : 16.667;
  lastFrameTs = ts;
  const dtScale = dtMs / 16.667;

  sampleAudioLevels(dtScale);

  const w = stageCanvas.clientWidth;
  const h = stageCanvas.clientHeight;
  if (w > 0 && h > 0) {
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    if (stageCanvas.width !== Math.floor(w * dpr) || stageCanvas.height !== Math.floor(h * dpr)) {
      stageCanvas.width = Math.floor(w * dpr);
      stageCanvas.height = Math.floor(h * dpr);
    }
    g.setTransform(dpr, 0, 0, dpr, 0, 0);
    g.clearRect(0, 0, w, h);

    const hasChat = document.querySelector(".conversation").classList.contains("has-chat");
    const captionH = $("captionBar").hidden ? 0 : $("captionBar").offsetHeight;
    const usableH = Math.max(96, h - captionH);
    const pal = getPalette();
    const combined = Math.min(1, smoothUser * 0.85 + smoothAi * 1.0);
    const speed = stageMode === "thinking" ? 0.055 : 0.022 + combined * 0.055;
    phase += speed * dtScale;

    // 1. Center Reactive Orb
    const cx = w * 0.5;
    const cy = compactStage ? usableH * 0.36 : (hasChat ? usableH * 0.38 : usableH * 0.32);
    const baseR = compactStage
      ? Math.min(24, usableH * 0.20)
      : Math.min(hasChat ? 38 : 48, Math.min(w, usableH) * 0.17);
    const breath = Math.sin(phase * 0.9) * 2.5 + combined * 13;
    const orbR = baseR + breath;

    // Ambient halo
    const halo = g.createRadialGradient(cx, cy, orbR * 0.3, cx, cy, orbR * 2.5);
    halo.addColorStop(0, pal.glow);
    halo.addColorStop(1, "rgba(0,0,0,0)");
    g.fillStyle = halo;
    g.beginPath();
    g.arc(cx, cy, orbR * 2.5, 0, Math.PI * 2);
    g.fill();

    // Barge-in shockwave ring
    if (bargeFlash > 0.02) {
      const shockR = orbR + (1 - bargeFlash) * 95;
      g.save();
      g.strokeStyle = `rgba(255, 107, 129, ${bargeFlash * 0.85})`;
      g.lineWidth = 2.5;
      g.beginPath();
      g.arc(cx, cy, shockR, 0, Math.PI * 2);
      g.stroke();
      g.restore();
    }

    // Thinking orbital ring
    if (stageMode === "thinking") {
      g.save();
      g.strokeStyle = "rgba(165, 148, 255, 0.55)";
      g.lineWidth = 2;
      g.setLineDash([28, 16]);
      g.beginPath();
      g.arc(cx, cy, orbR + 13, phase * 1.8, phase * 1.8 + Math.PI * 1.65);
      g.stroke();
      g.restore();
    }

    // Overlap dual-channel ring (user emerald pulse around AI orb)
    if (stageMode === "overlap" || (smoothUser > 0.12 && smoothAi > 0.12)) {
      drawOrganicBlob(cx, cy, orbR + 7, 4 + smoothUser * 12, 2.4, "rgba(52,223,181,0.55)", "rgba(52,223,181,0.08)", 0.65);
    }

    // Main multi-layer fluid orb
    drawOrganicBlob(cx, cy, orbR, 3 + combined * 11, 0.0, pal.c1, pal.c2, 0.88);
    drawOrganicBlob(cx, cy, orbR * 0.78, 2 + combined * 8, 1.8, "#ffffff", pal.c1, 0.34);

    // 2. Dual-Track Mirror Oscilloscope (User top mint, AI bottom cyan/violet)
    const maxAmp = compactStage ? 13 : 26;
    const axisY = usableH - maxAmp - 10;
    const waveW = Math.min(w - 36, 760);
    const x0 = (w - waveW) * 0.5;

    // Divider line
    g.strokeStyle = "rgba(96, 130, 184, 0.24)";
    g.lineWidth = 1;
    g.beginPath();
    g.moveTo(x0, axisY);
    g.lineTo(x0 + waveW, axisY);
    g.stroke();

    // Draw symmetric live bars/curves: User (upward from axisY), AI (downward from axisY)
    const barCount = 64;
    const stepX = waveW / barCount;
    const barW = Math.max(2, stepX * 0.48);

    const userGrad = g.createLinearGradient(x0, axisY - maxAmp, x0 + waveW, axisY);
    userGrad.addColorStop(0, "#22d3ee");
    userGrad.addColorStop(0.5, "#34dfb5");
    userGrad.addColorStop(1, "#4ade80");

    const aiGrad = g.createLinearGradient(x0, axisY, x0 + waveW, axisY + maxAmp);
    aiGrad.addColorStop(0, "#38bdf8");
    aiGrad.addColorStop(0.5, "#6366f1");
    aiGrad.addColorStop(1, "#a855f7");

    for (let i = 0; i < barCount; i++) {
      const t = i / (barCount - 1);
      const env = Math.pow(Math.sin(t * Math.PI), 1.35);
      const idx = Math.floor(t * (WAVE_POINTS - 1));
      const bx = x0 + i * stepX + (stepX - barW) * 0.5;

      // User bar (upward)
      const uSample = Math.abs(userWave[idx]) * 2.8 + smoothUser * 0.45 * Math.abs(Math.sin(phase * 2.3 + i * 0.45));
      const uH = Math.max(1.5, Math.min(maxAmp, (2 + uSample * maxAmp * 1.45) * env));
      g.fillStyle = userGrad;
      g.globalAlpha = 0.25 + 0.75 * Math.min(1, uH / maxAmp + 0.2);
      g.beginPath();
      g.roundRect(bx, axisY - uH - 1.5, barW, uH, 2);
      g.fill();

      // AI bar (downward)
      const aSample = Math.abs(aiWave[idx]) * 2.8 + smoothAi * 0.45 * Math.abs(Math.cos(phase * 2.0 + i * 0.38));
      const aH = Math.max(1.5, Math.min(maxAmp, (2 + aSample * maxAmp * 1.45) * env));
      g.fillStyle = aiGrad;
      g.globalAlpha = 0.25 + 0.75 * Math.min(1, aH / maxAmp + 0.2);
      g.beginPath();
      g.roundRect(bx, axisY + 1.5, barW, aH, 2);
      g.fill();
    }
    g.globalAlpha = 1;
  }

  requestAnimationFrame(renderStage);
}

requestAnimationFrame(renderStage);
