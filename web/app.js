"use strict";
const $ = id => document.getElementById(id);
const player = new Set();
let socket, ctx, gain, stream, capture, source, timer, ready, current;
let muted = false, pendingMic = false, nextTime = 0, inputLevel = 0;

function log(text, accent = false) {
  const line = document.createElement("div");
  const stamp = document.createElement("time");
  stamp.textContent = new Date().toLocaleTimeString("zh-CN", {hour12:false});
  line.append(stamp, document.createTextNode(text));
  if (accent) line.className = "accent";
  const list = $("logs");
  list.append(line);
  if (list.children.length > 150) list.firstChild.remove();
  list.scrollTop = list.scrollHeight;
}
function notice(text = "") {
  $("notice").textContent = text;
  $("notice").hidden = !text;
}
function status(name) {
  $("state").textContent = name;
  $("state").classList.toggle("on", !!socket);
  $("interrupt").disabled = !current;
}
function idle() {
  status(stream && !muted ? "聆听中" : socket ? "等待输入" : "待机");
}
function controls() {
  $("resetBtn").disabled = !socket || socket.readyState !== 1;
  $("hang").hidden = !socket;
  $("call").disabled = $("micBtn").disabled = $("start").disabled = pendingMic;
  const label = stream ? (muted ? "恢复麦克风" : "静音") : "开启麦克风";
  $("call").querySelector("span").textContent = stream || socket ? label : "开始通话";
  $("micBtn").title = label;
  $("micBtn").setAttribute("aria-label", label);
  $("micBtn").classList.toggle("live", !!stream && !muted);
  $("level").textContent = stream ? (muted ? "已静音" : "0.000") : "未开启";
  $("start").hidden = !!stream;
  $("welcome").querySelector("h1").textContent = stream ? (muted ? "麦克风已静音" : "正在聆听") : "全双工语音对话";
  $("welcome").querySelector("p").textContent = stream ? "语音直接输入模型，停顿后自动回复" : "开启麦克风，随时说话或打断助手";
}
function send(data) {
  if (socket?.readyState === 1) socket.send(JSON.stringify(data));
}
function bubble(role, label) {
  $("welcome").hidden = $("suggestions").hidden = true;
  const row = document.createElement("div");
  row.className = "message " + role;
  const name = document.createElement("small");
  name.textContent = label;
  const body = document.createElement("div");
  body.className = "body";
  row.append(name, body);
  $("chatList").append(row);
  return {name, body};
}
function scrollChat() {
  $("chatList").scrollTop = $("chatList").scrollHeight;
}
function flush() {
  if (current) current.cancelled = true;
  for (const node of player) {
    node.onended = null;
    node.stop();
  }
  player.clear();
  nextTime = 0;
  if (gain) {
    gain.gain.cancelScheduledValues(ctx.currentTime);
    gain.gain.value = 1;
  }
}
function play(msg) {
  const turn = current;
  if (!turn || turn.id !== msg.id || turn.cancelled) return;
  const samples = new Int16Array(Uint8Array.from(atob(msg.pcm), c => c.charCodeAt(0)).buffer);
  const buf = ctx.createBuffer(1, samples.length, 24000);
  const output = buf.getChannelData(0);
  for (let i = 0; i < samples.length; i++) output[i] = samples[i] / 32768;
  const node = ctx.createBufferSource();
  node.buffer = buf;
  node.connect(gain);
  player.add(node);
  nextTime = Math.max(ctx.currentTime, nextTime);
  node.onended = () => {
    player.delete(node);
    if (current !== turn || turn.cancelled) return;
    send({type:"played", id:turn.id, index:msg.index});
    turn.body.children[msg.index].className = "played";
    turn.played = msg.index + 1;
  };
  node.start(nextTime);
  nextTime += buf.duration;
  if (msg.index === 0) {
    $("first").textContent = Math.round(performance.now() - turn.started) + " ms";
    log("开始播放助手回复", true);
  }
  status("播放中");
}
function markEnd(played, aborted) {
  if (!current) return;
  const {name,body} = current;
  if (!body.children.length) body.textContent = aborted ? "已取消" : "本轮结束";
  for (const [index, part] of [...body.children].entries()) {
    part.className = index < played ? "played" : "discard";
  }
  name.textContent = "RWKV-7 · " + (aborted ? "已打断" : "已播放");
  current = null;
  idle();
}
function receive(m) {
  switch (m.type) {
    case "listening":
      status("聆听中");
      break;
    case "begin":
      bubble("user", "我").body.textContent = m.text;
      current = {...bubble("assistant", "RWKV-7"), id:m.id, started:performance.now()};
      current.body.textContent = "正在思考…";
      $("first").textContent = "—";
      status("思考中");
      scrollChat();
      log("收到输入，开始生成");
      break;
    case "answer":
      if (!current || m.id !== current.id || current.cancelled) break;
      $("pre").textContent = Math.round(m.prefill) + " ms";
      $("speed").textContent = (1000 * m.tokens / Math.max(m.decode,1)).toFixed(1) + " t/s";
      current.name.textContent = "RWKV-7 · " + m.emotion;
      current.body.replaceChildren();
      for (const text of m.segments) {
        const part = document.createElement("span");
        part.textContent = text;
        part.className = "pending";
        current.body.append(part);
      }
      status("合成中");
      scrollChat();
      log("生成完成，合成 " + m.segments.length + " 段语音");
      break;
    case "audio":
      play(m);
      break;
    case "control":
      $("ctrl").textContent = m.ms.toFixed(1) + " ms";
      if (m.backchannel) log(m.gain < 1 ? "检测到附和，降低音量" : "检测到附和，继续播放");
      gain.gain.setTargetAtTime(m.gain,ctx.currentTime,0.015);
      break;
    case "stop":
      if (current?.id === m.id) flush();
      status("回滚中");
      break;
    case "finish":
      markEnd(m.played,m.aborted);
      $("turns").textContent = m.history;
      $("parity").textContent = m.parity.toFixed(6);
      log((m.aborted ? "打断回滚" : "播放完成") + "，确认 " + m.played + " 段", true);
      break;
    case "notice": log(m.text); break;
    case "idle": idle(); break;
    case "reset":
      $("chatList").replaceChildren();
      $("welcome").hidden = $("suggestions").hidden = false;
      resetMetrics();
      idle();
      log("会话状态已重置");
      break;
  }
}
function resetMetrics() {
  for (const id of ["pre","ctrl","first","speed","parity"]) $(id).textContent = "—";
  $("turns").textContent = "0";
}
function disconnect() {
  flush();
  markEnd(current?.played || 0,true);
  const old = socket;
  socket = ready = null;
  old?.close();
  stream?.getTracks().forEach(t => t.stop());
  source?.disconnect();
  capture?.disconnect();
  ctx?.close();
  ctx = gain = stream = source = capture = null;
  muted = pendingMic = false;
  inputLevel = 0;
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
  if (!ctx) {
    ctx = new AudioContext();
    gain = ctx.createGain();
    gain.connect(ctx.destination);
  }
  ctx.resume();
  if (ready) return ready;
  notice();
  const ws = socket = new WebSocket((location.protocol === "https:" ? "wss://" : "ws://") + location.host + "/ws");
  controls();
  status("连接中");
  ready = new Promise((resolve, reject) => {
    ws.onmessage = event => {
      if (ws !== socket) return;
      const m = JSON.parse(event.data);
      if (m.type !== "ready") return receive(m);
      $("chatList").replaceChildren();
      $("welcome").hidden = $("suggestions").hidden = false;
      const start = Date.now();
      resetMetrics();
      timer = setInterval(() => {
        const t = Math.floor((Date.now()-start)/1000);
        $("timer").textContent = [Math.floor(t/60),t%60].map(n=>String(n).padStart(2,"0")).join(":");
      }, 500);
      $("connection").textContent = "已连接";
      $("connection").className = "on";
      controls();
      idle();
      log("连接成功 · " + (m.search ? "联网搜索已开启" : "本地推理"),true);
      resolve(ws);
    };
    ws.onclose = e => {
      reject(new Error(e.reason || "连接已断开"));
      if (socket !== ws) return;
      disconnect();
      notice(e.reason || "连接中断，请确认服务运行后重新连接。");
    };
  });
  return ready;
}
async function toggleMic() {
  if (stream) {
    muted = !muted;
    stream.getAudioTracks()[0].enabled = !muted;
    controls();
    if (!current) idle();
    return;
  }
  pendingMic = true;
  controls();
  let active, local;
  try {
    active = await connect();
    if (!navigator.mediaDevices?.getUserMedia || !ctx.audioWorklet) throw new Error("请用 localhost 或 HTTPS 打开页面");
    if (!capture) {
      await ctx.audioWorklet.addModule("/static/capture.js");
      if (active !== socket) return;
      capture = new AudioWorkletNode(ctx,"capture");
      capture.port.onmessage = ({data}) => {
        if (socket !== active || !stream || active.readyState !== 1) return;
        let energy = 0;
        for (const s of data) energy += s*s;
        inputLevel = muted ? 0 : Math.sqrt(energy/data.length)/32768;
        $("fill").style.width = Math.min(100, inputLevel*700) + "%";
        if (!muted) $("level").textContent = inputLevel.toFixed(3);
        if (muted || inputLevel < Number($("threshold").value)) data.fill(0);
        if (active.bufferedAmount < 64000) active.send(data.buffer);
      };
      capture.connect(ctx.destination);
    }
    local = await navigator.mediaDevices.getUserMedia({audio:{
      channelCount:1,echoCancellation:true,noiseSuppression:true,autoGainControl:true
    }});
    if (active !== socket) {
      local.getTracks().forEach(t=>t.stop());
      return;
    }
    stream = local;
    source = ctx.createMediaStreamSource(stream);
    source.connect(capture);
    stream.getAudioTracks()[0].onended = () => {
      stream = null;
      inputLevel = 0;
      $("fill").style.width = "0";
      source.disconnect();
      controls();
      notice("麦克风已断开，可重新开启或使用文字输入。");
    };
    notice();
    log("麦克风已开启 · 16 kHz");
    if (!current) idle();
  } catch (err) {
    local?.getTracks().forEach(t=>t.stop());
    if (socket && active === socket) {
      stream = null;
      notice("无法开启麦克风，请检查录音权限和设备。仍可使用文字输入。");
      log(err.message);
    }
  } finally {
    pendingMic = false;
    controls();
  }
}
$("form").onsubmit = async event => {
  event.preventDefault();
  const text = $("text").value.trim();
  if (!text) return;
  try {await connect();} catch {return;}
  flush();
  send({type:"text", text});
  $("text").value = "";
  $("send").disabled = true;
  $("text").focus();
};
$("text").oninput = () => $("send").disabled = !$("text").value.trim();
for (const button of $("suggestions").children) button.onclick = () => {
  $("text").value = button.textContent;
  $("form").requestSubmit();
};
$("threshold").oninput = e => $("limit").value = Number(e.target.value).toFixed(3);
$("resetBtn").onclick = () => {flush();send({type:"reset"});};
$("interrupt").onclick = () => {flush();send({type:"interrupt"});};
$("clear").onclick = () => $("logs").replaceChildren();
$("call").onclick = $("start").onclick = $("micBtn").onclick = toggleMic;
$("hang").onclick = disconnect;
window.addEventListener("pagehide",disconnect);
log("控制台就绪，等待语音或文字输入");
controls();

// Idle illustration doubles as the live microphone level display.
const canvas = $("waveform"), pen = canvas.getContext("2d");
function draw() {
  if ($("welcome").hidden) return;
  const w = canvas.clientWidth, h = canvas.clientHeight, d = devicePixelRatio;
  canvas.width = w*d;
  canvas.height = h*d;
  pen.scale(d,d);
  const grad = pen.createLinearGradient(0,0,w,0);
  ["#32dfd3","#4bbbff","#5386ff","#967aff","#bb80ff"].forEach((color,i)=>grad.addColorStop(i/4,color));
  pen.strokeStyle = grad;
  pen.lineCap = "round";
  pen.lineWidth = Math.min(4,w/125);
  for (let i=0;i<89;i++) {
    const x = (i-44)/44;
    const a = Math.pow(Math.cos(x*1.57),2);
    const y = Math.min(.47*h,2 + h*a*(.12+.23*Math.cos(11*x)**2+.09*Math.sin(53*x))*(1+Math.min(1, inputLevel*9)*Math.sin(17*x+performance.now()/120)));
    pen.globalAlpha = .25+.75*Math.sqrt(a);
    pen.beginPath();
    pen.moveTo((x*.49+.5)*w,h/2-y);
    pen.lineTo((x*.49+.5)*w,h/2+y);
    pen.stroke();
  }
}
new ResizeObserver(draw).observe(canvas);
setInterval(()=>{if (stream && !muted) draw();},70);
draw();
