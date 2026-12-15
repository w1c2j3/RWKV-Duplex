'use strict';
const $ = id => document.getElementById(id);
const paths = {
  chip:'M5 5h14v14H5z M9 9h6v6H9z M9 2v3m6-3v3M2 9h3m-3 6h3M9 19v3m6-3v3M19 9h3m-3 6h3',
  chat:'M21 12a9 9 0 0 1-13 8l-5 1 1-5a9 9 0 1 1 17-4Z M8 10h8m-8 4h5',
  dots:'M21 12a9 9 0 0 1-13 8l-5 1 1-5a9 9 0 1 1 17-4Z M8 12h.2m3.7 0h.2m3.7 0h.2',
  mic:'M9 5a3 3 0 0 1 6 0v7a3 3 0 0 1-6 0z M5 10v2a7 7 0 0 0 14 0v-2m-7 9v3m-3 0h6',
  off:'M3 3l18 18M9 5a3 3 0 0 1 6 0v5M9 9v3a3 3 0 0 0 5 2M5 10v2a7 7 0 0 0 12 5M19 10v2m-7 7v3m-3 0h6',
  volume:'M3 9h4l5-4v14l-5-4H3z M16 8q4 4 0 8m3-11q6 7 0 14',
  quiet:'M3 9h4l5-4v14l-5-4H3z M16 10l5 5m0-5-5 5',
  phone:'M2 14q10-10 20 0l-2 4-5-2v-3q-3-1-6 0v3l-5 2z',
  pause:'M7 6h3v12H7z M14 6h3v12h-3z',
  save:'M12 3v12m-5-5 5 5 5-5M4 16v4h16v-4',
  trash:'M3 6h18M9 6V3h6v3m-10 0 1 15h12l1-15M10 10v7m4-7v7',
};
function icon(svg, name) {
  svg.setAttribute('viewBox','0 0 24 24');
  svg.setAttribute('aria-hidden','true');
  svg.innerHTML = '<path d="' + paths[name] + '"/>';
}
document.querySelectorAll('[data-icon]').forEach(svg => icon(svg, svg.dataset.icon));
const bars = Array.from({length:12}, () => $('meter').appendChild(document.createElement('b')));
const log = $('log'), messages = $('messages');
let session = null, quiet = false, user = null, reply = null;
const clock = seconds => [Math.floor(seconds / 60), seconds % 60].map(n => String(n).padStart(2,'0')).join(':');

function status(title, hint) {
  if ($('status').textContent !== title) $('status').textContent = title;
  if ($('hint').textContent !== hint) $('hint').textContent = hint;
}
function scrollEnd() {
  log.scrollTop = log.scrollHeight;
  $('latest').hidden = true;
}
log.onscroll = () => { $('latest').hidden = log.scrollHeight - log.clientHeight - log.scrollTop < 50; };
$('latest').onclick = scrollEnd;
function message(kind) {
  const follow = $('latest').hidden;
  $('empty').hidden = true;
  $('save').disabled = $('reset').disabled = false;
  const row = document.createElement('article');
  row.className = kind + ' draft';
  row.innerHTML = '<div class="meta"><strong></strong><span></span><em></em></div><p></p>';
  row.querySelector('strong').textContent = kind === 'user' ? '你' : kind === 'notice' ? '系统提示' : 'RWKV';
  row.querySelector('span').textContent = $('timer').textContent;
  messages.appendChild(row);
  if (follow) scrollEnd();
  return row;
}
function write(row, text, final) {
  row.querySelector('p').textContent = text;
  if (final) row.classList.remove('draft');
  if ($('latest').hidden) scrollEnd();
  return final ? null : row;
}
function endDraft(row, label) {
  if (!row) return;
  row.classList.remove('draft');
  row.querySelector('em').textContent = label;
}
function refresh(s) {
  if (!s.ready || s.pending) return;
  const speaking = s.playing.size > 0;
  $('interrupt').disabled = !speaking && !s.generating && !s.ttsActive && !reply;
  $('asr').textContent = s.muted ? '转录已暂停' : user ? '正在转录…' : '实时转录已开启';
  if ($('asr_only').checked && !s.muted) status('仅转录', '正在识别语音，不会生成回复');
  else if (speaking) status('RWKV 正在说话', s.muted ? '麦克风已关闭' : '直接说话即可打断回复');
  else if (s.ttsActive) status('正在合成语音…', '可以随时打断回复');
  else if (s.generating) status('正在思考…', '正在生成回复');
  else if (s.muted) status('麦克风已关闭', '打开麦克风即可继续对话');
  else if (user) status('正在听你说', '停顿片刻后，RWKV 会接着回答');
  else status('正在聆听', '说点什么吧，随时可以打断我');
}
function silence(s) {
  for (const node of s.playing) node.stop();
  s.playing.clear();
  s.next = 0;
  s.output = 0;
}
function play(s, buffer) {
  const samples = new Float32Array(buffer);
  let peak = 0;
  for (const value of samples) peak = Math.max(peak, Math.abs(value));
  s.output = peak;
  if (peak < 1e-4) return;
  const ctx = s.ctx, source = ctx.createBufferSource();
  source.buffer = ctx.createBuffer(1, samples.length, 24000);
  source.buffer.copyToChannel(samples, 0);
  source.connect(s.gain);
  if (s.next < ctx.currentTime) s.next = ctx.currentTime + 0.035;
  s.playing.add(source);
  source.onended = () => {
    s.playing.delete(source);
    if (session === s) refresh(s);
  };
  source.start(s.next);
  s.next += source.buffer.duration;
  refresh(s);
}
function receive(s, data) {
  if (typeof data !== 'string') {
    if (!s.pending) play(s, data);
    return;
  }
  const msg = JSON.parse(data);
  if (msg.ready) {
    clearTimeout(s.timeout);
    s.ready = true;
    $('raw').textContent = $('final').textContent = '—';
    tune();
    if (messages.childElementCount) {
      const divider = document.createElement('div');
      divider.className = 'divider';
      divider.innerHTML = '<span>新对话</span>';
      messages.appendChild(divider);
      scrollEnd();
    }
    $('timer').textContent = '00:00';
    s.started = performance.now();
    document.body.classList.add('live');
    $('connection').textContent = '已连接';
    $('mute').disabled = false;
    s.timer = setInterval(() => $('timer').textContent = clock(Math.floor((performance.now()-s.started)/1000)), 1000);
    refresh(s);
    return;
  }
  if (msg.tuning) {
    $('searchMode').textContent = msg.search ? '联网工具已启用' : '离线模式';
    return;
  }
  if (s.pending) {
    if (!msg[s.pending]) return;
    if (msg.reset) clearLog();
    s.pending = null;
    s.generating = s.ttsActive = false;
    refresh(s);
    return;
  }
  if (msg.fade_out) {
    silence(s);
    endDraft(reply, '已打断');
    reply = null;
  }
  if (!$('panel').hidden) {
    $('db').value = msg.input_db;
    $('level').textContent = '输入 ' + msg.input_db + ' dBFS';
    $('vad').textContent = msg.voiced ? '检测到声音' : msg.silence_ms ? '停顿 ' + msg.silence_ms + ' ms' : '等待语音';
    $('route').textContent = msg.route;
    if (msg.candidate != null) $('raw').textContent = msg.candidate || '—';
    if (msg.asr_final) $('final').textContent = msg.asr;
  }
  if (msg.asr_discard && user) {
    user.remove();
    user = null;
    if (!messages.childElementCount) clearLog();
  }
  if (msg.asr) user = write(user || message('user'), msg.asr, msg.asr_final);
  if (msg.preview) {
    reply ||= message('assistant');
    write(reply, reply.querySelector('p').textContent + msg.preview, false);
  }
  if (msg.text) reply = write(reply || message('assistant'), msg.text, true);
  s.generating = msg.generating;
  s.ttsActive = msg.tts_active;
  if (Number.isFinite(msg.lat_ms)) $('latency').textContent = '帧耗时　' + msg.lat_ms.toFixed(1) + ' ms';
  if (msg.error) {
    endDraft(reply, '未完成');
    reply = null;
    write(message('notice'), msg.error, true);
  }
  refresh(s);
}
function switchButton(id, active, name, label) {
  const button = $(id);
  button.setAttribute('aria-pressed', active);
  button.title = (active ? '打开' : '关闭') + label;
  button.setAttribute('aria-label', button.title);
  icon(button.firstElementChild, name);
}
function finish(s, title, hint) {
  if (s !== session) return;
  session = null;
  $('searchMode').textContent = '尚未连接';
  $('db').value = -70;
  $('level').textContent = '输入 — dBFS';
  $('vad').textContent = '等待音频';
  $('route').textContent = '';
  clearTimeout(s.timeout);
  clearInterval(s.timer);
  silence(s);
  s.socket?.close();
  s.capture?.disconnect();
  s.stream?.getTracks().forEach(track => track.stop());
  s.ctx?.close();
  endDraft(user,'未定稿');
  endDraft(reply,'未完成');
  user = reply = null;
  $('start').hidden = false;
  $('stop').hidden = true;
  $('mute').disabled = $('interrupt').disabled = true;
  switchButton('mute', false, 'mic', '麦克风');
  $('input').textContent = '麦克风';
  $('asr').textContent = '实时转录待机';
  $('latency').textContent = '帧耗时　— ms';
  $('connection').textContent = '未连接';
  document.body.classList.remove('live');
  status(title, hint);
}
$('start').onclick = async () => {
  if (!isSecureContext) return status('需要安全连接','请使用受信任的 HTTPS 地址，或通过 SSH 转发到 localhost');
  if (!navigator.mediaDevices?.getUserMedia || !window.AudioWorkletNode)
    return status('无法采集音频','请在新版 Chrome、Edge、Firefox 或 Safari 中打开');
  const s = session = {playing:new Set(), next:0, input:0, output:0, muted:false};
  $('start').hidden = true;
  $('stop').hidden = false;
  $('connection').textContent = '连接中';
  status('等待麦克风授权','请在浏览器提示中允许使用麦克风');
  try {
    const ctx = s.ctx = new AudioContext();
    const stream = await navigator.mediaDevices.getUserMedia({audio:{
      channelCount:1, echoCancellation:true, noiseSuppression:true, autoGainControl:true
    }});
    if (s !== session) return stream.getTracks().forEach(track => track.stop());
    s.stream = stream;
    stream.getAudioTracks()[0].onended = () => finish(s, '麦克风已断开', '请检查输入设备后重新连接');
    status('连接中…', '正在准备语音服务');
    s.timeout = setTimeout(() => finish(s, '连接超时','请检查网络或语音服务'), 15000);
    await Promise.all([ctx.resume(), ctx.audioWorklet.addModule('/assets/capture.js')]);
    if (s !== session) return;
    s.gain = ctx.createGain();
    s.gain.gain.value = quiet ? 0 : 1;
    s.gain.connect(ctx.destination);
    const socket = s.socket = new WebSocket((location.protocol === 'https:' ? 'wss://' : 'ws://') + location.host + '/ws/audio?ui=1');
    socket.binaryType = 'arraybuffer';
    socket.onclose = event => {
      if (event.code === 1013) finish(s,'已有对话正在进行','请先结束其他页面中的语音对话，再重新连接');
      else finish(s,'连接已断开','请检查网络或语音服务后重试');
    };
    socket.onmessage = event => { if (s === session) receive(s, event.data); };
    const capture = s.capture = new AudioWorkletNode(ctx, 'capture', {numberOfOutputs:0, channelCount:1, channelCountMode:'explicit'});
    ctx.createMediaStreamSource(stream).connect(capture);
    capture.port.onmessage = ({data}) => {
      if (!s.ready || s !== session || socket.readyState !== WebSocket.OPEN) return;
      if (s.muted) data.fill(0);
      let energy = 0;
      for (const value of data) energy += value * value;
      s.input = Math.sqrt(energy / data.length);
      if (socket.bufferedAmount < 51200 && !s.pending) socket.send(data.buffer);
    };
  } catch (e) {
    const hints = {
      NotAllowedError:'请在浏览器的网站设置和系统隐私设置中允许麦克风',
      NotFoundError:'请检查客户端电脑是否已连接麦克风',
      NotReadableError:'请检查麦克风是否被其他程序独占'
    };
    finish(s,'音频启动失败',hints[e.name] || e.message);
  }
};
$('stop').onclick = () => finish(session, '对话已结束', '记录已保留，重新开始将使用新的对话记忆');
window.addEventListener('pagehide', () => { if (session) $('stop').click(); });
$('mute').onclick = () => {
  const s = session;
  s.muted = !s.muted;
  s.stream.getAudioTracks()[0].enabled = !s.muted;
  switchButton('mute',s.muted,s.muted ? 'off' : 'mic','麦克风');
  $('input').textContent = s.muted ? '已静音' : '麦克风';
  refresh(s);
};
$('sound').onclick = () => {
  quiet = !quiet;
  if (session?.gain) session.gain.gain.value = quiet ? 0 : 1;
  switchButton('sound',quiet,quiet ? 'quiet' : 'volume','扬声器');
};
function command(cmd) {
  const s = session;
  if (!s?.ready || s.pending || s.socket.readyState !== WebSocket.OPEN) return;
  silence(s);
  endDraft(reply,'已打断');
  reply = null;
  s.pending = cmd === 'reset' ? 'reset' : 'interrupted';
  $('interrupt').disabled = true;
  s.socket.send(JSON.stringify({cmd}));
}
$('interrupt').onclick = () => command('interrupt');
function clearLog() {
  $('raw').textContent = $('final').textContent = '—';
  messages.replaceChildren();
  $('empty').hidden = false;
  $('latest').hidden = true;
  $('save').disabled = $('reset').disabled = true;
  user = reply = null;
}
const dialog = document.querySelector('dialog');
$('reset').onclick = () => { dialog.returnValue = ''; dialog.showModal(); };
dialog.onclose = () => {
  if (dialog.returnValue !== 'clear') return;
  if (session?.ready) command('reset');
  else clearLog();
};
$('save').onclick = () => {
  const lines = [...messages.children].map(row => [...row.querySelectorAll('strong,span,em,p')].map(e=>e.textContent).filter(Boolean).join('  '));
  const link = document.createElement('a');
  link.href = URL.createObjectURL(new Blob([lines.join('\n\n')], {type:'text/plain;charset=utf-8'}));
  link.download = 'RWKV-' + Date.now() + '.txt';
  link.click();
  setTimeout(() => URL.revokeObjectURL(link.href),1000);
};

// A ribbon of phase-shifted curves follows microphone and playback levels.
const canvas = document.querySelector('canvas'), pen = canvas.getContext('2d');
const reduce = matchMedia('(prefers-reduced-motion: reduce)');
let level = 0, last = 0;
function draw(now) {
  requestAnimationFrame(draw);
  if (now - last < (reduce.matches ? 150 : 33)) return;
  last = now;
  const input = Math.min(1, (session?.input || 0) * 9);
  level += (Math.max(input, session?.output || 0) - level) * .28;
  bars.forEach((bar,i) => bar.classList.toggle('on',i < input*12));
  const ratio = Math.min(devicePixelRatio,2);
  const w = canvas.clientWidth, h = canvas.clientHeight;
  if (canvas.width !== Math.round(w*ratio) || canvas.height !== Math.round(h*ratio)) {
    canvas.width = Math.round(w*ratio);
    canvas.height = Math.round(h*ratio);
    pen.setTransform(ratio,0,0,ratio,0,0);
  }
  pen.clearRect(0,0,w,h);
  const t = reduce.matches ? 0 : now * (session?.ready ? .0016 : .00055);
  const grad = pen.createLinearGradient(0,0,w,0);
  ['#51caff00','#5ed8ff','#8d8aff','#be87ff','#f297ed','#eb85ff00'].forEach((c,i)=>grad.addColorStop(i/5,c));
  pen.strokeStyle = grad;
  for(let j=0;j<52;j++){
    const a = j/51;
    pen.globalAlpha = .15 + .52*Math.pow(Math.abs(2*a-1),4);
    pen.lineWidth = .85;
    pen.beginPath();
    for(let x=0;x<=w;x+=2){
      const u = x/w, k = (u-.5)*Math.PI;
      const edge = Math.cos(k)**2;
      const wave = Math.sin(k*3.1+t+3.9*a) + .36*Math.cos(k*5.7-t*.8+a*2);
      const y = h*(.5+edge*(wave*(.215+.14*level)+.16*(a-.5)));
      pen.lineTo(x,y);
    }
    pen.stroke();
  }
}
requestAnimationFrame(draw);


const sliders = [...document.querySelectorAll('#panel input[type=range]')];
function tune() {
  const settings = {asr_only:$('asr_only').checked};
  for (const slider of sliders) {
    settings[slider.id] = slider.valueAsNumber;
    slider.previousElementSibling.textContent = slider.value + (slider.id.endsWith('_db') ? ' dBFS' : ' ms');
  }
  if (session?.ready && session.socket.readyState === WebSocket.OPEN) {
    session.socket.send(JSON.stringify({cmd:'tune', settings}));
  }
}
$('debug').onclick = () => {
  $('panel').hidden = !$('panel').hidden;
  $('debug').setAttribute('aria-expanded', !$('panel').hidden);
};
$('panel').oninput = event => {
  if (event.target === $('asr_only') && event.target.checked && session?.ready) {
    command('interrupt');
  }
  tune();
};
$('defaults').onclick = () => {
  sliders.forEach(slider => slider.value = slider.defaultValue);
  $('asr_only').checked = false;
  tune();
};
if (new URLSearchParams(location.search).get('debug') === '1') $('debug').click();
tune();
