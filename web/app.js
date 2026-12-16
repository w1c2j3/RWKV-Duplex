(() => {
  const $ = (id) => document.getElementById(id);

  let pc = null;
  let dc = null;
  let localStream = null;
  let sessionId = null;
  let playbackTimer = null;
  let audioCtx = null;
  let speechRec = null;
  let playedOffsetBaseMs = 0;

  const bubbleMap = new Map(); // key: `${role}-${turnId}` -> DOM element

  const btnConnect = $("btnConnect");
  const btnMuteMic = $("btnMuteMic");
  const btnDisconnect = $("btnDisconnect");
  const btnReset = $("btnReset");
  let micMuted = false;
  const btnSendText = $("btnSendText");
  const btnBackchannel = $("btnBackchannel");
  const btnBargeIn = $("btnBargeIn");
  const btnClearLog = $("btnClearLog");
  const txtInput = $("txtInput");
  const chkPidGate = $("chkPidGate");
  const chkBrowserAsr = $("chkBrowserAsr");
  const rngNearfield = $("rngNearfield");
  const lblNearfield = $("lblNearfield");
  const remoteAudio = $("remoteAudio");
  const micNotice = $("micNotice");

  function micAccessIssue() {
    if (!window.isSecureContext) {
      return "当前页面不在安全上下文中，浏览器无法启用麦克风。远程访问请使用受信任的 HTTPS 或 SSH 端口转发，本机访问请用 localhost。";
    }
    if (typeof navigator.mediaDevices?.getUserMedia !== "function") {
      return "当前浏览器未提供麦克风接口，请在支持录音的浏览器中直接打开此页面。";
    }
    return "";
  }

  function showMicIssue(message) {
    micNotice.textContent = message;
    micNotice.hidden = !message;
    chkBrowserAsr.disabled = !!message;
    btnMuteMic.textContent = message ? "麦克风不可用" : "麦克风未连接";
  }

  function addLog(msg, cls = "") {
    const el = document.createElement("div");
    el.className = `log-line ${cls}`;
    const t = new Date().toLocaleTimeString("zh-CN", { hour12: false });
    el.textContent = `[${t}] ${msg}`;
    const box = $("eventLog");
    box.appendChild(el);
    box.scrollTop = box.scrollHeight;
  }

  function setFsmState(stateName) {
    document.querySelectorAll("#fsmPills .pill").forEach((pill) => {
      pill.classList.toggle("active", pill.dataset.state === stateName);
    });
  }

  function setConnectedUi(connected) {
    $("connDot").classList.toggle("connected", connected);
    btnConnect.disabled = connected;
    btnMuteMic.disabled = !connected || !localStream;
    btnDisconnect.disabled = !connected;
    btnReset.disabled = !connected;
    btnSendText.disabled = !connected;
    btnBackchannel.disabled = !connected;
    btnBargeIn.disabled = !connected;
  }

  function sendDc(obj) {
    if (dc && dc.readyState === "open") {
      dc.send(JSON.stringify(obj));
    }
  }

  function clearEmptyHint() {
    const hint = document.querySelector(".empty-hint");
    if (hint) hint.remove();
  }

  function upsertTranscript(ev) {
    clearEmptyHint();
    const key = `${ev.role}-${ev.turn_id}`;
    let el = bubbleMap.get(key);
    if (!el) {
      el = document.createElement("div");
      el.className = `bubble ${ev.role}`;
      el.innerHTML = `<div class="bubble-role"><span>${
        ev.role === "user" ? "用户" : "RWKV-7 助手"
      } #${ev.turn_id}</span><span class="b-status"></span></div><div class="b-body"></div><div class="b-extra"></div>`;
      $("transcriptList").appendChild(el);
      bubbleMap.set(key, el);
    }
    const body = el.querySelector(".b-body");
    body.innerHTML = "";

    const committed = document.createElement("span");
    committed.textContent = ev.committed_text || "";
    body.appendChild(committed);

    if (ev.speculative_text) {
      const spec = document.createElement("span");
      spec.className = "text-spec";
      spec.textContent = ev.speculative_text;
      body.appendChild(spec);
    }
    if (ev.discarded_text) {
      const disc = document.createElement("span");
      disc.className = "text-disc";
      disc.textContent = ev.discarded_text;
      body.appendChild(disc);
    }

    const status = el.querySelector(".b-status");
    status.textContent = ev.is_final ? "完成" : "流式中...";
    const list = $("transcriptList");
    list.scrollTop = list.scrollHeight;
  }

  function attachRollbackTag(ev) {
    const key = `assistant-${ev.turn_id}`;
    const el = bubbleMap.get(key);
    if (el) {
      const extra = el.querySelector(".b-extra");
      extra.innerHTML = `<span class="rb-tag">ROLLBACK snap=#${ev.target_snapshot_id} · played=${ev.played_ms}ms · DMA=${ev.restore_dma_ms}ms</span>`;
    }
  }

  function handleServerEvent(ev) {
    switch (ev.type) {
      case "session_info":
        $("modelBadge").textContent = `${ev.backend} · L${ev.num_layers}/C${ev.hidden_size}`;
        $("stackMeta").textContent =
          `VAD: ${ev.vad_backend}\nASR: ${ev.asr_backend}\nTTS: ${ev.tts_backend}\n` +
          `State Snapshot: ${(ev.state_bytes_per_slot / (1024 * 1024)).toFixed(2)} MB/slot · TimeSlice=${ev.timeslice_ms}ms`;
        chkPidGate.checked = Boolean(ev.pid_gate_enabled);
        if (ev.nearfield_rms_threshold != null) {
          rngNearfield.value = String(ev.nearfield_rms_threshold);
          lblNearfield.textContent = Number(ev.nearfield_rms_threshold).toFixed(3);
        }
        addLog(`已加载 ${ev.backend} (${ev.tts_backend})`, "info");
        break;

      case "state_transition":
        setFsmState(ev.new_state);
        updatePidBadge(ev.pid_frozen, ev.skipped_silence_frames);
        addLog(`FSM ${ev.prev_state} -> ${ev.new_state} (${ev.reason})`, "fsm");
        // Reset Chrome Web Speech interim buffer after server auto-endpoints LISTENING
        if (
          speechRec &&
          ev.prev_state === "LISTENING" &&
          (ev.new_state === "SPEAKING" || ev.new_state === "IDLE")
        ) {
          try { speechRec.abort(); } catch (_) {}
        }
        break;

      case "vad_telemetry":
        updatePidBadge(ev.pid_frozen, ev.skipped_silence_frames);
        const pct = Math.min(100, Math.round(ev.prob * 100));
        $("vadMeter").style.width = `${pct}%`;
        $("vadProb").textContent = `${ev.prob.toFixed(2)} | rms ${ev.rms.toFixed(3)}`;
        break;

      case "transcript":
        upsertTranscript(ev);
        break;

      case "rollback":
        attachRollbackTag(ev);
        addLog(
          `ROLLBACK turn=#${ev.turn_id} snap=#${ev.target_snapshot_id} played=${ev.played_ms}ms DMA=${ev.restore_dma_ms}ms discarded="${ev.discarded_text}"`,
          "rb"
        );
        break;

      case "flush_audio":
        // Immediately mute/reset jitter tail on browser side during barge-in
        remoteAudio.muted = true;
        setTimeout(() => { remoteAudio.muted = false; }, 120);
        addLog(`FLUSH_AUDIO turn=#${ev.turn_id} (${ev.reason})`, "rb");
        break;

      case "latency_metrics":
        if (ev.ttfa_ms != null) $("mTtfa").textContent = `${ev.ttfa_ms} ms`;
        if (ev.barge_in_ms != null) $("mBargeIn").textContent = `${ev.barge_in_ms} ms`;
        if (ev.rwkv_decode_ms_per_tok != null) $("mDecode").textContent = `${ev.rwkv_decode_ms_per_tok} ms/tok`;
        if (ev.ring_capture_ms != null) $("mCapture").textContent = `${ev.ring_capture_ms} ms`;
        if (ev.ring_restore_ms != null) $("mRestore").textContent = `${ev.ring_restore_ms} ms`;
        $("mRingSlots").textContent = `${ev.ring_used_slots} / ${ev.ring_capacity}`;
        if (ev.vram_used_mb != null && ev.vram_total_mb != null) {
          $("mVram").textContent = `${ev.vram_used_mb} / ${ev.vram_total_mb} MB`;
        }
        break;
    }
  }

  function updatePidBadge(frozen, skipped) {
    const el = $("pidStatus");
    el.textContent = frozen ? "FROZEN" : "ACTIVE";
    el.className = `pid-badge ${frozen ? "frozen" : "active"}`;
    $("pidSkipped").textContent = `skipped ${skipped} silence frames`;
  }

  function startBrowserAsr() {
    const SpeechRecognition = window.SpeechRecognition || window.webkitSpeechRecognition;
    if (!SpeechRecognition) {
      addLog("当前浏览器不支持 Web Speech API，请使用本地 Zipformer 或文本输入。", "rb");
      chkBrowserAsr.checked = false;
      return;
    }
    speechRec = new SpeechRecognition();
    speechRec.lang = "zh-CN";
    speechRec.continuous = true;
    speechRec.interimResults = true;
    speechRec.onresult = (event) => {
      for (let i = event.resultIndex; i < event.results.length; i++) {
        const res = event.results[i];
        const text = res[0].transcript.trim();
        if (text) {
          sendDc({ type: "browser_asr", text, is_final: res.isFinal, from_mic: true });
        }
      }
    };
    speechRec.onend = () => {
      if (chkBrowserAsr.checked && pc) {
        try { speechRec.start(); } catch (_) {}
      }
    };
    speechRec.start();
    addLog("浏览器 Web Speech 辅助识别已启动", "info");
  }

  function stopBrowserAsr() {
    if (speechRec) {
      try { speechRec.onend = null; speechRec.stop(); } catch (_) {}
      speechRec = null;
    }
  }

  async function requestMicrophone() {
    const issue = micAccessIssue();
    if (issue) {
      showMicIssue(issue);
      return null;
    }
    showMicIssue("");
    try {
      addLog("正在请求麦克风权限 (AEC/NS/AGC)...", "info");
      return await navigator.mediaDevices.getUserMedia({
        audio: {
          channelCount: 1,
          sampleRate: 48000,
          echoCancellation: true,
          noiseSuppression: true,
          autoGainControl: true,
        },
      });
    } catch (err) {
      const reasons = {
        NotAllowedError: "麦克风访问被拒绝，请检查浏览器的网站权限和系统录音权限，允许后重新连接。",
        NotFoundError: "未找到麦克风，请连接音频输入设备后重新连接。",
        NotReadableError: "无法读取麦克风，请检查系统输入设备及其他程序的占用情况后重新连接。",
      };
      showMicIssue(reasons[err.name] || `无法启用麦克风（${err.message}）。`);
      return null;
    }
  }

  async function connect() {
    btnConnect.disabled = true;
    btnConnect.textContent = "正在连接 WebRTC...";
    micMuted = false;
    localStream = await requestMicrophone();
    if (localStream) {
      btnMuteMic.textContent = "麦克风: 开";
      addLog("麦克风已就绪", "info");
    } else {
      addLog(`${micNotice.textContent} 将使用文字输入。`, "rb");
    }

    pc = new RTCPeerConnection({ iceServers: [] });
    pc.oniceconnectionstatechange = () => {
      addLog(`ICE 状态: ${pc.iceConnectionState}`, "fsm");
      if (pc.iceConnectionState === "failed") {
        addLog("WebRTC ICE 连接失败，请检查防火墙或本地代理设置。", "rb");
      }
    };
    pc.onconnectionstatechange = () => {
      addLog(`PeerConnection 状态: ${pc.connectionState}`, "fsm");
      if (pc.connectionState === "failed" || pc.connectionState === "closed") {
        setConnectedUi(false);
        btnConnect.textContent = "开始 WebRTC 通话 (AEC)";
      }
    };

    dc = pc.createDataChannel("duplex-control");
    dc.onopen = () => {
      setConnectedUi(true);
      btnConnect.textContent = localStream ? "通话中 (WebRTC)" : "已连接（文字输入）";
      addLog(localStream ? "WebRTC 已就绪，可以使用语音或文字输入。" : "WebRTC 已就绪，仅支持文字输入。", "info");
      if (localStream && chkBrowserAsr.checked) startBrowserAsr();
    };
    dc.onclose = () => {
      addLog("DataChannel 已关闭", "rb");
    };
    dc.onerror = (e) => {
      addLog(`DataChannel 错误: ${e.message || e}`, "rb");
    };
    dc.onmessage = (evt) => {
      try {
        handleServerEvent(JSON.parse(evt.data));
      } catch (e) {
        console.error(e);
      }
    };

    pc.ontrack = (evt) => {
      if (evt.track.kind === "audio") {
        remoteAudio.srcObject = evt.streams[0] || new MediaStream([evt.track]);
        remoteAudio.play().catch(() => {});
      }
    };

    if (localStream) {
      localStream.getTracks().forEach((t) => pc.addTrack(t, localStream));
    } else {
      pc.addTransceiver("audio", { direction: "recvonly" });
    }

    const offer = await pc.createOffer();
    await pc.setLocalDescription(offer);

    // Wait for ICE gathering to finish (fast on localhost)
    await new Promise((resolve) => {
      if (pc.iceGatheringState === "complete") return resolve();
      const check = () => {
        if (pc.iceGatheringState === "complete") {
          pc.removeEventListener("icegatheringstatechange", check);
          resolve();
        }
      };
      pc.addEventListener("icegatheringstatechange", check);
      setTimeout(resolve, 1500);
    });

    const resp = await fetch("/api/offer", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        sdp: pc.localDescription.sdp,
        type: pc.localDescription.type,
      }),
    });
    if (!resp.ok) {
      throw new Error(`Offer failed: ${resp.status} ${await resp.text()}`);
    }
    const answer = await resp.json();
    sessionId = answer.session_id;
    await pc.setRemoteDescription({ sdp: answer.sdp, type: answer.type });
    addLog(`WebRTC 会话已建立 (session=${sessionId})`, "info");
  }

  async function disconnect() {
    stopBrowserAsr();
    if (playbackTimer) { clearInterval(playbackTimer); playbackTimer = null; }
    if (dc) { try { dc.close(); } catch (_) {} dc = null; }
    if (pc) { try { pc.close(); } catch (_) {} pc = null; }
    if (localStream) {
      localStream.getTracks().forEach((t) => t.stop());
      localStream = null;
      btnMuteMic.textContent = "麦克风未连接";
    }
    if (sessionId) {
      fetch(`/api/sessions/${sessionId}`, { method: "DELETE" }).catch(() => {});
      sessionId = null;
    }
    setConnectedUi(false);
    btnConnect.textContent = "开始 WebRTC 通话 (AEC)";
    setFsmState("IDLE");
    addLog("已挂断 WebRTC 会话");
  }

  btnConnect.addEventListener("click", () => {
    connect().catch((err) => {
      addLog(`连接失败: ${err.message}`, "rb");
      disconnect();
    });
  });
  btnDisconnect.addEventListener("click", () => disconnect());
  btnMuteMic.addEventListener("click", () => {
    if (!localStream) return;
    micMuted = !micMuted;
    localStream.getAudioTracks().forEach((t) => { t.enabled = !micMuted; });
    btnMuteMic.textContent = micMuted ? "麦克风: 静音" : "麦克风: 开";
    addLog(micMuted ? "已静音本地麦克风" : "已开启本地麦克风", "info");
  });
  btnReset.addEventListener("click", () => {
    bubbleMap.clear();
    $("transcriptList").innerHTML = "";
    sendDc({ type: "reset_session" });
    addLog("已请求重置 RWKV 会话状态", "info");
  });

  function sendInputText() {
    const val = txtInput.value.trim();
    if (!val) return;
    if (!dc || dc.readyState !== "open") {
      addLog("尚未建立 DataChannel 连接，请先点击“开始 WebRTC 通话”并等待通道就绪。", "rb");
      return;
    }
    txtInput.value = "";
    sendDc({ type: "text_turn", text: val });
  }

  btnSendText.addEventListener("click", sendInputText);
  txtInput.addEventListener("keydown", (e) => {
    if (e.key === "Enter") sendInputText();
  });

  btnBackchannel.addEventListener("click", () => {
    sendDc({ type: "browser_asr", text: "嗯，对", is_final: true, from_mic: false });
  });

  btnBargeIn.addEventListener("click", () => {
    const val = txtInput.value.trim();
    if (val) txtInput.value = "";
    sendDc({ type: "force_barge_in", text: val || null });
  });

  chkPidGate.addEventListener("change", () => {
    sendDc({ type: "toggle_pid_gate", enabled: chkPidGate.checked });
  });

  rngNearfield.addEventListener("input", () => {
    const v = Number(rngNearfield.value);
    lblNearfield.textContent = v.toFixed(3);
    sendDc({ type: "set_nearfield_rms", threshold: v });
  });

  chkBrowserAsr.addEventListener("change", () => {
    if (chkBrowserAsr.checked && pc && localStream) startBrowserAsr();
    else stopBrowserAsr();
  });

  btnClearLog.addEventListener("click", () => {
    $("eventLog").innerHTML = "";
  });

  showMicIssue(micAccessIssue());

  // Initial backend health check
  fetch("/api/health")
    .then((r) => r.json())
    .then((d) => {
      if (d.backend) {
        $("modelBadge").textContent = `${d.backend} · 就绪`;
      }
    })
    .catch(() => {});
})();
