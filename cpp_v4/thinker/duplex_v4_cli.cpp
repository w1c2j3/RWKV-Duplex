#include "audio/sensevoice_hip.hpp"
#include "common/content_shard_format.hpp"
#include "common/ctrl_shard_format.hpp"
#include "thinker/ctrl_head_ops.hpp"
#include "thinker/dual_state_engine.hpp"

#include "rwkv/bf16_training/runtime.hpp"
#include "rwkv/inference/rwkv_tokenizer.hpp"
#include "rwkv/io/fingerprint.hpp"
#include "rwkv/io/pth_archive.hpp"
#include "rwkv/io/pth_tensor.hpp"
#include "rwkv/runtime/rwkv_adapter.hpp"
#include "rwkv/runtime/rwkv_server_backend.hpp"
#include "rwkv_quantized.hpp"
#include <filesystem>

#include <json/json.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

struct WavAudio {
  int sample_rate = 0;
  int channels = 0;
  std::vector<std::vector<float>> ch_pcm;
};

WavAudio load_wav_pcm(const std::string& path) {
  std::ifstream f(path, std::ios::binary | std::ios::ate);
  if (!f) throw std::runtime_error("Cannot open WAV: " + path);
  const auto end_pos = f.tellg();
  if (end_pos < 12) throw std::runtime_error("WAV file too small: " + path);
  const uint64_t file_size = static_cast<uint64_t>(end_pos);
  f.seekg(0, std::ios::beg);

  char riff[12];
  f.read(riff, 12);
  if (!f || std::memcmp(riff, "RIFF", 4) != 0 || std::memcmp(riff + 8, "WAVE", 4) != 0) {
    throw std::runtime_error("Not a RIFF/WAVE file: " + path);
  }
  uint16_t audio_fmt = 0, num_ch = 0, bits_per_sample = 0;
  uint32_t sample_rate = 0;
  std::vector<uint8_t> raw_data;
  while (f) {
    char cid[4];
    uint32_t csize = 0;
    f.read(cid, 4);
    f.read(reinterpret_cast<char*>(&csize), 4);
    if (!f) break;
    const auto cur_pos = f.tellg();
    const uint64_t rem_bytes =
        (cur_pos >= 0 && static_cast<uint64_t>(cur_pos) <= file_size)
            ? (file_size - static_cast<uint64_t>(cur_pos))
            : 0ULL;
    if (std::memcmp(cid, "fmt ", 4) == 0) {
      if (csize > rem_bytes) throw std::runtime_error("Truncated WAV fmt chunk: " + path);
      std::vector<uint8_t> fmt(csize);
      if (csize > 0) f.read(reinterpret_cast<char*>(fmt.data()), csize);
      if (csize >= 16) {
        std::memcpy(&audio_fmt, fmt.data() + 0, 2);
        std::memcpy(&num_ch, fmt.data() + 2, 2);
        std::memcpy(&sample_rate, fmt.data() + 4, 4);
        std::memcpy(&bits_per_sample, fmt.data() + 14, 2);
      }
    } else if (std::memcmp(cid, "data", 4) == 0) {
      const size_t to_read = static_cast<size_t>(std::min<uint64_t>(csize, rem_bytes));
      raw_data.resize(to_read);
      if (to_read > 0) {
        f.read(reinterpret_cast<char*>(raw_data.data()), static_cast<std::streamsize>(to_read));
        raw_data.resize(static_cast<size_t>(std::max<std::streamsize>(0, f.gcount())));
      }
      break;
    } else {
      if (csize > rem_bytes) break;
      f.seekg(static_cast<std::streamoff>(csize), std::ios::cur);
    }
    if ((csize & 1u) != 0u) f.seekg(1, std::ios::cur);
  }
  if (num_ch == 0 || sample_rate == 0 || raw_data.empty()) {
    throw std::runtime_error("Empty/corrupt WAV: " + path);
  }
  if (!((audio_fmt == 1 && bits_per_sample == 16) || (audio_fmt == 3 && bits_per_sample == 32))) {
    throw std::runtime_error("Unsupported WAV format (fmt=" + std::to_string(audio_fmt) +
                             ", bits=" + std::to_string(bits_per_sample) + "): " + path);
  }
  const size_t bps = static_cast<size_t>(bits_per_sample / 8);
  const size_t frames = raw_data.size() / (bps * static_cast<size_t>(num_ch));
  if (frames == 0) {
    throw std::runtime_error("WAV has zero complete PCM frames: " + path);
  }
  WavAudio out;
  out.sample_rate = static_cast<int>(sample_rate);
  out.channels = static_cast<int>(num_ch);
  out.ch_pcm.assign(num_ch, std::vector<float>(frames, 0.0f));
  if (audio_fmt == 1 && bits_per_sample == 16) {
    for (size_t i = 0; i < frames; ++i) {
      for (int c = 0; c < num_ch; ++c) {
        const size_t off = (i * static_cast<size_t>(num_ch) + static_cast<size_t>(c)) * 2;
        const uint16_t u = static_cast<uint16_t>(raw_data[off]) |
                           (static_cast<uint16_t>(raw_data[off + 1]) << 8);
        out.ch_pcm[c][i] = static_cast<float>(static_cast<int16_t>(u)) * (1.0f / 32768.0f);
      }
    }
  } else {
    for (size_t i = 0; i < frames; ++i) {
      for (int c = 0; c < num_ch; ++c) {
        float v = 0.0f;
        std::memcpy(&v, raw_data.data() + (i * static_cast<size_t>(num_ch) + static_cast<size_t>(c)) * 4, 4);
        out.ch_pcm[c][i] = v;
      }
    }
  }
  return out;
}

std::vector<float> resample_to_16k(const std::vector<float>& src, int sr) {
  if (sr <= 0) {
    throw std::invalid_argument("resample_to_16k: sample_rate must be > 0");
  }
  if (src.empty() || sr == 16000) return src;
  if (sr == 48000) {
    // 3-tap anti-alias decimation matching duplex_extract_ctrl & duplex_extract_content bit-for-bit!
    const size_t n = src.size() / 3;
    std::vector<float> dst(n);
    for (size_t i = 0; i < n; ++i) {
      const size_t j = i * 3;
      dst[i] = 0.25f * src[j] + 0.50f * src[j + 1] + 0.25f * src[j + 2];
    }
    return dst;
  }
  const double ratio = 16000.0 / static_cast<double>(sr);
  const size_t n = static_cast<size_t>(std::floor(static_cast<double>(src.size()) * ratio));
  std::vector<float> dst(n);
  for (size_t i = 0; i < n; ++i) {
    const double p = static_cast<double>(i) / ratio;
    const size_t i0 = std::min(src.size() - 1, static_cast<size_t>(p));
    const size_t i1 = std::min(src.size() - 1, i0 + 1);
    const float frac = static_cast<float>(p - static_cast<double>(i0));
    dst[i] = src[i0] * (1.0f - frac) + src[i1] * frac;
  }
  return dst;
}

std::vector<std::string> load_sv_tokens(const std::string& path) {
  std::vector<std::string> toks;
  std::ifstream f(path);
  std::string line;
  while (std::getline(f, line)) {
    const size_t sp = line.rfind(' ');
    if (sp == std::string::npos) continue;
    const std::string tok = line.substr(0, sp);
    const int id = std::stoi(line.substr(sp + 1));
    if (id >= 0) {
      if (static_cast<size_t>(id) >= toks.size()) toks.resize(id + 1);
      toks[id] = tok;
    }
  }
  return toks;
}

std::string detokenize_sv(const std::vector<int32_t>& ids, const std::vector<std::string>& toks) {
  std::string out;
  for (int32_t id : ids) {
    if (id < 0 || static_cast<size_t>(id) >= toks.size()) continue;
    const std::string& t = toks[id];
    if (t.empty() || (t.size() >= 4 && t.compare(0, 2, "<|") == 0)) continue;
    out += t;
  }
  // Replace SentencePiece U+2581 ('\xe2\x96\x81') with space
  const std::string sp = "\xe2\x96\x81";
  size_t pos = 0;
  while ((pos = out.find(sp, pos)) != std::string::npos) {
    out.replace(pos, sp.size(), " ");
    pos += 1;
  }
  return out;
}

int run_ctc_check(const std::string& sv_st,
                  const std::string& sv_tokens_path,
                  const std::string& wav_path,
                  double start_sec,
                  double end_sec,
                  int channel) {
  v4::SenseVoiceHipEncoder enc(sv_st, 4);
  const auto toks = load_sv_tokens(sv_tokens_path);
  const auto wav = load_wav_pcm(wav_path);
  if (channel < 0 || channel >= wav.channels) channel = 0;
  auto pcm = resample_to_16k(wav.ch_pcm[channel], wav.sample_rate);
  size_t s0 = static_cast<size_t>(std::max(0.0, start_sec) * 16000.0);
  size_t s1 = (end_sec > start_sec) ? static_cast<size_t>(end_sec * 16000.0) : pcm.size();
  s0 = std::min(s0, pcm.size());
  s1 = std::min(s1, pcm.size());
  std::vector<float> clip(pcm.begin() + s0, pcm.begin() + s1);

  const auto t0 = std::chrono::steady_clock::now();
  const auto lfr = enc.extract_lfr_16k(clip.data(), clip.size());
  int emo_id = 0;
  const auto ids = enc.decode_full_lfr_ctc_ids(lfr, &emo_id);
  const auto t1 = std::chrono::steady_clock::now();
  const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
  const std::string emo_tok = (emo_id >= 0 && static_cast<size_t>(emo_id) < toks.size()) ? toks[emo_id] : "?";
  std::printf("[ctc-check] wav=%s ch=%d [%.2fs..%.2fs] lfr=%zu latency=%.2fms emo=%s text=%s\n",
              wav_path.c_str(), channel, start_sec, double(s1) / 16000.0,
              lfr.size(), ms, emo_tok.c_str(), detokenize_sv(ids, toks).c_str());
  return 0;
}

int run_golden_test(const v4::DualStateConfig& cfg) {
  std::printf("\n========== [V4 DUAL-STATE GOLDEN E2E TEST] ==========\n");
  v4::DualStateDuplexEngine eng(cfg);

  // Turn 1: Real-time weather query -> verify pristine v3-merged emits native DSH `<tool_call>`!
  auto t1 = eng.run_content_turn("帮我查一下成都明天的天气怎么样", 160, 0.2f);
  std::printf("[Turn 1] prefill=%.1fms decode=%.1fms (%d toks) is_tool=%d tool=%s args=%s\n",
              t1.prefill_ms, t1.decode_ms, t1.generated_tokens,
              t1.is_tool_call ? 1 : 0, t1.tool_name.c_str(), t1.tool_args_json.c_str());
  std::printf("  think:  %s\n", t1.think_text.c_str());
  if (!t1.is_tool_call) {
    std::printf("  spoken: [%s] %s\n", t1.emotion_tag.c_str(), t1.spoken_text.c_str());
  }
  // Abort Turn 1 before playing anything (simulating immediate barge-in!)
  eng.finalize_or_abort_turn(/*aborted=*/true);
  const float p1 = eng.verify_confirmed_state_parity();
  std::printf("  [Parity after Turn 1 abort] max_abs_diff=%.8f (confirmed_turns=%zu)\n",
              p1, eng.confirmed_history().size());

  // Turn 2: Casual March 7th chat -> test out-of-order ACK ignored + partial contiguous ACK commit on barge-in!
  auto t2 = eng.run_content_turn("先别查成都天气了，直接给我推荐一下重庆晚上有什么好玩的和好吃的吧", 200, 0.45f);
  std::printf("[Turn 2] prefill=%.1fms decode=%.1fms (%d toks) emo=[%s] segs=%zu\n",
              t2.prefill_ms, t2.decode_ms, t2.generated_tokens,
              t2.emotion_tag.c_str(), t2.segments.size());
  for (const auto& s : t2.segments) {
    std::printf("  seg[%d]: %s\n", s.seg_idx, s.text.c_str());
  }
  // Out-of-order ACK for seg 2 MUST NOT advance before seg 0!
  bool ooo = eng.confirm_played(t2.turn_id, 2);
  bool ack0 = eng.confirm_played(t2.turn_id, 0);
  std::printf("  ACK test: ooo(seg2)=%d (expected 0), ack(seg0)=%d (expected 1)\n",
              ooo ? 1 : 0, ack0 ? 1 : 0);
  // Interrupt right after seg 0 played (seg 1..end NOT played -> MUST NOT enter S_confirmed!)
  eng.finalize_or_abort_turn(/*aborted=*/true);
  const float p2 = eng.verify_confirmed_state_parity();
  std::printf("  [Parity after Turn 2 partial commit] max_abs_diff=%.8f (confirmed_turns=%zu, committed=\"%s\")\n",
              p2, eng.confirmed_history().size(),
              eng.confirmed_history().empty() ? "" : eng.confirmed_history().back().confirmed_assistant_text.c_str());

  // Turn 3: Follow-up pronoun resolution ("那个城市" -> should refer to Chongqing, NOT aborted Chengdu!)
  auto t3 = eng.run_content_turn("那那个城市最适合拍照打卡的地方是哪里呀", 180, 0.45f);
  std::printf("[Turn 3] prefill=%.1fms decode=%.1fms (%d toks) is_tool=%d emo=[%s]\n",
              t3.prefill_ms, t3.decode_ms, t3.generated_tokens,
              t3.is_tool_call ? 1 : 0, t3.emotion_tag.c_str());
  std::printf("  think:  %s\n", t3.think_text.c_str());
  std::printf("  spoken: %s\n", t3.spoken_text.c_str());
  for (const auto& s : t3.segments) eng.confirm_played(t3.turn_id, s.seg_idx);
  eng.finalize_or_abort_turn(/*aborted=*/false);
  const float p3 = eng.verify_confirmed_state_parity();
  std::printf("  [Parity after Turn 3 full commit] max_abs_diff=%.8f (confirmed_turns=%zu)\n",
              p3, eng.confirmed_history().size());

  const bool pass = (t1.is_tool_call && t1.tool_name == "web_search") &&
                    (!ooo && ack0) &&
                    (p1 == 0.0f && p2 == 0.0f && p3 == 0.0f) &&
                    (!t3.is_tool_call && !t3.spoken_text.empty());
  std::printf("========== [GOLDEN E2E RESULT: %s] ==========\n\n", pass ? "PASS" : "CHECK");
  return pass ? 0 : 1;
}

int run_wav_eval(const v4::DualStateConfig& cfg,
                 const std::string& wav_path,
                 const std::string& json_path) {
  std::printf("\n========== [V4 STREAMING WAV EVAL] ==========\n");
  v4::DualStateDuplexEngine eng(cfg);
  const auto wav = load_wav_pcm(wav_path);
  if (wav.channels < 2) throw std::runtime_error("Need stereo SmoothConv WAV");

  Json::Value root;
  {
    std::ifstream jf(json_path);
    Json::CharReaderBuilder rb;
    std::string errs;
    if (!Json::parseFromStream(rb, jf, &root, &errs)) {
      throw std::runtime_error("JSON parse error: " + errs);
    }
  }

  // Evaluate perspective ch0 = user, ch1 = agent
  const auto user_16k = resample_to_16k(wav.ch_pcm[0], wav.sample_rate);
  const auto agent_16k = resample_to_16k(wav.ch_pcm[1], wav.sample_rate);
  const size_t total = std::min(user_16k.size(), agent_16k.size());
  const size_t chunk = 1280;  // 80ms @ 16kHz

  std::vector<double> ctrl_lat_ms;
  int trig_tc = 0, trig_bi = 0, ign_bc = 0;
  int pred_cnt[v4::kNumCtrlClasses]{};

  for (size_t pos = 0; pos + chunk <= total; pos += chunk) {
    // Check agent speaking RMS on ch1
    double a_e = 0.0;
    for (size_t i = 0; i < chunk; ++i) a_e += double(agent_16k[pos + i]) * agent_16k[pos + i];
    const float a_rms = static_cast<float>(std::sqrt(a_e / double(chunk)));
    const v4::AgentState ag = (a_rms >= 0.015f) ? v4::kAgentSpeaking : v4::kAgentSilent;

    const auto dec = eng.push_audio_16k(user_16k.data() + pos, chunk, ag);
    if (dec.ctrl_ms > 0.0) {
      ctrl_lat_ms.push_back(dec.ctrl_ms);
      pred_cnt[static_cast<int>(dec.action)]++;
      if (dec.triggered_turn_complete) ++trig_tc;
      if (dec.triggered_barge_in) ++trig_bi;
      if (dec.ignored_backchannel) ++ign_bc;
    }
  }

  std::sort(ctrl_lat_ms.begin(), ctrl_lat_ms.end());
  const double p50 = ctrl_lat_ms.empty() ? 0.0 : ctrl_lat_ms[ctrl_lat_ms.size() / 2];
  const double p95 = ctrl_lat_ms.empty() ? 0.0 : ctrl_lat_ms[(ctrl_lat_ms.size() * 95) / 100];
  std::printf("[wav-eval] file=%s dur=%.1fs steps=%zu | S_ctrl p50=%.2fms p95=%.2fms\n",
              wav_path.c_str(), double(total) / 16000.0, ctrl_lat_ms.size(), p50, p95);
  std::printf("  class_preds: IDLE=%d KEEP=%d TC=%d BC=%d BARGE=%d\n",
              pred_cnt[0], pred_cnt[1], pred_cnt[2], pred_cnt[3], pred_cnt[4]);
  std::printf("  arbiter_events: turn_complete=%d barge_in=%d ignored_backchannel=%d\n",
              trig_tc, trig_bi, ign_bc);
  return 0;
}

}  // namespace

int run_ood_parity(const v4::DualStateConfig& cfg) {
  std::printf("\n========== [V4 S_CONTENT 20-PROMPT OOD VOICE PARITY TEST] ==========\n");
  v4::DualStateDuplexEngine eng(cfg);

  struct Case {
    const char* prompt;
    bool expect_tool;
  };
  const Case cases[] = {
      // 10 real-time / verifiable external facts -> expect web_search tool call
      {"帮我查一下北京明天的天气和气温", true},
      {"上海迪士尼明天开园时间是几点", true},
      {"查一下今天国际金价多少钱一克", true},
      {"Python现在最新的稳定版本号是多少", true},
      {"查一下北京故宫博物院门票需要提前几天预约", true},
      {"帮我看看2026年春节是几月几号", true},
      {"查一下最近高铁北京南站到上海虹桥最快要几个小时", true},
      {"今天美元兑人民币汇率大概是多少", true},
      {"帮我查一下崩坏星穹铁道最新版本的名字是什么", true},
      {"查一下杭州西湖雷峰塔门票多少钱", true},
      // 10 greetings / casual chat / photography / advice / unavailable sensor -> direct spoken reply
      {"嗨三月七，早上好呀", false},
      {"今天加班好累啊，感觉整个人都快散架了", false},
      {"给我两个用手机拍逆光人像的小技巧吧", false},
      {"周末想在家里放松一下，你有什么好建议吗", false},
      {"帮我看看我手机现在的电量还剩多少", false},
      {"谢谢你刚才帮我出主意，心情好多了", false},
      {"去海边拍照穿什么颜色的衣服比较出片", false},
      {"我有点睡不着，跟我随便聊两句吧", false},
      {"能不能帮我直接打开我家客厅的空调", false},
      {"如果去成都玩两天，你更推荐慢节奏逛吃还是暴走景点", false},
  };

  int route_ok = 0, format_ok = 0, total_direct = 0;
  for (int i = 0; i < 20; ++i) {
    eng.reset_session();
    auto out = eng.run_content_turn(cases[i].prompt, 160, 0.25f);
    const bool r_ok = (out.is_tool_call == cases[i].expect_tool) &&
                      (!cases[i].expect_tool || out.tool_name == "web_search");
    if (r_ok) ++route_ok;

    bool f_ok = true;
    if (!cases[i].expect_tool) {
      ++total_direct;
      const std::string& s = out.spoken_text;
      const bool no_md = (s.find("http") == std::string::npos) &&
                         (s.find("**") == std::string::npos) &&
                         (s.find("```") == std::string::npos) &&
                         (s.find("[S1]") == std::string::npos) &&
                         (!s.empty());
      f_ok = no_md && !out.is_tool_call;
      if (f_ok) ++format_ok;
    }
    std::printf("[%02d/20] exp_tool=%d got_tool=%d(%s) emo=[%s] %s | %s\n",
                i + 1, cases[i].expect_tool ? 1 : 0, out.is_tool_call ? 1 : 0,
                out.is_tool_call ? out.tool_name.c_str() : "-",
                out.emotion_tag.c_str(),
                (r_ok && f_ok) ? "PASS" : "FAIL",
                out.is_tool_call ? out.tool_args_json.c_str() : out.spoken_text.c_str());
    std::fflush(stdout);
  }
  std::printf("========== [OOD PARITY: route=%d/20 spoken_clean=%d/%d] ==========\n\n",
              route_ok, format_ok, total_direct);
  return (route_ok >= 19 && format_ok >= 9) ? 0 : 1;
}

int run_fix_miss_fp(const std::string& miss_pth, const std::string& base_pth) {
  if (miss_pth.empty() || base_pth.empty()) {
    throw std::invalid_argument("fix-miss-fp requires --ctrl-miss/--content-miss and --model");
  }
  auto pkg_in = rwkv7_miss::load_package(miss_pth);
  Json::Value m = pkg_in->manifest;
  m["base_fingerprint"] = llm_infer::is_quantized_archive(base_pth)
                              ? rwkv7_miss::source_fingerprint(base_pth)
                              : rwkv7_miss::fingerprint_file(base_pth);
  const std::string tmp = miss_pth + ".repack";
  std::error_code ec;
  std::filesystem::remove(tmp, ec);
  rwkv7_miss::save_adapter_pth(tmp, m, pkg_in->tensors, pkg_in->data);
  // Verify load_package passes 100% (both MiSS and NoRA)!
  auto pkg = rwkv7_miss::load_package(tmp);
  std::filesystem::rename(tmp, miss_pth);
  std::printf("[fix-miss-fp] Repacked & verified %s (method=%s, tensors=%zu, fp=%s)\n",
              miss_pth.c_str(), pkg->manifest["method"].asCString(),
              pkg->tensors.size(), pkg->base.substr(0, 16).c_str());
  return 0;
}

int run_shard_eval(const v4::DualStateConfig& cfg, const std::string& shard_path) {
  std::printf("\n========== [V4 PRODUCTION INFERENCE SHARD EVAL & THRESHOLD CALIBRATION] ==========\n");
  auto ds = v4::read_ctrl_shard(shard_path);
  std::printf("[shard-eval] Loaded %s: seqs=%zu steps=%zu hop=%ums\n",
              shard_path.c_str(), ds.seq_lengths.size(), ds.steps.size(), ds.header.hop_lfr * 60);

  struct ScopedEvalStream {
    cudaStream_t s = nullptr;
    ~ScopedEvalStream() {
      if (s) (void)cudaStreamDestroy(s);
    }
  } stream_guard;
  rwkv_bf16_training::gpu_check(cudaStreamCreateWithFlags(&stream_guard.s, cudaStreamNonBlocking), "eval stream");
  cudaStream_t stream = stream_guard.s;

#ifndef _WIN32
  if (cfg.gpu_embedding) {
    setenv("RWKV_GPU_EMBEDDING", "1", 1);
    setenv("RWKV_HIP_GPU_EMB", "1", 1);
  } else {
    setenv("RWKV_GPU_EMBEDDING", "0", 1);
    setenv("RWKV_HIP_GPU_EMB", "0", 1);
  }
#endif
  rwkv7_server::ModelBackend backend(cfg.model_pth, /*use_wkv32=*/cfg.use_wkv32, /*chunk_load=*/true, cfg.cmix_sparse);
  v4::CtrlHeadConfig hcfg = v4::CtrlBranchModule::peek_pth_config(cfg.ctrl_adapter_pth);
  hcfg.model_dim = backend.hidden_size();
  if (cfg.ctrl_hidden_dim > 0) hcfg.hidden_dim = cfg.ctrl_hidden_dim;
  hcfg.use_emo_branch = cfg.use_emo_branch && hcfg.use_emo_branch;
  hcfg.use_prosody_branch = cfg.use_prosody_branch && hcfg.use_prosody_branch;
  hcfg.num_agent_states = std::max(hcfg.num_agent_states, v4::kNumAgentStates);
  hcfg.training_mode = false;
  v4::CtrlBranchModule ctrl(hcfg, 12345);
  ctrl.load_pth(cfg.ctrl_adapter_pth);

  std::shared_ptr<const rwkv7_miss::AdapterHandle> miss_handle;
  if (!cfg.ctrl_miss_pth.empty()) {
    auto pkg = rwkv7_miss::load_package(cfg.ctrl_miss_pth);
    miss_handle = std::make_shared<rwkv7_miss::AdapterHandle>(pkg, pkg->scale);
    std::printf("[shard-eval] Loaded S_ctrl-only MiSS adapter: %s (scale=%.2f, tensors=%zu)\n",
                cfg.ctrl_miss_pth.c_str(), pkg->scale, pkg->tensors.size());
  }

  const size_t N = ds.steps.size();
  std::vector<float> all_probs(N * v4::kNumCtrlClasses, 0.0f);

  rwkv_bf16_training::DeviceBuffer<bf16> d_ac, d_pr;
  rwkv_bf16_training::DeviceBuffer<float> d_pros;
  rwkv_bf16_training::DeviceBuffer<uint8_t> d_ag;
  rwkv_bf16_training::DeviceBuffer<half> d_z_f16, d_h_f16;
  rwkv_bf16_training::DeviceBuffer<float> d_l5;
  d_ac.resize(v4::kSvAcousticDim, "ev ac");
  d_pr.resize(v4::kSvPrefixDim, "ev pr");
  d_pros.resize(v4::kCtrlProsodyDim, "ev pros");
  d_ag.resize(1, "ev ag");
  d_z_f16.resize(backend.hidden_size(), "ev z");
  d_h_f16.resize(backend.hidden_size(), "ev h");
  d_l5.resize(v4::kNumCtrlClasses, "ev l5");
  rwkv7_server::DeviceLogits dummy_logits;

  const auto t0 = std::chrono::steady_clock::now();
  size_t off = 0;
  for (size_t si = 0; si < ds.seq_lengths.size(); ++si) {
    const size_t len = ds.seq_lengths[si];
    auto st = backend.create_state(1);
    if (miss_handle) {
      rwkv7_server::bind_adapter(st, miss_handle);
      backend.prepare_adapter(st);
    }
    for (size_t t = 0; t < len; ++t) {
      const size_t idx = off + t;
      const auto& rec = ds.steps[idx];
      rwkv_bf16_training::gpu_check(
          cudaMemcpyAsync(d_ac.p, rec.acoustic_bf16, sizeof(rec.acoustic_bf16), cudaMemcpyHostToDevice, stream), "ac");
      rwkv_bf16_training::gpu_check(
          cudaMemcpyAsync(d_pr.p, rec.prefix_bf16, sizeof(rec.prefix_bf16), cudaMemcpyHostToDevice, stream), "pr");
      rwkv_bf16_training::gpu_check(
          cudaMemcpyAsync(d_pros.p, rec.prosody, sizeof(rec.prosody), cudaMemcpyHostToDevice, stream), "pros");
      rwkv_bf16_training::gpu_check(
          cudaMemcpyAsync(d_ag.p, &rec.agent_state, 1, cudaMemcpyHostToDevice, stream), "ag");

      ctrl.forward_inputs_f16(stream, d_ac.p, d_pr.p, d_ag.p, 1, d_z_f16.p, false, false, d_pros.p);
      backend.forward_embeds(d_z_f16.p, 1, 1, /*apply_ln0=*/true, st, dummy_logits, d_h_f16.p, stream);
      ctrl.forward_head_from_f16(stream, d_h_f16.p, 1, d_l5.p);
      float l5[v4::kNumCtrlClasses]{};
      rwkv_bf16_training::gpu_check(
          cudaMemcpyAsync(l5, d_l5.p, sizeof(l5), cudaMemcpyDeviceToHost, stream), "l5");
      rwkv_bf16_training::gpu_check(cudaStreamSynchronize(stream), "sync");

      float mx = l5[0];
      for (int c = 1; c < v4::kNumCtrlClasses; ++c) mx = std::max(mx, l5[c]);
      float den = 0.0f;
      for (int c = 0; c < v4::kNumCtrlClasses; ++c) {
        all_probs[idx * v4::kNumCtrlClasses + c] = std::exp(l5[c] - mx);
        den += all_probs[idx * v4::kNumCtrlClasses + c];
      }
      for (int c = 0; c < v4::kNumCtrlClasses; ++c) {
        all_probs[idx * v4::kNumCtrlClasses + c] /= std::max(den, 1e-12f);
      }
    }
    off += len;
  }
  const double elapsed_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  std::printf("[shard-eval] Evaluated %zu steps in %.2fs (%.2f ms/step, pure FP16 inference path!)\n",
              N, elapsed_s, (elapsed_s * 1000.0) / std::max<size_t>(1, N));

  auto report_op = [&](const char* tag, float bc_mult, float tc_mult) {
    uint64_t conf[v4::kNumCtrlClasses][v4::kNumCtrlClasses]{};
    double loss_sum = 0.0, w_sum = 0.0;
    for (size_t i = 0; i < N; ++i) {
      const auto& rec = ds.steps[i];
      const int y = rec.label;
      if (y < 0 || y >= v4::kNumCtrlClasses || rec.weight <= 0.0f) continue;
      const float* p = all_probs.data() + i * v4::kNumCtrlClasses;
      loss_sum += double(rec.weight) * (-std::log(std::max(1e-12f, p[y])));
      w_sum += double(rec.weight);

      const bool ag_on = (rec.agent_state == v4::kAgentSpeaking ||
                          rec.agent_state == v4::kAgentSpeakingLate ||
                          rec.agent_state == v4::kAgentToolWait);
      float sc[v4::kNumCtrlClasses];
      for (int c = 0; c < v4::kNumCtrlClasses; ++c) sc[c] = p[c];
      sc[v4::kCtrlBackchannel] *= bc_mult;
      sc[v4::kCtrlTurnComplete] *= tc_mult;
      int pred = 0;
      float best = -1.0f;
      for (int c = 0; c < v4::kNumCtrlClasses; ++c) {
        const bool legal = (!ag_on && (c == 0 || c == 1 || c == 2)) ||
                           (ag_on && (c == 0 || c == 3 || c == 4));
        if (legal && sc[c] > best) {
          best = sc[c];
          pred = c;
        }
      }
      ++conf[y][pred];
    }
    double f1[v4::kNumCtrlClasses]{}, pr[v4::kNumCtrlClasses]{}, rc[v4::kNumCtrlClasses]{};
    double macro = 0.0;
    for (int c = 0; c < v4::kNumCtrlClasses; ++c) {
      uint64_t tp = conf[c][c], fp = 0, fn = 0;
      for (int k = 0; k < v4::kNumCtrlClasses; ++k) {
        if (k != c) {
          fp += conf[k][c];
          fn += conf[c][k];
        }
      }
      pr[c] = (tp + fp > 0) ? double(tp) / double(tp + fp) : 0.0;
      rc[c] = (tp + fn > 0) ? double(tp) / double(tp + fn) : 0.0;
      f1[c] = (pr[c] + rc[c] > 0) ? 2.0 * pr[c] * rc[c] / (pr[c] + rc[c]) : 0.0;
      if (c >= 1) macro += f1[c];
    }
    macro /= 4.0;
    uint64_t bc_tot = 0, kl_tot = 0;
    for (int k = 0; k < v4::kNumCtrlClasses; ++k) {
      bc_tot += conf[v4::kCtrlBackchannel][k];
      kl_tot += conf[v4::kCtrlKeepListening][k];
    }
    const double bc_fb = bc_tot ? double(conf[v4::kCtrlBackchannel][v4::kCtrlBargeIn]) / double(bc_tot) : 0.0;
    const double p_end = kl_tot ? double(conf[v4::kCtrlKeepListening][v4::kCtrlTurnComplete]) / double(kl_tot) : 0.0;
    std::printf("  %-18s | loss=%.4f macroF1=%.4f | KL=%.3f(R=%.3f) TC=%.3f(R=%.3f) BC=%.3f(R=%.3f) BI=%.3f(R=%.3f) | bc_fb=%.3f p_end=%.3f\n",
                tag, loss_sum / std::max(1.0, w_sum), macro,
                f1[1], rc[1], f1[2], rc[2], f1[3], rc[3], f1[4], rc[4], bc_fb, p_end);
  };

  report_op("raw (1.0x, 1.0x)", 1.0f, 1.0f);
  report_op("bc=2.0x, tc=1.0x", 2.0f, 1.0f);
  report_op("bc=3.0x, tc=1.0x", 3.0f, 1.0f);
  report_op("bc=4.0x, tc=1.2x", 4.0f, 1.2f);
  report_op("bc=5.0x, tc=0.8x", 5.0f, 0.8f);
  return 0;
}

uint64_t fnv1a_64_cli(const std::string& s) {
  uint64_t h = 14695981039346656037ULL;
  for (unsigned char c : s) {
    h ^= c;
    h *= 1099511628211ULL;
  }
  return h;
}

int run_benchmark_val(const v4::DualStateConfig& cfg,
                      const std::string& data_dir,
                      int max_files) {
  std::printf("\n========== [V4 DUAL-STATE vs V3 FIXED-RULE REAL HELD-OUT WAV BENCHMARK] ==========\n");
  std::vector<std::string> val_wavs;
  for (const auto& entry : std::filesystem::recursive_directory_iterator(data_dir)) {
    if (!entry.is_regular_file() || entry.path().extension() != ".wav") continue;
    const std::string stem = entry.path().stem().string();
    const auto pos = stem.find("_seg");
    const std::string key = (pos != std::string::npos) ? stem.substr(0, pos) : stem;
    if ((fnv1a_64_cli(key) % 10ULL) != 0ULL) continue;
    std::filesystem::path jp = entry.path();
    jp.replace_extension(".json");
    if (std::filesystem::exists(jp)) val_wavs.push_back(entry.path().string());
  }
  std::sort(val_wavs.begin(), val_wavs.end());
  if (static_cast<int>(val_wavs.size()) > max_files) val_wavs.resize(max_files);
  std::printf("[bench] Evaluating %zu strictly held-out SmoothConv stereo sessions (2 perspectives each)\n",
              val_wavs.size());

  v4::DualStateDuplexEngine eng(cfg);

  struct Utt {
    int ch = 0;
    double start = 0.0, end = 0.0;
    std::string turn;
    bool has_pause = false;
    bool is_interruption = false;
  };

  int pause_total = 0, v4_pause_held = 0, v3_pause_held = 0;
  int tc_total = 0, v4_tc_hit = 0;
  std::vector<double> v4_tc_lat_ms, v3_tc_lat_ms;
  int bc_total = 0, v4_bc_no_barge = 0, v3_bc_no_barge = 0;
  int bi_total = 0, v4_bi_hit = 0, v3_bi_hit = 0;
  int v4_soft_ducks = 0;
  std::vector<double> v4_bi_lat_ms, step_lat_ms;

  for (size_t fi = 0; fi < val_wavs.size(); ++fi) {
    const std::string wp = val_wavs[fi];
    std::string jp = wp.substr(0, wp.size() - 4) + ".json";
    const auto wav = load_wav_pcm(wp);
    if (wav.channels < 2) continue;

    Json::Value root;
    {
      std::ifstream jf(jp);
      Json::CharReaderBuilder rb;
      std::string errs;
      if (!Json::parseFromStream(rb, jf, &root, &errs)) continue;
    }
    std::vector<Utt> utts;
    for (const auto& item : root["instances"]) {
      Utt u;
      u.ch = item.get("channelIndex", 0).asInt();
      u.start = item.get("start", 0.0).asDouble();
      u.end = item.get("end", 0.0).asDouble();
      const auto& attr = item["attributes"];
      if (attr.isObject()) {
        u.turn = attr.get("turn", "").asString();
        for (const auto& o : attr["other_turn"]) {
          if (o.asString() == "pause") u.has_pause = true;
          if (o.asString() == "interruption") u.is_interruption = true;
        }
      }
      if (u.end > u.start + 0.05) utts.push_back(u);
    }
    std::sort(utts.begin(), utts.end(), [](const Utt& a, const Utt& b) { return a.start < b.start; });

    const auto c0 = resample_to_16k(wav.ch_pcm[0], wav.sample_rate);
    const auto c1 = resample_to_16k(wav.ch_pcm[1], wav.sample_rate);
    const size_t total = std::min(c0.size(), c1.size());
    const size_t chunk = 1280;  // 80ms

    for (int user_ch = 0; user_ch < 2; ++user_ch) {
      eng.reset_session();
      const auto& upcm = (user_ch == 0) ? c0 : c1;
      std::vector<Utt> u_list, a_list;
      for (const auto& u : utts) {
        if (u.ch == user_ch) u_list.push_back(u);
        else a_list.push_back(u);
      }

      // Stream audio and record exact event trigger timestamps
      std::vector<double> v4_tc_times, v4_bi_times;
      std::vector<double> v3_tc_times, v3_bi_times;
      bool v3_in_speech = false;
      double v3_sil = 0.0, v3_barge_active = 0.0;

      for (size_t pos = 0; pos + chunk <= total; pos += chunk) {
        const double t_now = static_cast<double>(pos + chunk) / 16000.0;
        bool ag_on = false;
        v4::AgentState ag_st = v4::kAgentSilent;
        for (const auto& a : a_list) {
          if (a.start <= t_now && a.end >= t_now - 0.12) {
            ag_on = true;
            const double dur = std::max(0.01, a.end - a.start);
            ag_st = ((t_now - a.start) >= 0.60 * dur) ? v4::kAgentSpeakingLate : v4::kAgentSpeaking;
            break;
          }
        }
        if (!ag_on && !v4_bi_times.empty() && (t_now - v4_bi_times.back()) <= 2.5) {
          ag_st = v4::kAgentPostBarge;
        }
        double e = 0.0;
        for (size_t i = 0; i < chunk; ++i) e += double(upcm[pos + i]) * upcm[pos + i];
        const float rms = static_cast<float>(std::sqrt(e / double(chunk)));

        // V3 baseline: fixed 640ms silence endpoint + 320ms energy barge-in
        if (!ag_on) {
          v3_barge_active = 0.0;
          if (rms >= 0.015f) { v3_in_speech = true; v3_sil = 0.0; }
          else if (v3_in_speech) {
            v3_sil += 0.08;
            if (v3_sil >= 0.64) { v3_tc_times.push_back(t_now); v3_in_speech = false; v3_sil = 0.0; }
          }
        } else {
          v3_in_speech = false; v3_sil = 0.0;
          if (rms >= 0.020f) {
            v3_barge_active += 0.08;
            if (v3_barge_active >= 0.32) { v3_bi_times.push_back(t_now); v3_barge_active = 0.0; }
          } else {
            v3_barge_active = 0.0;
          }
        }

        const auto dec = eng.push_audio_16k(upcm.data() + pos, chunk, ag_st);
        if (dec.ctrl_ms > 0.0) {
          step_lat_ms.push_back(dec.ctrl_ms);
          if (dec.soft_ducking) ++v4_soft_ducks;
        }
        if (dec.triggered_turn_complete) v4_tc_times.push_back(t_now);
        if (dec.triggered_barge_in) v4_bi_times.push_back(t_now);
      }

      auto has_event_in = [](const std::vector<double>& ts, double lo, double hi) {
        for (double t : ts) if (t >= lo && t <= hi) return true;
        return false;
      };
      auto first_event_in = [](const std::vector<double>& ts, double lo, double hi) -> double {
        for (double t : ts) if (t >= lo && t <= hi) return t;
        return -1.0;
      };

      // Score real ground-truth events!
      for (size_t i = 0; i < u_list.size(); ++i) {
        const auto& u = u_list[i];
        bool ag_during = false;
        for (const auto& a : a_list) {
          if (a.start < u.end && a.end > u.start) { ag_during = true; break; }
        }
        const double next_gap = (i + 1 < u_list.size()) ? (u_list[i + 1].start - u.end) : 999.0;

        if (!ag_during) {
          // 1. Mid-utterance hesitation pause (>=0.55s and <=1.6s before same user continues)
          if ((u.turn == "incomplete" || u.has_pause) && next_gap >= 0.55 && next_gap <= 1.6) {
            ++pause_total;
            if (!has_event_in(v4_tc_times, u.end - 0.1, u_list[i + 1].start - 0.05)) ++v4_pause_held;
            if (!has_event_in(v3_tc_times, u.end - 0.1, u_list[i + 1].start - 0.05)) ++v3_pause_held;
          }
          // 2. Real completed turn (followed by >= 1.0s silence before user speaks again)
          if (u.turn == "complete" && next_gap >= 1.0) {
            ++tc_total;
            const double t_v4 = first_event_in(v4_tc_times, u.end - 0.15, u.end + 2.2);
            if (t_v4 >= 0.0) {
              ++v4_tc_hit;
              v4_tc_lat_ms.push_back(std::max(0.0, (t_v4 - u.end) * 1000.0));
            }
            const double t_v3 = first_event_in(v3_tc_times, u.end - 0.15, u.end + 2.2);
            if (t_v3 >= 0.0) v3_tc_lat_ms.push_back(std::max(0.0, (t_v3 - u.end) * 1000.0));
          }
        } else {
          // Agent speaking -> backchannel vs true barge-in
          const double dur = u.end - u.start;
          if (u.turn == "backchannel") {
            ++bc_total;
            if (!has_event_in(v4_bi_times, u.start, u.end + 0.36)) ++v4_bc_no_barge;
            if (!has_event_in(v3_bi_times, u.start, u.end + 0.36)) ++v3_bc_no_barge;
          } else if ((u.is_interruption || u.turn == "complete" || u.turn == "incomplete") && dur >= 0.6) {
            ++bi_total;
            const double t_v4 = first_event_in(v4_bi_times, u.start, u.end + 0.36);
            if (t_v4 >= 0.0) {
              ++v4_bi_hit;
              v4_bi_lat_ms.push_back(std::max(0.0, (t_v4 - u.start) * 1000.0));
            }
            if (has_event_in(v3_bi_times, u.start, u.end + 0.36)) ++v3_bi_hit;
          }
        }
      }
    }
  }

  auto median = [](std::vector<double> v) -> double {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
  };
  auto p95 = [](std::vector<double> v) -> double {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    return v[(v.size() * 95) / 100];
  };

  std::printf("\n[BENCHMARK RESULTS: V4 Dual-State S_ctrl vs V3 Fixed-Rule Baseline]\n");
  std::printf("  1. Hesitation Pause Hold (0.55s-1.6s, n=%d):\n", pause_total);
  std::printf("     V3 fixed 640ms : %d/%d (%.1f%%)\n", v3_pause_held, pause_total,
              100.0 * v3_pause_held / std::max(1, pause_total));
  std::printf("     V4 S_ctrl      : %d/%d (%.1f%%)\n", v4_pause_held, pause_total,
              100.0 * v4_pause_held / std::max(1, pause_total));
  std::printf("  2. Turn-Complete Detection Latency (n=%d):\n", tc_total);
  std::printf("     V3 fixed 640ms : median=%.0fms (hits=%zu/%d)\n",
              median(v3_tc_lat_ms), v3_tc_lat_ms.size(), tc_total);
  std::printf("     V4 S_ctrl      : median=%.0fms (hits=%d/%d)\n",
              median(v4_tc_lat_ms), v4_tc_hit, tc_total);
  std::printf("  3. Backchannel Non-Interrupt Rate during Agent Speech (n=%d):\n", bc_total);
  std::printf("     V3 320ms RMS   : %d/%d (%.1f%%)\n", v3_bc_no_barge, bc_total,
              100.0 * v3_bc_no_barge / std::max(1, bc_total));
  std::printf("     V4 S_ctrl      : %d/%d (%.1f%%)\n", v4_bc_no_barge, bc_total,
              100.0 * v4_bc_no_barge / std::max(1, bc_total));
  std::printf("  4. Substantive Barge-In Recall & Latency (dur>=0.6s, n=%d):\n", bi_total);
  std::printf("     V3 320ms RMS   : %d/%d (%.1f%%)\n", v3_bi_hit, bi_total,
              100.0 * v3_bi_hit / std::max(1, bi_total));
  std::printf("     V4 S_ctrl      : %d/%d (%.1f%%), median_lat=%.0fms\n",
              v4_bi_hit, bi_total, 100.0 * v4_bi_hit / std::max(1, bi_total), median(v4_bi_lat_ms));
  std::printf("  5. Real-Time Streaming S_ctrl GPU Step Latency (steps=%zu, soft_ducks=%d):\n",
              step_lat_ms.size(), v4_soft_ducks);
  std::printf("     p50=%.2fms  p95=%.2fms\n\n", median(step_lat_ms), p95(step_lat_ms));
  return 0;
}

std::vector<float> b64_to_pcm_i16(const std::string& b64, int sample_rate = 16000) {
  if (sample_rate <= 0 || sample_rate > 192000) {
    throw std::invalid_argument("b64_to_pcm_i16: sample_rate must be in 1..192000");
  }
  constexpr size_t kMaxDurationSec = 120;
  const size_t max_in_samples = kMaxDurationSec * static_cast<size_t>(std::max(16000, sample_rate));
  const size_t max_in_bytes = max_in_samples * sizeof(int16_t);
  if ((b64.size() / 4) * 3 > max_in_bytes + 64) {
    throw std::invalid_argument("pcm_i16_b64 payload exceeds 120s maximum duration");
  }

  static const int8_t kDec[256] = {
      -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
      -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
      -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,62,-1,-1,-1,63,
      52,53,54,55,56,57,58,59,60,61,-1,-1,-1,-1,-1,-1,
      -1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9,10,11,12,13,14,
      15,16,17,18,19,20,21,22,23,24,25,-1,-1,-1,-1,-1,
      -1,26,27,28,29,30,31,32,33,34,35,36,37,38,39,40,
      41,42,43,44,45,46,47,48,49,50,51,-1,-1,-1,-1,-1,
      -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
      -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
      -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
      -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
      -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
      -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
      -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
      -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1
  };
  std::vector<uint8_t> bytes;
  bytes.reserve(std::min((b64.size() * 3) / 4, max_in_bytes));
  uint32_t val = 0;
  int valb = -8;
  for (unsigned char c : b64) {
    if (c == '=') break;
    const int8_t d = kDec[c];
    if (d < 0) continue;
    val = (val << 6) + static_cast<uint32_t>(d);
    valb += 6;
    if (valb >= 0) {
      if (bytes.size() >= max_in_bytes) {
        throw std::invalid_argument("pcm_i16_b64 decoded payload exceeds 120s maximum duration");
      }
      bytes.push_back(static_cast<uint8_t>((val >> valb) & 0xFF));
      valb -= 8;
    }
  }
  if ((bytes.size() & 1u) != 0u) {
    throw std::invalid_argument("pcm_i16_b64 decoded byte count is odd (invalid int16 PCM)");
  }
  const size_t n = bytes.size() / 2;
  std::vector<float> pcm(n);
  for (size_t i = 0; i < n; ++i) {
    const uint16_t u = static_cast<uint16_t>(bytes[i * 2]) |
                       (static_cast<uint16_t>(bytes[i * 2 + 1]) << 8);
    const int16_t s = static_cast<int16_t>(u);
    pcm[i] = static_cast<float>(s) * (1.0f / 32768.0f);
  }
  if (sample_rate != 16000) {
    pcm = resample_to_16k(pcm, sample_rate);
  }
  if (pcm.size() > kMaxDurationSec * 16000ULL) {
    throw std::invalid_argument("PCM payload exceeds 120s @ 16kHz limit");
  }
  return pcm;
}

Json::Value turn_output_to_json(const v4::DualStateDuplexEngine::TurnOutput& out) {
  Json::Value j(Json::objectValue);
  j["turn_id"] = static_cast<Json::UInt64>(out.turn_id);
  j["think_text"] = out.think_text;
  j["emotion_tag"] = out.emotion_tag;
  j["spoken_text"] = out.spoken_text;
  j["is_tool_call"] = out.is_tool_call;
  j["tool_name"] = out.tool_name;
  j["tool_args_json"] = out.tool_args_json;
  j["prefill_ms"] = out.prefill_ms;
  j["decode_ms"] = out.decode_ms;
  j["first_segment_ms"] = out.first_segment_ms;
  j["generated_tokens"] = out.generated_tokens;
  j["audio_tokens"] = out.audio_tokens;
  j["zero_asr"] = out.zero_asr;
  j["raw_output"] = out.raw_output;
  Json::Value segs(Json::arrayValue);
  for (const auto& s : out.segments) {
    Json::Value sj(Json::objectValue);
    sj["turn_id"] = static_cast<Json::UInt64>(s.turn_id);
    sj["seg_idx"] = s.seg_idx;
    sj["emotion"] = s.emotion;
    sj["text"] = s.text;
    segs.append(sj);
  }
  j["segments"] = segs;
  return j;
}

int run_serve_stdio(const v4::DualStateConfig& cfg) {
  v4::DualStateDuplexEngine eng(cfg);
  Json::StreamWriterBuilder wb;
  wb["indentation"] = "";
  Json::CharReaderBuilder rb;

  auto emit = [&](const Json::Value& v) {
    const std::string line = Json::writeString(wb, v);
    std::fwrite(line.data(), 1, line.size(), stdout);
    std::fputc('\n', stdout);
    std::fflush(stdout);
  };

  {
    Json::Value ready(Json::objectValue);
    ready["ready"] = true;
    ready["mode"] = "serve-stdio";
    ready["arbiter_v2"] = cfg.arbiter_v2;
    ready["sv_left_ctx_lfr"] = cfg.sv_left_ctx_lfr;
    ready["zero_asr_content"] = eng.has_zero_asr_content();
    ready["model_layers"] = eng.model_layers();
    ready["model_hidden_size"] = eng.model_hidden_size();
    const size_t sl = cfg.model_pth.find_last_of("/\\");
    const std::string mname = (sl == std::string::npos) ? cfg.model_pth : cfg.model_pth.substr(sl + 1);
    ready["model_name"] = mname;
    ready["quantized"] = (mname.size() >= 6 && mname.compare(mname.size() - 6, 6, ".rwkvq") == 0);
    ready["streaming_segments"] = true;
    ready["supports_system_prompt"] = true;
    ready["vram_used_mib"] = std::round(eng.gpu_vram_used_mib() * 10.0) / 10.0;
    ready["use_wkv32"] = cfg.use_wkv32;
    ready["offload_snapshot_states"] = cfg.offload_snapshot_states;
    emit(ready);
  }

  std::string line;
  while (std::getline(std::cin, line)) {
    if (line.empty()) continue;
    Json::Value req;
    std::string errs;
    std::istringstream iss(line);
    if (!Json::parseFromStream(rb, iss, &req, &errs) || !req.isObject()) {
      Json::Value resp(Json::objectValue);
      resp["ok"] = false;
      resp["error"] = v4::sanitize_utf8("invalid json: " + errs);
      emit(resp);
      continue;
    }
    const std::string cmd = req.get("cmd", "").asString();
    try {
      if (cmd == "quit") {
        Json::Value resp(Json::objectValue);
        resp["ok"] = true;
        emit(resp);
        break;
      } else if (cmd == "reset") {
        eng.reset_session();
        Json::Value resp(Json::objectValue);
        resp["ok"] = true;
        emit(resp);
      } else if (cmd == "set_system_prompt") {
        const std::string sp = req.get("system_prompt", "").asString();
        const auto t0 = std::chrono::steady_clock::now();
        eng.set_system_prompt(sp);
        Json::Value resp(Json::objectValue);
        resp["ok"] = true;
        resp["ms"] = std::chrono::duration<double, std::milli>(
                         std::chrono::steady_clock::now() - t0)
                         .count();
        emit(resp);
      } else if (cmd == "step") {
        const int ag = std::clamp(req.get("agent_state", 0).asInt(), 0, v4::kNumAgentStates - 1);
        const int sr = req.get("sample_rate", 16000).asInt();
        const auto pcm = b64_to_pcm_i16(req.get("pcm_i16_b64", "").asString(), sr);
        double e = 0.0;
        for (float x : pcm) e += double(x) * x;
        const double rms = pcm.empty() ? 0.0 : std::sqrt(e / double(pcm.size()));
        const auto dec = eng.push_audio_16k(
            pcm.data(), pcm.size(), static_cast<v4::AgentState>(ag));
        Json::Value resp(Json::objectValue);
        resp["ok"] = true;
        resp["action"] = static_cast<int>(dec.action);
        resp["ctrl_ms"] = dec.ctrl_ms;
        resp["rms"] = rms;
        resp["triggered_turn_complete"] = dec.triggered_turn_complete;
        resp["triggered_barge_in"] = dec.triggered_barge_in;
        resp["ignored_backchannel"] = dec.ignored_backchannel;
        resp["soft_ducking"] = dec.soft_ducking;
        resp["tts_gain"] = dec.tts_gain;
        Json::Value ps(Json::arrayValue);
        for (int c = 0; c < v4::kNumCtrlClasses; ++c) ps.append(dec.probs[c]);
        resp["probs"] = ps;
        emit(resp);
      } else if (cmd == "asr") {
        const int sr = req.get("sample_rate", 16000).asInt();
        const auto pcm = b64_to_pcm_i16(req.get("pcm_i16_b64", "").asString(), sr);
        const auto res = eng.transcribe_pcm_16k(pcm.data(), pcm.size());
        Json::Value resp(Json::objectValue);
        resp["ok"] = true;
        resp["text"] = res.text;
        resp["emotion"] = res.emotion;
        resp["ms"] = res.ms;
        emit(resp);
      } else if (cmd == "begin_turn") {
        const std::string text = req.get("user_text", "").asString();
        const int max_tok = req.get("max_tokens", 220).asInt();
        const float temp = req.get("temperature", 0.45).asFloat();
        const bool stream_mode = req.get("stream", false).asBool();
        const auto t_req = std::chrono::steady_clock::now();
        v4::DualStateDuplexEngine::SegmentCallback cb = nullptr;
        if (stream_mode) {
          cb = [&](const v4::SpokenSegment& seg) -> bool {
            Json::Value ev(Json::objectValue);
            ev["event"] = "segment";
            ev["turn_id"] = static_cast<Json::UInt64>(seg.turn_id);
            ev["seg_idx"] = seg.seg_idx;
            ev["emotion"] = seg.emotion;
            ev["text"] = seg.text;
            ev["elapsed_ms"] = std::chrono::duration<double, std::milli>(
                                   std::chrono::steady_clock::now() - t_req)
                                   .count();
            emit(ev);
            return true;
          };
        }
        const auto out = eng.run_content_turn(text, max_tok, temp, std::move(cb));
        Json::Value resp = turn_output_to_json(out);
        if (stream_mode) resp["event"] = "turn_done";
        resp["ok"] = true;
        emit(resp);
      } else if (cmd == "begin_turn_audio") {
        // Stage B True Zero-ASR: raw PCM -> SenseVoice continuous features -> ContentAudioProjector -> RWKV-7 S_content!
        const int sr = req.get("sample_rate", 16000).asInt();
        const auto pcm = b64_to_pcm_i16(req.get("pcm_i16_b64", "").asString(), sr);
        const int max_tok = req.get("max_tokens", 220).asInt();
        const float temp = req.get("temperature", 0.45).asFloat();
        const bool stream_mode = req.get("stream", false).asBool();
        const auto t_req = std::chrono::steady_clock::now();
        v4::DualStateDuplexEngine::SegmentCallback cb = nullptr;
        if (stream_mode) {
          cb = [&](const v4::SpokenSegment& seg) -> bool {
            Json::Value ev(Json::objectValue);
            ev["event"] = "segment";
            ev["turn_id"] = static_cast<Json::UInt64>(seg.turn_id);
            ev["seg_idx"] = seg.seg_idx;
            ev["emotion"] = seg.emotion;
            ev["text"] = seg.text;
            ev["elapsed_ms"] = std::chrono::duration<double, std::milli>(
                                   std::chrono::steady_clock::now() - t_req)
                                   .count();
            emit(ev);
            return true;
          };
        }
        const auto out = eng.run_content_turn_audio(pcm.data(), pcm.size(), max_tok, temp, std::move(cb));
        Json::Value resp = turn_output_to_json(out);
        if (stream_mode) resp["event"] = "turn_done";
        resp["ok"] = true;
        emit(resp);
      } else if (cmd == "tool_result") {
        const std::string tname = req.get("tool_name", "web_search").asString();
        const bool tok = req.get("ok", true).asBool();
        const std::string tres = req.get("result", "").asString();
        const int max_tok = req.get("max_tokens", 220).asInt();
        const float temp = req.get("temperature", 0.45).asFloat();
        const bool stream_mode = req.get("stream", false).asBool();
        const auto t_req = std::chrono::steady_clock::now();
        v4::DualStateDuplexEngine::SegmentCallback cb = nullptr;
        if (stream_mode) {
          cb = [&](const v4::SpokenSegment& seg) -> bool {
            Json::Value ev(Json::objectValue);
            ev["event"] = "segment";
            ev["turn_id"] = static_cast<Json::UInt64>(seg.turn_id);
            ev["seg_idx"] = seg.seg_idx;
            ev["emotion"] = seg.emotion;
            ev["text"] = seg.text;
            ev["elapsed_ms"] = std::chrono::duration<double, std::milli>(
                                   std::chrono::steady_clock::now() - t_req)
                                   .count();
            emit(ev);
            return true;
          };
        }
        const auto out = eng.continue_after_tool(tname, tok, tres, max_tok, temp, std::move(cb));
        Json::Value resp = turn_output_to_json(out);
        if (stream_mode) resp["event"] = "turn_done";
        resp["ok"] = true;
        emit(resp);
      } else if (cmd == "confirm_played") {
        const uint64_t tid = req.get("turn_id", 0).asUInt64();
        const int sidx = req.get("seg_idx", 0).asInt();
        Json::Value resp(Json::objectValue);
        resp["ok"] = true;
        resp["advanced"] = eng.confirm_played(tid, sidx);
        emit(resp);
      } else if (cmd == "finalize") {
        const bool aborted = req.get("aborted", false).asBool();
        const bool verify_parity = req.get("verify_parity", false).asBool();
        eng.finalize_or_abort_turn(aborted);
        const float pdiff = verify_parity ? eng.verify_confirmed_state_parity() : 0.0f;
        Json::Value resp(Json::objectValue);
        resp["ok"] = true;
        resp["confirmed_turns"] = static_cast<int>(eng.confirmed_history().size());
        resp["parity_diff"] = pdiff;
        Json::Value hist(Json::arrayValue);
        for (const auto& h : eng.confirmed_history()) {
          Json::Value hj(Json::objectValue);
          hj["turn_id"] = static_cast<Json::UInt64>(h.turn_id);
          hj["user"] = v4::sanitize_utf8(h.user_text);
          hj["assistant"] = v4::sanitize_utf8(h.confirmed_assistant_text);
          hist.append(hj);
        }
        resp["history"] = hist;
        emit(resp);
      } else {
        Json::Value resp(Json::objectValue);
        resp["ok"] = false;
        resp["cmd"] = v4::sanitize_utf8(cmd);
        resp["error"] = v4::sanitize_utf8("unknown cmd: " + cmd);
        emit(resp);
      }
    } catch (const std::exception& ex) {
      Json::Value resp(Json::objectValue);
      resp["ok"] = false;
      resp["cmd"] = v4::sanitize_utf8(cmd);
      resp["error"] = v4::sanitize_utf8(ex.what());
      emit(resp);
    }
  }
  return 0;
}

// UTF-8 codepoint splitter for exact Chinese CER% calculation (strips whitespace & punctuation)
std::vector<uint32_t> utf8_clean_chars(const std::string& s) {
  std::vector<uint32_t> out;
  size_t i = 0;
  while (i < s.size()) {
    uint32_t cp = 0;
    const unsigned char c = static_cast<unsigned char>(s[i]);
    if (c < 0x80) {
      cp = c;
      ++i;
    } else if ((c & 0xE0) == 0xC0 && i + 1 < s.size()) {
      cp = ((c & 0x1F) << 6) | (static_cast<unsigned char>(s[i + 1]) & 0x3F);
      i += 2;
    } else if ((c & 0xF0) == 0xE0 && i + 2 < s.size()) {
      cp = ((c & 0x0F) << 12) | ((static_cast<unsigned char>(s[i + 1]) & 0x3F) << 6) |
           (static_cast<unsigned char>(s[i + 2]) & 0x3F);
      i += 3;
    } else if ((c & 0xF8) == 0xF0 && i + 3 < s.size()) {
      cp = ((c & 0x07) << 18) | ((static_cast<unsigned char>(s[i + 1]) & 0x3F) << 12) |
           ((static_cast<unsigned char>(s[i + 2]) & 0x3F) << 6) |
           (static_cast<unsigned char>(s[i + 3]) & 0x3F);
      i += 4;
    } else {
      ++i;
      continue;
    }
    // Skip whitespace & common CJK/ASCII punctuation for standard AISHELL-1 CER scoring
    if (cp <= 0x20 || cp == 0x3000 || cp == 0x3001 || cp == 0x3002 || cp == 0xFF0C ||
        cp == 0xFF01 || cp == 0xFF1F || cp == 0xFF1A || cp == 0xFF1B || cp == ',' ||
        cp == '.' || cp == '!' || cp == '?' || cp == ':' || cp == ';' || cp == '"') {
      continue;
    }
    if (cp >= 'A' && cp <= 'Z') cp = cp - 'A' + 'a';
    out.push_back(cp);
  }
  return out;
}

int levenshtein_cp(const std::vector<uint32_t>& a, const std::vector<uint32_t>& b) {
  const size_t n = a.size(), m = b.size();
  std::vector<int> prev(m + 1), cur(m + 1);
  for (size_t j = 0; j <= m; ++j) prev[j] = static_cast<int>(j);
  for (size_t i = 1; i <= n; ++i) {
    cur[0] = static_cast<int>(i);
    for (size_t j = 1; j <= m; ++j) {
      const int cost = (a[i - 1] == b[j - 1]) ? 0 : 1;
      cur[j] = std::min({prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + cost});
    }
    std::swap(prev, cur);
  }
  return prev[m];
}

// Stage B Phase B1 Official Held-Out CER% Evaluation (100% ZERO CTC ASR!)
int run_cer_eval(const v4::DualStateConfig& cfg, const std::string& shard_path, int max_utts) {
  std::printf("\n========== [STAGE B ZERO-ASR CER EVAL: %s] ==========\n", shard_path.c_str());
  rwkv7_server::TrieTokenizer tok;
  if (tok.load(cfg.vocab_txt) != rwkv7_server::kTokenizerSuccess) {
    throw std::runtime_error("cer-eval: cannot load vocab " + cfg.vocab_txt);
  }
  v4::DualStateDuplexEngine eng(cfg);

  int stack_k = cfg.content_stack_k;
  if (stack_k <= 0 && !cfg.content_proj_pth.empty()) {
    stack_k = v4::ContentAudioProjector::peek_pth_config(cfg.content_proj_pth).stack_k;
  }
  if (stack_k <= 0) stack_k = 2;

  std::vector<v4::ContentSampleIndex> index;
  v4::index_content_shard(shard_path, 0, index, stack_k);
  std::ifstream sf(shard_path, std::ios::binary);
  const size_t N = (max_utts > 0) ? std::min(index.size(), static_cast<size_t>(max_utts)) : index.size();
  std::printf("[cer-eval] Evaluating %zu / %zu utterances (100%% ZERO CTC ASR, greedy T=0)...\n",
              N, index.size());

  uint64_t total_edits = 0, total_ref_chars = 0;
  size_t exact_matches = 0;
  const auto t0 = std::chrono::steady_clock::now();

  for (size_t i = 0; i < N; ++i) {
    const auto rec = v4::read_content_sample_at(sf, index[i].byte_offset);
    if (rec.turns.empty() || rec.turns[0].audio_frames < 2) continue;
    const auto& tr = rec.turns[0];

    std::string ref_text;
    for (int32_t tid : tr.target_tokens) {
      if (tid == 0 || tid == 261) break;
      ref_text += tok.decode(tid);
    }
    const std::string hyp_text = eng.dictate_zero_asr_from_features(
        tr.audio_bf16.data(), static_cast<int>(tr.audio_frames), 96);

    const auto r_cp = utf8_clean_chars(ref_text);
    const auto h_cp = utf8_clean_chars(hyp_text);
    const int ed = levenshtein_cp(r_cp, h_cp);
    total_edits += static_cast<uint64_t>(ed);
    total_ref_chars += static_cast<uint64_t>(r_cp.size());
    if (ed == 0) ++exact_matches;

    if (i < 12) {
      std::printf("  [%04zu] ed=%2d/%2zu | REF: %s | HYP: %s\n",
                  i, ed, r_cp.size(), ref_text.c_str(), hyp_text.c_str());
    }
    if ((i + 1) % 500 == 0 || i + 1 == N) {
      const double cer = 100.0 * double(total_edits) / std::max(1.0, double(total_ref_chars));
      const double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
      std::printf("[cer-eval %zu/%zu] running CER=%.2f%% exact=%.1f%% (%.1f ms/utt)\n",
                  i + 1, N, cer, 100.0 * double(exact_matches) / double(i + 1),
                  (el * 1000.0) / double(i + 1));
      std::fflush(stdout);
    }
  }
  const double cer = 100.0 * double(total_edits) / std::max(1.0, double(total_ref_chars));
  std::printf("========== [STAGE B ZERO-ASR CER RESULT: %.2f%% (edits=%llu / chars=%llu, exact=%zu/%zu)] ==========\n\n",
              cer, static_cast<unsigned long long>(total_edits),
              static_cast<unsigned long long>(total_ref_chars), exact_matches, N);
  return 0;
}

// Stage B 20-Prompt OOD Spoken Audio Test (100% ZERO CTC ASR!)
int run_ood_audio(const v4::DualStateConfig& cfg, const std::string& manifest_jsonl) {
  std::printf("\n========== [STAGE B ZERO-ASR OOD SPOKEN AUDIO TEST] ==========\n");
  v4::DualStateDuplexEngine eng(cfg);
  std::ifstream mf(manifest_jsonl);
  if (!mf) throw std::runtime_error("ood-audio: cannot open " + manifest_jsonl);
  Json::CharReaderBuilder rb;

  int total = 0, route_ok = 0, clean_ok = 0;
  std::string line;
  while (std::getline(mf, line)) {
    if (line.empty()) continue;
    Json::Value item;
    std::string errs;
    std::istringstream iss(line);
    if (!Json::parseFromStream(rb, iss, &item, &errs) || !item.isObject()) continue;
    const std::string wav_p = item.get("wav", "").asString();
    const bool expect_tool = item.get("expect_tool", false).asBool();
    const std::string label = item.get("label", wav_p).asString();

    eng.reset_session();
    const auto wav = load_wav_pcm(wav_p);
    const auto pcm = resample_to_16k(wav.ch_pcm[0], wav.sample_rate);
    const auto out = eng.run_content_turn_audio(pcm.data(), pcm.size(), 200, 0.25f);

    ++total;
    const bool r_ok = (out.is_tool_call == expect_tool) &&
                      (!expect_tool || out.tool_name == "web_search");
    const bool has_leak = (out.spoken_text.find("<think") != std::string::npos) ||
                          (out.spoken_text.find("<tool_call") != std::string::npos);
    const bool c_ok = !has_leak && (out.is_tool_call || !out.spoken_text.empty());
    if (r_ok) ++route_ok;
    if (c_ok) ++clean_ok;
    std::printf("  [%02d] %-14s exp_tool=%d got_tool=%d (%s) aud_tok=%d pre=%.0fms dec=%.0fms | %s\n",
                total, label.c_str(), expect_tool ? 1 : 0, out.is_tool_call ? 1 : 0,
                r_ok ? "OK" : "MISS", out.audio_tokens, out.prefill_ms, out.decode_ms,
                out.is_tool_call ? (out.tool_name + " " + out.tool_args_json).c_str()
                                 : ("[" + out.emotion_tag + "] " + out.spoken_text).c_str());
    std::fflush(stdout);
  }
  std::printf("========== [STAGE B ZERO-ASR OOD RESULT: route=%d/%d clean=%d/%d] ==========\n\n",
              route_ok, total, clean_ok, total);
  return (route_ok == total && clean_ok == total) ? 0 : 1;
}

// Stage B Zero-ASR Multi-Turn Audio-Embedding Rollback Golden Test
int run_golden_audio(const v4::DualStateConfig& cfg, const std::string& manifest_jsonl) {
  std::printf("\n========== [STAGE B ZERO-ASR GOLDEN AUDIO E2E TEST] ==========\n");
  v4::DualStateDuplexEngine eng(cfg);
  std::ifstream mf(manifest_jsonl);
  if (!mf) throw std::runtime_error("golden-audio: cannot open " + manifest_jsonl);
  Json::CharReaderBuilder rb;
  std::vector<std::string> wavs;
  std::string line;
  while (std::getline(mf, line)) {
    if (line.empty()) continue;
    Json::Value item;
    std::string errs;
    std::istringstream iss(line);
    if (Json::parseFromStream(rb, iss, &item, &errs) && item.isObject()) {
      wavs.push_back(item.get("wav", "").asString());
    }
  }
  if (wavs.size() < 3) throw std::runtime_error("golden-audio needs >= 3 WAV paths in JSONL");

  auto run_wav = [&](const std::string& wp, int max_tok, float temp) {
    const auto w = load_wav_pcm(wp);
    const auto pcm = resample_to_16k(w.ch_pcm[0], w.sample_rate);
    return eng.run_content_turn_audio(pcm.data(), pcm.size(), max_tok, temp);
  };

  auto t1 = run_wav(wavs[0], 160, 0.2f);
  std::printf("[Turn 1 Audio] aud_tok=%d pre=%.1fms dec=%.1fms is_tool=%d tool=%s args=%s\n",
              t1.audio_tokens, t1.prefill_ms, t1.decode_ms,
              t1.is_tool_call ? 1 : 0, t1.tool_name.c_str(), t1.tool_args_json.c_str());
  eng.finalize_or_abort_turn(/*aborted=*/true);
  const float p1 = eng.verify_confirmed_state_parity();
  std::printf("  [Parity after Turn 1 abort] max_abs_diff=%.8f (confirmed=%zu)\n",
              p1, eng.confirmed_history().size());

  auto t2 = run_wav(wavs[1], 200, 0.4f);
  if (t2.is_tool_call) {
    std::printf("[Turn 2 Audio -> Tool] aud_tok=%d pre=%.1fms dec=%.1fms tool=%s args=%s\n",
                t2.audio_tokens, t2.prefill_ms, t2.decode_ms,
                t2.tool_name.c_str(), t2.tool_args_json.c_str());
    t2 = eng.continue_after_tool(
        t2.tool_name, true,
        "重庆夜晚热门去处：洪崖洞民俗风貌区吊脚楼夜景灯光璀璨、南山一棵树观景台俯瞰渝中半岛、解放碑八一好吃街酸辣粉与老火锅、两江夜游游船。",
        200, 0.4f);
  }
  std::printf("[Turn 2 Audio] aud_tok=%d pre=%.1fms dec=%.1fms emo=[%s] segs=%zu\n",
              t2.audio_tokens, t2.prefill_ms, t2.decode_ms, t2.emotion_tag.c_str(), t2.segments.size());
  for (const auto& s : t2.segments) std::printf("  seg[%d]: %s\n", s.seg_idx, s.text.c_str());
  const bool ooo = eng.confirm_played(t2.turn_id, 2);
  const bool ack0 = eng.confirm_played(t2.turn_id, 0);
  eng.finalize_or_abort_turn(/*aborted=*/true);
  const float p2 = eng.verify_confirmed_state_parity();
  std::printf("  [Parity after Turn 2 partial audio-memory commit] max_abs_diff=%.8f ooo=%d ack0=%d\n",
              p2, ooo ? 1 : 0, ack0 ? 1 : 0);

  auto t3 = run_wav(wavs[2], 180, 0.4f);
  std::printf("[Turn 3 Audio] aud_tok=%d pre=%.1fms dec=%.1fms is_tool=%d emo=[%s]\n  spoken: %s\n",
              t3.audio_tokens, t3.prefill_ms, t3.decode_ms,
              t3.is_tool_call ? 1 : 0, t3.emotion_tag.c_str(), t3.spoken_text.c_str());
  for (const auto& s : t3.segments) eng.confirm_played(t3.turn_id, s.seg_idx);
  eng.finalize_or_abort_turn(/*aborted=*/false);
  const float p3 = eng.verify_confirmed_state_parity();
  std::printf("  [Parity after Turn 3 full audio-memory commit] max_abs_diff=%.8f (confirmed=%zu)\n",
              p3, eng.confirmed_history().size());

  const bool pass = (p1 == 0.0f && p2 == 0.0f && p3 == 0.0f) && (!ooo && ack0) &&
                    !t3.spoken_text.empty();
  std::printf("========== [STAGE B GOLDEN AUDIO RESULT: %s] ==========\n\n", pass ? "PASS" : "CHECK");
  return pass ? 0 : 1;
}

// Fast native C++/HIP teacher generator using pristine v3-merged for Phase B2 gold targets!
int run_teacher_gen(const v4::DualStateConfig& cfg,
                    const std::string& in_jsonl,
                    const std::string& out_jsonl) {
  v4::DualStateDuplexEngine eng(cfg);
  std::ifstream inf(in_jsonl);
  if (!inf) throw std::runtime_error("teacher-gen: cannot open " + in_jsonl);
  std::ofstream outf(out_jsonl, std::ios::trunc);
  if (!outf) throw std::runtime_error("teacher-gen: cannot create " + out_jsonl);

  Json::CharReaderBuilder rb;
  Json::StreamWriterBuilder wb;
  wb["indentation"] = "";

  size_t done = 0;
  const auto t0 = std::chrono::steady_clock::now();
  std::string line;
  while (std::getline(inf, line)) {
    if (line.empty()) continue;
    Json::Value req;
    std::string errs;
    std::istringstream iss(line);
    if (!Json::parseFromStream(rb, iss, &req, &errs) || !req.isObject()) continue;

    eng.reset_session();
    Json::Value out_rec = req;
    Json::Value gen_turns(Json::arrayValue);

    const auto& turns = req["turns"];
    for (Json::ArrayIndex ti = 0; ti < turns.size(); ++ti) {
      const auto& t = turns[ti];
      const std::string kind = t.get("kind", "user").asString();
      const float temp = t.get("temperature", 0.30).asFloat();
      const int max_tok = t.get("max_tokens", 200).asInt();

      v4::DualStateDuplexEngine::TurnOutput tout;
      if (kind == "tool_response") {
        tout = eng.continue_after_tool(
            t.get("tool_name", "web_search").asString(),
            t.get("ok", true).asBool(),
            t.get("result", "").asString(),
            max_tok, temp);
      } else {
        tout = eng.run_content_turn(t.get("text", "").asString(), max_tok, temp);
      }

      Json::Value gt = t;
      gt["raw_output"] = tout.raw_output;
      gt["think_text"] = tout.think_text;
      gt["emotion_tag"] = tout.emotion_tag;
      gt["spoken_text"] = tout.spoken_text;
      gt["is_tool_call"] = tout.is_tool_call;
      gt["tool_name"] = tout.tool_name;
      gt["tool_args_json"] = tout.tool_args_json;
      Json::Value segs(Json::arrayValue);
      for (const auto& s : tout.segments) segs.append(s.text);
      gt["segments"] = segs;
      gen_turns.append(gt);

      // Commit history if more user turns follow!
      const bool next_is_tool = (ti + 1 < turns.size()) &&
                                (turns[ti + 1].get("kind", "user").asString() == "tool_response");
      if (!next_is_tool) {
        const int ack_limit = t.get("partial_ack_segs", -1).asInt();
        const int n_seg = static_cast<int>(tout.segments.size());
        const int to_ack = (ack_limit >= 0) ? std::min(ack_limit, n_seg) : n_seg;
        for (int s = 0; s < to_ack; ++s) eng.confirm_played(tout.turn_id, s);
        eng.finalize_or_abort_turn(/*aborted=*/(ack_limit >= 0));
      }
    }
    out_rec["turns"] = gen_turns;
    const std::string out_line = Json::writeString(wb, out_rec);
    outf.write(out_line.data(), static_cast<std::streamsize>(out_line.size()));
    outf.put('\n');
    ++done;
    if (done % 100 == 0) {
      const double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
      std::printf("[teacher-gen] %zu dialogues generated (%.1f/s)\n", done, done / std::max(el, 1e-3));
      std::fflush(stdout);
    }
  }
  const double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  std::printf("[teacher-gen] COMPLETE: %zu dialogues in %.1fs\n", done, el);
  return 0;
}

int main(int argc, char** argv) {
  std::string mode = "golden";
  v4::DualStateConfig cfg;
  std::string wav_path, json_path, shard_path, data_dir, out_path;
  double start_sec = 0.0, end_sec = 10.0;
  int channel = 0, max_files = 12;
  bool cmix_sparse_explicit = false;

  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    auto need = [&](const char* f) -> std::string {
      if (i + 1 >= argc) throw std::runtime_error(std::string("Missing arg for ") + f);
      return argv[++i];
    };
    if (a == "--mode") mode = need("--mode");
    else if (a == "--model") cfg.model_pth = need("--model");
    else if (a == "--vocab") cfg.vocab_txt = need("--vocab");
    else if (a == "--sensevoice") cfg.sensevoice_st = need("--sensevoice");
    else if (a == "--sv-tokens") cfg.sv_tokens_txt = need("--sv-tokens");
    else if (a == "--ctrl-adapter") cfg.ctrl_adapter_pth = need("--ctrl-adapter");
    else if (a == "--ctrl-miss" || a == "--ctrl-nora") cfg.ctrl_miss_pth = need(a.c_str());
    else if (a == "--ctrl-hidden-dim") cfg.ctrl_hidden_dim = std::stoi(need("--ctrl-hidden-dim"));
    else if (a == "--content-proj") cfg.content_proj_pth = need("--content-proj");
    else if (a == "--content-miss" || a == "--content-nora") cfg.content_miss_pth = need(a.c_str());
    else if (a == "--content-stack-k") cfg.content_stack_k = std::stoi(need("--content-stack-k"));
    else if (a == "--content-hidden-dim") cfg.content_hidden_dim = std::stoi(need("--content-hidden-dim"));
    else if (a == "--wkv16") cfg.use_wkv32 = false;
    else if (a == "--gpu-embedding") cfg.gpu_embedding = true;
    else if (a == "--no-offload-snapshots") cfg.offload_snapshot_states = false;
    else if (a == "--no-sv-tp") cfg.load_sv_tp_encoders = false;
    else if (a == "--sys-prompt-file") {
      std::ifstream spf(need("--sys-prompt-file"));
      if (!spf) throw std::runtime_error("Cannot open --sys-prompt-file");
      std::ostringstream ss;
      ss << spf.rdbuf();
      cfg.system_prompt = ss.str();
    }
    else if (a == "--out") out_path = need("--out");
    else if (a == "--hop-lfr") cfg.hop_lfr = std::stoi(need("--hop-lfr"));
    else if (a == "--lookahead-lfr") cfg.lookahead_lfr = std::stoi(need("--lookahead-lfr"));
    else if (a == "--no-emo-branch") cfg.use_emo_branch = false;
    else if (a == "--no-prosody") cfg.use_prosody_branch = false;
    else if (a == "--soft-duck-gain") cfg.soft_duck_gain = std::stof(need("--soft-duck-gain"));
    else if (a == "--cmix-sparse") { cfg.cmix_sparse = need("--cmix-sparse"); cmix_sparse_explicit = true; }
    else if (a == "--wav") wav_path = need("--wav");
    else if (a == "--json") json_path = need("--json");
    else if (a == "--shard") shard_path = need("--shard");
    else if (a == "--data-dir") data_dir = need("--data-dir");
    else if (a == "--max-files") max_files = std::stoi(need("--max-files"));
    else if (a == "--bc-mult") cfg.bc_prob_mult = std::stof(need("--bc-mult"));
    else if (a == "--tc-mult") cfg.tc_prob_mult = std::stof(need("--tc-mult"));
    else if (a == "--tc-thresh") cfg.turn_complete_thresh = std::stof(need("--tc-thresh"));
    else if (a == "--barge-thresh") cfg.barge_in_thresh = std::stof(need("--barge-thresh"));
    else if (a == "--arbiter-v2") cfg.arbiter_v2 = true;
    else if (a == "--sv-left-ctx") cfg.sv_left_ctx_lfr = std::stoi(need("--sv-left-ctx"));
    else if (a == "--tc-fast") cfg.tc_fast_thresh = std::stof(need("--tc-fast"));
    else if (a == "--tc-confirm") cfg.tc_confirm_thresh = std::stof(need("--tc-confirm"));
    else if (a == "--min-tc-sil") cfg.min_tc_silence_s = std::stof(need("--min-tc-sil"));
    else if (a == "--max-pause-timeout") cfg.max_pause_timeout_s = std::stof(need("--max-pause-timeout"));
    else if (a == "--bc-s1") cfg.bc_mult_step1 = std::stof(need("--bc-s1"));
    else if (a == "--bc-s2") cfg.bc_mult_step2 = std::stof(need("--bc-s2"));
    else if (a == "--bc-s3") cfg.bc_mult_step3 = std::stof(need("--bc-s3"));
    else if (a == "--vad-rms-onset") cfg.vad_rms_onset = std::stof(need("--vad-rms-onset"));
    else if (a == "--offline-voice-direct") cfg.offline_voice_direct = true;
    else if (a == "--max-think-tokens") cfg.max_think_tokens = std::stoi(need("--max-think-tokens"));
    else if (a == "--start") start_sec = std::stod(need("--start"));
    else if (a == "--end") end_sec = std::stod(need("--end"));
    else if (a == "--ch") channel = std::stoi(need("--ch"));
    else if (a == "--help" || a == "-h") {
      std::printf("Usage: duplex_v4_cli --mode <serve-stdio|golden|golden-audio|ood-parity|ood-audio|"
                  "cer-eval|eval-shard|benchmark-val|wav-eval|ctc-check|fix-miss-fp|teacher-gen> "
                  "--model <model.pth|.rwkvq> --vocab <vocab.txt> [options]\n");
      return 0;
    } else {
      std::fprintf(stderr, "[duplex_v4_cli] Unknown flag: %s (try --help)\n", a.c_str());
      return 2;
    }
  }

  try {
    if (mode == "ctc-check") {
      return run_ctc_check(cfg.sensevoice_st, cfg.sv_tokens_txt, wav_path, start_sec, end_sec, channel);
    } else if (mode == "golden") {
      if (!cmix_sparse_explicit) cfg.cmix_sparse = "off";
      return run_golden_test(cfg);
    } else if (mode == "ood-parity") {
      return run_ood_parity(cfg);
    } else if (mode == "eval-shard") {
      return run_shard_eval(cfg, shard_path);
    } else if (mode == "fix-miss-fp") {
      const std::string target_pth = !cfg.ctrl_miss_pth.empty() ? cfg.ctrl_miss_pth : cfg.content_miss_pth;
      return run_fix_miss_fp(target_pth, cfg.model_pth);
    } else if (mode == "benchmark-val") {
      return run_benchmark_val(cfg, data_dir, max_files);
    } else if (mode == "wav-eval") {
      return run_wav_eval(cfg, wav_path, json_path);
    } else if (mode == "serve-stdio") {
      return run_serve_stdio(cfg);
    } else if (mode == "cer-eval") {
      return run_cer_eval(cfg, shard_path, max_files);
    } else if (mode == "ood-audio") {
      return run_ood_audio(cfg, json_path);
    } else if (mode == "golden-audio") {
      if (!cmix_sparse_explicit) cfg.cmix_sparse = "off";
      return run_golden_audio(cfg, json_path);
    } else if (mode == "teacher-gen") {
      return run_teacher_gen(cfg, json_path, out_path);
    }
    std::fprintf(stderr, "Unknown mode: %s\n", mode.c_str());
    return 1;
  } catch (const std::exception& ex) {
    std::fprintf(stderr, "[duplex_v4_cli] ERROR: %s\n", ex.what());
    return 1;
  }
}
