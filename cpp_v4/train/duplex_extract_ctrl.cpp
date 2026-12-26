#include "audio/sensevoice_hip.hpp"
#include "common/ctrl_shard_format.hpp"

#include <json/json.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <random>
#include <string>
#include <vector>

namespace fs = std::filesystem;

namespace {

struct StereoWav {
  int sample_rate = 0;
  int channels = 0;
  std::vector<float> ch0_16k;
  std::vector<float> ch1_16k;
};

// Reads 16-bit PCM WAV (mono or stereo) and downsamples cleanly to 16 kHz float [-1, 1].
bool load_wav_16k(const std::string& path, StereoWav& out) {
  std::ifstream f(path, std::ios::binary | std::ios::ate);
  if (!f) return false;
  const auto end_pos = f.tellg();
  if (end_pos < 12) return false;
  const uint64_t file_size = static_cast<uint64_t>(end_pos);
  f.seekg(0, std::ios::beg);

  char riff[12];
  f.read(riff, 12);
  if (!f || std::memcmp(riff, "RIFF", 4) != 0 || std::memcmp(riff + 8, "WAVE", 4) != 0) {
    return false;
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
    if (std::memcmp(cid, "fmt ", 4) == 0 && csize >= 16) {
      if (csize > rem_bytes) return false;
      std::vector<uint8_t> buf(csize);
      f.read(reinterpret_cast<char*>(buf.data()), csize);
      if (!f) return false;
      std::memcpy(&audio_fmt, buf.data() + 0, 2);
      std::memcpy(&num_ch, buf.data() + 2, 2);
      std::memcpy(&sample_rate, buf.data() + 4, 4);
      std::memcpy(&bits_per_sample, buf.data() + 14, 2);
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
    if (csize & 1u) f.seekg(1, std::ios::cur);
  }

  if (audio_fmt != 1 || bits_per_sample != 16 || (num_ch != 1 && num_ch != 2) ||
      sample_rate == 0 || raw_data.size() < 2) {
    return false;
  }
  std::vector<int16_t> pcm(raw_data.size() / 2);
  for (size_t i = 0; i < pcm.size(); ++i) {
    const uint16_t u = static_cast<uint16_t>(raw_data[i * 2]) |
                       (static_cast<uint16_t>(raw_data[i * 2 + 1]) << 8);
    pcm[i] = static_cast<int16_t>(u);
  }
  if (pcm.size() < static_cast<size_t>(num_ch)) {
    return false;
  }

  const size_t n_frames = pcm.size() / num_ch;
  auto extract_ch_16k = [&](int ch) -> std::vector<float> {
    if (sample_rate == 16000) {
      std::vector<float> r(n_frames);
      for (size_t i = 0; i < n_frames; ++i) {
        r[i] = static_cast<float>(pcm[i * num_ch + ch]) * (1.0f / 32768.0f);
      }
      return r;
    }
    if (sample_rate == 48000) {
      // Clean 3-tap anti-alias decimation (48kHz -> 16kHz)
      const size_t n16 = n_frames / 3;
      std::vector<float> r(n16);
      for (size_t i = 0; i < n16; ++i) {
        const size_t j = i * 3;
        const float s0 = static_cast<float>(pcm[(j + 0) * num_ch + ch]);
        const float s1 = static_cast<float>(pcm[(j + 1) * num_ch + ch]);
        const float s2 = static_cast<float>(pcm[(j + 2) * num_ch + ch]);
        r[i] = (0.25f * s0 + 0.50f * s1 + 0.25f * s2) * (1.0f / 32768.0f);
      }
      return r;
    }
    // General linear resampling fallback
    const double ratio = static_cast<double>(sample_rate) / 16000.0;
    const size_t n16 = static_cast<size_t>(static_cast<double>(n_frames) / ratio);
    std::vector<float> r(n16);
    for (size_t i = 0; i < n16; ++i) {
      const double pos = static_cast<double>(i) * ratio;
      const size_t idx = std::min(n_frames - 1, static_cast<size_t>(pos));
      const size_t idx2 = std::min(n_frames - 1, idx + 1);
      const float frac = static_cast<float>(pos - static_cast<double>(idx));
      const float a = static_cast<float>(pcm[idx * num_ch + ch]);
      const float b = static_cast<float>(pcm[idx2 * num_ch + ch]);
      r[i] = (a * (1.0f - frac) + b * frac) * (1.0f / 32768.0f);
    }
    return r;
  };

  out.sample_rate = static_cast<int>(sample_rate);
  out.channels = static_cast<int>(num_ch);
  out.ch0_16k = extract_ch_16k(0);
  if (num_ch == 2) out.ch1_16k = extract_ch_16k(1);
  return true;
}

struct Utterance {
  int ch = 0;
  double start = 0.0;
  double end = 0.0;
  std::string turn;        // "complete", "incomplete", "backchannel", "wait", ""
  bool has_pause = false;
  bool is_interruption = false;
  std::string text;
};

bool load_smoothconv_json(const std::string& path, std::vector<Utterance>& utts) {
  std::ifstream f(path);
  if (!f) return false;
  Json::CharReaderBuilder rb;
  Json::Value root;
  std::string errs;
  if (!Json::parseFromStream(rb, f, &root, &errs)) return false;
  const auto& insts = root["instances"];
  if (!insts.isArray()) return false;
  utts.clear();
  for (const auto& item : insts) {
    Utterance u;
    u.ch = item.get("channelIndex", 0).asInt();
    u.start = item.get("start", 0.0).asDouble();
    u.end = item.get("end", 0.0).asDouble();
    u.text = item.get("text", "").asString();
    const auto& attr = item["attributes"];
    if (attr.isObject()) {
      u.turn = attr.get("turn", "").asString();
      const auto& oth = attr["other_turn"];
      if (oth.isArray()) {
        for (const auto& o : oth) {
          const std::string s = o.asString();
          if (s == "pause") u.has_pause = true;
          if (s == "interruption") u.is_interruption = true;
        }
      }
    }
    if (u.end > u.start + 0.05) utts.push_back(std::move(u));
  }
  std::sort(utts.begin(), utts.end(), [](const Utterance& a, const Utterance& b) {
    return a.start < b.start;
  });
  return !utts.empty();
}

// Deterministic conversation-level split key (everything before "_seg")
std::string session_key_from_filename(const std::string& stem) {
  auto pos = stem.find("_seg");
  return (pos != std::string::npos) ? stem.substr(0, pos) : stem;
}

uint64_t fnv1a_64(const std::string& s) {
  uint64_t h = 14695981039346656037ULL;
  for (unsigned char c : s) {
    h ^= c;
    h *= 1099511628211ULL;
  }
  return h;
}

// Builds labeled step timeline for one stereo perspective (user_ch vs agent_ch).
void build_perspective_steps(v4::SenseVoiceHipEncoder& sv,
                             const std::vector<float>& user_pcm,
                             const std::vector<float>& agent_pcm,
                             const std::vector<Utterance>& all_utts,
                             int user_ch,
                             int hop_lfr,
                             int lookahead_lfr,
                             float echo_bleed,
                             std::vector<v4::CtrlStepRecord>& out_steps) {
  out_steps.clear();
  if (user_pcm.size() < 16000) return;

  std::vector<float> mic_pcm(user_pcm.size());
  const size_t n_ag = agent_pcm.size();
  for (size_t i = 0; i < user_pcm.size(); ++i) {
    float v = user_pcm[i];
    if (echo_bleed > 0.0f && i < n_ag) v += echo_bleed * agent_pcm[i];
    mic_pcm[i] = std::clamp(v, -1.0f, 1.0f);
  }

  auto lfrs = sv.extract_lfr_16k(mic_pcm.data(), mic_pcm.size());
  if (lfrs.size() < static_cast<size_t>(hop_lfr * 4)) return;
  auto win_outs = sv.encode_lfr_steps(lfrs, hop_lfr, lookahead_lfr);
  const size_t n_steps = win_outs.size();
  const double step_sec = static_cast<double>(hop_lfr) * 0.060;

  std::vector<Utterance> u_list, a_list;
  for (const auto& u : all_utts) {
    if (u.ch == user_ch) u_list.push_back(u);
    else a_list.push_back(u);
  }
  if (u_list.empty()) return;

  out_steps.resize(n_steps);
  v4::ProsodyStreamState pros_st;
  const size_t step_samp = static_cast<size_t>(hop_lfr) * 960;  // 60ms = 960 @ 16kHz
  double last_barge_t = -999.0;

  for (size_t s = 0; s < n_steps; ++s) {
    const double t0 = static_cast<double>(s) * step_sec;
    const double t1 = t0 + step_sec;

    const size_t p_lo = std::min(mic_pcm.size(), s * step_samp);
    const size_t p_hi = std::min(mic_pcm.size(), p_lo + step_samp);
    const auto pros8 = v4::compute_step_prosody_8d(
        mic_pcm.data() + p_lo, (p_hi > p_lo) ? (p_hi - p_lo) : 0, pros_st);

    // Agent speaking? Distinguish early/mid (0..60%) vs late (60..100%) utterance phase!
    bool agent_speaking = false;
    bool agent_late = false;
    for (const auto& a : a_list) {
      if (a.start <= t1 && a.end >= t1 - 0.12) {
        agent_speaking = true;
        const double adur = std::max(0.3, a.end - a.start);
        if ((t1 - a.start) / adur >= 0.60) agent_late = true;
        break;
      }
    }

    // Find active or recently finished user utterance
    const Utterance* active_u = nullptr;
    const Utterance* just_ended_u = nullptr;
    double gap_to_next_u = 999.0;
    for (size_t i = 0; i < u_list.size(); ++i) {
      const auto& u = u_list[i];
      if (u.start <= t1 - 0.04 && u.end > t0 + 0.04) {
        active_u = &u;
        break;
      }
      if (u.end <= t1 && t0 <= u.end + 1.4) {
        just_ended_u = &u;
        if (i + 1 < u_list.size()) {
          gap_to_next_u = u_list[i + 1].start - u.end;
        }
      }
    }

    auto& rec = out_steps[s];
    std::memcpy(rec.acoustic_bf16, win_outs[s].acoustic_bf16.data(), sizeof(rec.acoustic_bf16));
    std::memcpy(rec.prefix_bf16, win_outs[s].prefix_bf16.data(), sizeof(rec.prefix_bf16));
    std::memcpy(rec.prosody, pros8.data(), sizeof(rec.prosody));
    if (agent_speaking) {
      rec.agent_state = agent_late ? v4::kAgentSpeakingLate : v4::kAgentSpeaking;
    } else {
      rec.agent_state = (t0 - last_barge_t <= 2.5) ? v4::kAgentPostBarge : v4::kAgentSilent;
    }
    rec.flags = (active_u ? v4::kFlagUserActive : 0u) | (agent_speaking ? v4::kFlagAgentActive : 0u);
    rec.doc_start = (s == 0) ? 1u : 0u;

    if (!agent_speaking) {
      if (active_u) {
        // Did a complete utterance finish inside this very step?
        const bool ended_here = (active_u->end <= t1 + 0.03) &&
                                (active_u->turn == "complete" || active_u->turn == "");
        // Check if same user immediately continues after short pause (<0.95s)
        double next_gap = 999.0;
        for (size_t i = 0; i + 1 < u_list.size(); ++i) {
          if (&u_list[i] == active_u) {
            next_gap = u_list[i + 1].start - active_u->end;
            break;
          }
        }
        if (ended_here && active_u->turn == "complete" && next_gap > 0.95) {
          rec.label = v4::kCtrlTurnComplete;
          rec.weight = 4.0f;
        } else {
          rec.label = v4::kCtrlKeepListening;
          const bool hard_p = (active_u->turn == "incomplete" || active_u->has_pause || next_gap <= 0.95);
          if (hard_p && active_u->end <= t1 + 0.06) rec.flags |= v4::kFlagHardPause;
          rec.weight = hard_p ? 2.4f : 1.0f;
        }
      } else if (just_ended_u) {
        const double since_end = t1 - just_ended_u->end;
        if (just_ended_u->turn == "incomplete" || just_ended_u->has_pause || gap_to_next_u <= 1.15) {
          // Real human mid-utterance hesitation / clause pause! Do NOT jump in!
          if (since_end <= 1.35) {
            rec.label = v4::kCtrlKeepListening;
            rec.flags |= v4::kFlagHardPause;
            rec.weight = 3.8f;
          } else {
            rec.label = v4::kCtrlIdle;
            rec.weight = 0.35f;
          }
        } else if (just_ended_u->turn == "complete" && since_end <= step_sec + 0.18) {
          rec.label = v4::kCtrlTurnComplete;
          rec.weight = 4.0f;
        } else if (just_ended_u->turn == "backchannel") {
          rec.label = v4::kCtrlIdle;
          rec.weight = 0.4f;
        } else {
          rec.label = v4::kCtrlIdle;
          rec.weight = 0.35f;
        }
      } else {
        rec.label = v4::kCtrlIdle;
        rec.weight = 0.30f;
      }
    } else {
      // Agent IS speaking
      if (active_u) {
        const double dur = active_u->end - active_u->start;
        if (active_u->turn == "backchannel" || (dur < 0.45 && !active_u->is_interruption && active_u->turn != "complete")) {
          rec.label = v4::kCtrlBackchannel;
          rec.weight = 4.5f;
        } else if (active_u->is_interruption || active_u->turn == "complete" || active_u->turn == "incomplete") {
          // User talking substantively while agent speaks -> true barge-in!
          rec.label = v4::kCtrlBargeIn;
          rec.weight = 5.0f;
          last_barge_t = t1;
        } else {
          rec.label = v4::kCtrlIgnore;
          rec.weight = 0.0f;
        }
      } else if (just_ended_u && (t1 - just_ended_u->end) <= 0.18 && just_ended_u->turn == "backchannel") {
        rec.label = v4::kCtrlBackchannel;
        rec.weight = 3.5f;
      } else {
        rec.label = v4::kCtrlIdle;
        rec.weight = 0.30f;
      }
    }
  }
}

// Synthesizes targeted hard-negative sequences from REAL human SmoothConv segments (TRAIN ONLY!):
// 1. Mid-utterance pause insertion (480ms-960ms silence -> KEEP_LISTENING)
// 2. True barge-in overlap (real user complete utterance during agent speech -> BARGE_IN)
// 3. Backchannel overlap (real user backchannel during agent speech -> BACKCHANNEL)
void build_hard_negatives_for_file(v4::SenseVoiceHipEncoder& sv,
                                   const StereoWav& wav,
                                   const std::vector<Utterance>& utts,
                                   int hop_lfr,
                                   int lookahead_lfr,
                                   std::mt19937& rng,
                                   std::vector<uint32_t>& seq_lens,
                                   std::vector<v4::CtrlStepRecord>& all_steps) {
  std::vector<const Utterance*> completes, backchannels, agent_longs;
  for (const auto& u : utts) {
    const double dur = u.end - u.start;
    if (u.turn == "complete" && dur >= 1.6 && dur <= 8.0) completes.push_back(&u);
    if (u.turn == "backchannel" && dur >= 0.15 && dur <= 1.2) backchannels.push_back(&u);
    if (dur >= 2.2 && dur <= 10.0) agent_longs.push_back(&u);
  }
  auto get_ch = [&](int ch) -> const std::vector<float>& {
    return (ch == 0 || wav.ch1_16k.empty()) ? wav.ch0_16k : wav.ch1_16k;
  };
  auto slice_pcm = [&](const Utterance& u, float pad_s = 0.12f) -> std::vector<float> {
    const auto& src = get_ch(u.ch);
    const size_t s0 = static_cast<size_t>(std::max(0.0, (u.start - pad_s) * 16000.0));
    const size_t s1 = std::min(src.size(), static_cast<size_t>((u.end + pad_s) * 16000.0));
    if (s1 <= s0 + 800) return {};
    return std::vector<float>(src.begin() + s0, src.begin() + s1);
  };

  std::uniform_real_distribution<float> u01(0.0f, 1.0f);
  std::normal_distribution<float> noise_dist(0.0f, 0.002f);
  const double step_sec = static_cast<double>(hop_lfr) * 0.060;
  const size_t step_samp = static_cast<size_t>(hop_lfr) * 960;

  // Hard-Neg Type A: Hesitation Pause Insertion (up to 3 per file)
  const int n_pause = std::min<int>(3, static_cast<int>(completes.size()));
  for (int i = 0; i < n_pause; ++i) {
    const auto& u = *completes[rng() % completes.size()];
    auto seg = slice_pcm(u, 0.10f);
    if (seg.size() < 24000) continue;
    // Find lowest-energy split point between 35% and 65% of utterance
    const size_t lo = seg.size() * 35 / 100;
    const size_t hi = seg.size() * 65 / 100;
    size_t best_pos = (lo + hi) / 2;
    float best_e = 1e9f;
    for (size_t p = lo; p + 320 < hi; p += 160) {
      float e = 0.0f;
      for (size_t k = 0; k < 320; ++k) e += seg[p + k] * seg[p + k];
      if (e < best_e) {
        best_e = e;
        best_pos = p;
      }
    }
    const size_t pause_samp = static_cast<size_t>((0.40f + 0.70f * u01(rng)) * 16000.0f);
    const size_t lead_sil = 4800;
    const size_t tail_sil = 14400;
    std::vector<float> synth;
    synth.reserve(lead_sil + seg.size() + pause_samp + tail_sil);
    for (size_t k = 0; k < lead_sil; ++k) synth.push_back(noise_dist(rng));
    synth.insert(synth.end(), seg.begin(), seg.begin() + best_pos);
    for (size_t k = 0; k < pause_samp; ++k) synth.push_back(noise_dist(rng));
    synth.insert(synth.end(), seg.begin() + best_pos, seg.end());
    for (size_t k = 0; k < tail_sil; ++k) synth.push_back(noise_dist(rng));

    auto lfrs = sv.extract_lfr_16k(synth.data(), synth.size());
    auto wouts = sv.encode_lfr_steps(lfrs, hop_lfr, lookahead_lfr);
    if (wouts.size() < 6) continue;

    const double speech_start = static_cast<double>(lead_sil) / 16000.0;
    const double pause_start = static_cast<double>(lead_sil + best_pos) / 16000.0;
    const double pause_end = static_cast<double>(lead_sil + best_pos + pause_samp) / 16000.0;
    const double speech_end = static_cast<double>(lead_sil + seg.size() + pause_samp) / 16000.0;

    seq_lens.push_back(static_cast<uint32_t>(wouts.size()));
    v4::ProsodyStreamState pros_st;
    for (size_t s = 0; s < wouts.size(); ++s) {
      const double t0 = static_cast<double>(s) * step_sec;
      const double t1 = t0 + step_sec;
      const size_t p_lo = std::min(synth.size(), s * step_samp);
      const size_t p_hi = std::min(synth.size(), p_lo + step_samp);
      const auto pros8 = v4::compute_step_prosody_8d(
          synth.data() + p_lo, (p_hi > p_lo) ? (p_hi - p_lo) : 0, pros_st);

      v4::CtrlStepRecord rec{};
      std::memcpy(rec.acoustic_bf16, wouts[s].acoustic_bf16.data(), sizeof(rec.acoustic_bf16));
      std::memcpy(rec.prefix_bf16, wouts[s].prefix_bf16.data(), sizeof(rec.prefix_bf16));
      std::memcpy(rec.prosody, pros8.data(), sizeof(rec.prosody));
      rec.agent_state = v4::kAgentSilent;
      rec.flags = v4::kFlagHardNeg;
      rec.doc_start = (s == 0) ? 1u : 0u;
      if (t1 < speech_start) {
        rec.label = v4::kCtrlIdle;
        rec.weight = 0.3f;
      } else if (t1 >= pause_start && t0 <= pause_end) {
        rec.label = v4::kCtrlKeepListening;
        rec.flags |= v4::kFlagHardPause;
        rec.weight = 4.5f;  // High weight on inserted mid-utterance hesitation!
      } else if (t1 < speech_end - 0.05) {
        rec.label = v4::kCtrlKeepListening;
        rec.weight = 1.5f;
      } else if (t1 >= speech_end - 0.05 && t0 <= speech_end + step_sec) {
        rec.label = v4::kCtrlTurnComplete;
        rec.weight = 4.5f;
      } else {
        rec.label = v4::kCtrlIdle;
        rec.weight = 0.3f;
      }
      all_steps.push_back(rec);
    }
  }

  // Hard-Neg Type B: True Barge-In Overlap during Agent Speech (up to 4 per file)
  if (!completes.empty() && !agent_longs.empty()) {
    const int n_bi = std::min<int>(4, static_cast<int>(completes.size()));
    for (int i = 0; i < n_bi; ++i) {
      const auto& u = *completes[rng() % completes.size()];
      const auto& a = *agent_longs[rng() % agent_longs.size()];
      auto u_seg = slice_pcm(u, 0.06f);
      auto a_seg = slice_pcm(a, 0.06f);
      if (u_seg.size() < 12000 || a_seg.size() < 24000) continue;

      const size_t onset = static_cast<size_t>((0.65f + 0.85f * u01(rng)) * 16000.0f);
      const size_t total_len = std::max(a_seg.size(), onset + u_seg.size() + 8000);
      const float echo_g = 0.03f + 0.07f * u01(rng);
      std::vector<float> synth(total_len, 0.0f);
      for (size_t k = 0; k < total_len; ++k) {
        float v = noise_dist(rng);
        if (k < a_seg.size()) v += echo_g * a_seg[k];  // AEC3 residual echo
        if (k >= onset && (k - onset) < u_seg.size()) v += u_seg[k - onset];
        synth[k] = std::clamp(v, -1.0f, 1.0f);
      }

      auto lfrs = sv.extract_lfr_16k(synth.data(), synth.size());
      auto wouts = sv.encode_lfr_steps(lfrs, hop_lfr, lookahead_lfr);
      if (wouts.size() < 6) continue;

      const double onset_s = static_cast<double>(onset) / 16000.0;
      const double u_end_s = static_cast<double>(onset + u_seg.size()) / 16000.0;
      const double a_end_s = static_cast<double>(a_seg.size()) / 16000.0;

      seq_lens.push_back(static_cast<uint32_t>(wouts.size()));
      v4::ProsodyStreamState pros_st;
      for (size_t s = 0; s < wouts.size(); ++s) {
        const double t0 = static_cast<double>(s) * step_sec;
        const double t1 = t0 + step_sec;
        const size_t p_lo = std::min(synth.size(), s * step_samp);
        const size_t p_hi = std::min(synth.size(), p_lo + step_samp);
        const auto pros8 = v4::compute_step_prosody_8d(
            synth.data() + p_lo, (p_hi > p_lo) ? (p_hi - p_lo) : 0, pros_st);

        v4::CtrlStepRecord rec{};
        std::memcpy(rec.acoustic_bf16, wouts[s].acoustic_bf16.data(), sizeof(rec.acoustic_bf16));
        std::memcpy(rec.prefix_bf16, wouts[s].prefix_bf16.data(), sizeof(rec.prefix_bf16));
        std::memcpy(rec.prosody, pros8.data(), sizeof(rec.prosody));
        const double ag_stop_s = std::max(a_end_s, onset_s + 0.72);
        const bool ag_on = (t0 < ag_stop_s);
        if (ag_on) {
          rec.agent_state = (t1 / std::max(0.5, ag_stop_s) >= 0.60) ? v4::kAgentSpeakingLate : v4::kAgentSpeaking;
        } else {
          rec.agent_state = v4::kAgentPostBarge;
        }
        rec.flags = v4::kFlagHardNeg | (ag_on ? v4::kFlagAgentActive : 0u);
        rec.doc_start = (s == 0) ? 1u : 0u;
        if (ag_on) {
          if (t1 < onset_s + 0.08) {
            rec.label = v4::kCtrlIdle;  // Pure residual echo ONLY -> MUST NOT barge in!
            rec.weight = 1.2f;
          } else if (t0 <= u_end_s) {
            rec.label = v4::kCtrlBargeIn;
            rec.weight = 5.0f;
          } else {
            rec.label = v4::kCtrlIdle;
            rec.weight = 0.4f;
          }
        } else {
          if (t1 < u_end_s) {
            rec.label = v4::kCtrlKeepListening;
            rec.weight = 1.2f;
          } else if (t0 <= u_end_s + step_sec) {
            rec.label = v4::kCtrlTurnComplete;
            rec.weight = 3.5f;
          } else {
            rec.label = v4::kCtrlIdle;
            rec.weight = 0.3f;
          }
        }
        all_steps.push_back(rec);
      }
    }
  }

  // Hard-Neg Type C + Type D: Single & Multi-Syllable/Paused Backchannel Overlap during Agent Speech!
  // Type D specifically trains on 0.7-1.3s 2-part Chinese backchannels ("嗯嗯，好的" / "对对，了解")!
  if (!backchannels.empty() && !agent_longs.empty()) {
    const int n_bc = std::min<int>(5, static_cast<int>(backchannels.size()) + 2);
    for (int i = 0; i < n_bc; ++i) {
      const auto& b1 = *backchannels[rng() % backchannels.size()];
      const auto& a = *agent_longs[rng() % agent_longs.size()];
      auto b_seg = slice_pcm(b1, 0.04f);
      auto a_seg = slice_pcm(a, 0.05f);
      if (b_seg.size() < 2000 || a_seg.size() < 24000) continue;

      // Half of synthetic backchannels are 2-part multi-word backchannels (b1 + 150..380ms gap + b2)!
      const bool make_two_part = (i % 2 == 1) && (b_seg.size() < 12000);
      if (make_two_part) {
        const auto& b2 = *backchannels[rng() % backchannels.size()];
        auto b2_seg = slice_pcm(b2, 0.04f);
        if (b2_seg.size() >= 2000 && b2_seg.size() < 12000) {
          const size_t gap_s = static_cast<size_t>((0.15f + 0.25f * u01(rng)) * 16000.0f);
          b_seg.reserve(b_seg.size() + gap_s + b2_seg.size());
          for (size_t k = 0; k < gap_s; ++k) b_seg.push_back(noise_dist(rng));
          b_seg.insert(b_seg.end(), b2_seg.begin(), b2_seg.end());
        }
      }

      const size_t onset = static_cast<size_t>((0.55f + 0.85f * u01(rng)) * 16000.0f);
      const size_t total_len = std::max(a_seg.size(), onset + b_seg.size() + 12000);
      const float echo_g = 0.03f + 0.07f * u01(rng);
      std::vector<float> synth(total_len, 0.0f);
      for (size_t k = 0; k < total_len; ++k) {
        float v = noise_dist(rng);
        if (k < a_seg.size()) v += echo_g * a_seg[k];
        if (k >= onset && (k - onset) < b_seg.size()) v += b_seg[k - onset];
        synth[k] = std::clamp(v, -1.0f, 1.0f);
      }

      auto lfrs = sv.extract_lfr_16k(synth.data(), synth.size());
      auto wouts = sv.encode_lfr_steps(lfrs, hop_lfr, lookahead_lfr);
      if (wouts.size() < 6) continue;

      const double onset_s = static_cast<double>(onset) / 16000.0;
      const double b_end_s = static_cast<double>(onset + b_seg.size()) / 16000.0;
      const double a_end_s = static_cast<double>(a_seg.size()) / 16000.0;

      seq_lens.push_back(static_cast<uint32_t>(wouts.size()));
      v4::ProsodyStreamState pros_st;
      for (size_t s = 0; s < wouts.size(); ++s) {
        const double t0 = static_cast<double>(s) * step_sec;
        const double t1 = t0 + step_sec;
        const size_t p_lo = std::min(synth.size(), s * step_samp);
        const size_t p_hi = std::min(synth.size(), p_lo + step_samp);
        const auto pros8 = v4::compute_step_prosody_8d(
            synth.data() + p_lo, (p_hi > p_lo) ? (p_hi - p_lo) : 0, pros_st);

        v4::CtrlStepRecord rec{};
        std::memcpy(rec.acoustic_bf16, wouts[s].acoustic_bf16.data(), sizeof(rec.acoustic_bf16));
        std::memcpy(rec.prefix_bf16, wouts[s].prefix_bf16.data(), sizeof(rec.prefix_bf16));
        std::memcpy(rec.prosody, pros8.data(), sizeof(rec.prosody));
        rec.agent_state = (t1 / std::max(0.5, a_end_s) >= 0.60) ? v4::kAgentSpeakingLate : v4::kAgentSpeaking;
        rec.flags = v4::kFlagHardNeg | v4::kFlagAgentActive;
        rec.doc_start = (s == 0) ? 1u : 0u;
        if (t1 >= onset_s + 0.05 && t0 <= b_end_s + 0.12) {
          rec.label = v4::kCtrlBackchannel;
          rec.weight = make_two_part ? 5.8f : 5.0f;
        } else {
          rec.label = v4::kCtrlIdle;
          rec.weight = 0.8f;
        }
        all_steps.push_back(rec);
      }
    }
  }
}

}  // namespace

int main(int argc, char** argv) {
  std::string sv_path;
  std::string data_dir;
  std::string out_dir;
  int hop_lfr = 6;        // 6 * 60ms = 360ms
  int lookahead_lfr = 0;  // 0 = strict causal, 1 = +60ms lookahead
  int sv_left_ctx = 24;   // 24 LFR = 1.44s (matches V4.2 fast streaming window bit-for-bit!)
  int max_files = 0;      // 0 = all
  int val_pct = 10;       // 10% held-out sessions
  bool add_hard_negs = true;
  bool load_tp_encoders = true;

  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    auto need = [&](const char* f) -> std::string {
      if (i + 1 >= argc) throw std::invalid_argument(std::string("Missing arg for ") + f);
      return argv[++i];
    };
    if (a == "--sensevoice") sv_path = need("--sensevoice");
    else if (a == "--data-dir") data_dir = need("--data-dir");
    else if (a == "--out-dir") out_dir = need("--out-dir");
    else if (a == "--hop-lfr") hop_lfr = std::stoi(need("--hop-lfr"));
    else if (a == "--lookahead-lfr") lookahead_lfr = std::stoi(need("--lookahead-lfr"));
    else if (a == "--sv-left-ctx") sv_left_ctx = std::stoi(need("--sv-left-ctx"));
    else if (a == "--max-files") max_files = std::stoi(need("--max-files"));
    else if (a == "--val-pct") val_pct = std::stoi(need("--val-pct"));
    else if (a == "--no-hard-negs") add_hard_negs = false;
    else if (a == "--no-sv-tp") load_tp_encoders = false;
  }
  if (sv_path.empty() || data_dir.empty() || out_dir.empty()) {
    std::cerr << "Usage: duplex_extract_ctrl --sensevoice <st> --data-dir <smoothconv> --out-dir <dir> "
                 "[--hop-lfr 6] [--lookahead-lfr 0] [--sv-left-ctx 24] [--max-files 0]\n";
    return 1;
  }

  fs::create_directories(out_dir);
  std::vector<fs::path> wav_files;
  for (const auto& entry : fs::recursive_directory_iterator(data_dir)) {
    if (entry.is_regular_file() && entry.path().extension() == ".wav") {
      auto jp = entry.path();
      jp.replace_extension(".json");
      if (fs::exists(jp)) wav_files.push_back(entry.path());
    }
  }
  std::sort(wav_files.begin(), wav_files.end());
  if (max_files > 0 && static_cast<int>(wav_files.size()) > max_files) {
    wav_files.resize(static_cast<size_t>(max_files));
  }
  std::printf("[extract] Found %zu paired WAV+JSON files | hop_lfr=%d (%dms) lookahead=%d sv_left_ctx=%d\n",
              wav_files.size(), hop_lfr, hop_lfr * 60, lookahead_lfr, sv_left_ctx);

  v4::SenseVoiceHipEncoder sv(sv_path, /*max_batch=*/64, /*load_ctc=*/false, load_tp_encoders);
  sv.set_left_ctx_lfr(sv_left_ctx);

  std::vector<uint32_t> tr_lens, va_lens;
  std::vector<v4::CtrlStepRecord> tr_steps, va_steps;
  std::array<uint64_t, v4::kNumCtrlClasses> tr_cnt{}, va_cnt{};
  std::mt19937 rng(20261216);

  int n_tr_files = 0, n_va_files = 0;
  double tr_sec = 0.0, va_sec = 0.0;

  for (size_t fi = 0; fi < wav_files.size(); ++fi) {
    const auto& wp = wav_files[fi];
    auto jp = wp;
    jp.replace_extension(".json");

    StereoWav wav;
    std::vector<Utterance> utts;
    if (!load_wav_16k(wp.string(), wav) || !load_smoothconv_json(jp.string(), utts)) {
      continue;
    }

    const std::string skey = session_key_from_filename(wp.stem().string());
    const bool is_val = (fnv1a_64(skey) % 100ULL) < static_cast<uint64_t>(val_pct);
    auto& dst_lens = is_val ? va_lens : tr_lens;
    auto& dst_steps = is_val ? va_steps : tr_steps;
    auto& dst_cnt = is_val ? va_cnt : tr_cnt;

    const double dur_s = static_cast<double>(wav.ch0_16k.size()) / 16000.0;
    if (is_val) {
      ++n_va_files;
      va_sec += dur_s;
    } else {
      ++n_tr_files;
      tr_sec += dur_s;
    }

    // Both stereo perspectives (ch0 as user / ch1 as agent, and ch1 as user / ch0 as agent)
    for (int persp = 0; persp < (wav.channels == 2 ? 2 : 1); ++persp) {
      const auto& u_pcm = (persp == 0) ? wav.ch0_16k : wav.ch1_16k;
      const auto& a_pcm = (persp == 0) ? wav.ch1_16k : wav.ch0_16k;
      // Add subtle random residual echo on 30% of training tracks (never on val clean tracks)
      const float bleed = (!is_val && (rng() % 10 < 3)) ? (0.02f + 0.04f * (static_cast<float>(rng() % 100) / 100.0f)) : 0.0f;
      std::vector<v4::CtrlStepRecord> seq;
      build_perspective_steps(sv, u_pcm, a_pcm, utts, persp, hop_lfr, lookahead_lfr, bleed, seq);
      if (seq.size() < 8) continue;
      dst_lens.push_back(static_cast<uint32_t>(seq.size()));
      for (const auto& r : seq) {
        if (r.label >= 0 && r.label < v4::kNumCtrlClasses) ++dst_cnt[r.label];
        dst_steps.push_back(r);
      }
    }

    // Targeted hard-negative synthesis ONLY on training split (zero leakage!)
    if (!is_val && add_hard_negs) {
      const size_t before = tr_steps.size();
      build_hard_negatives_for_file(sv, wav, utts, hop_lfr, lookahead_lfr, rng, tr_lens, tr_steps);
      for (size_t k = before; k < tr_steps.size(); ++k) {
        const auto lbl = tr_steps[k].label;
        if (lbl >= 0 && lbl < v4::kNumCtrlClasses) ++tr_cnt[lbl];
      }
    }

    if ((fi + 1) % 25 == 0 || fi + 1 == wav_files.size()) {
      std::printf("[extract] %zu/%zu files | train: %zu seqs (%zu steps, %.2fh) | val: %zu seqs (%zu steps, %.2fh)\n",
                  fi + 1, wav_files.size(),
                  tr_lens.size(), tr_steps.size(), tr_sec / 3600.0,
                  va_lens.size(), va_steps.size(), va_sec / 3600.0);
      std::fflush(stdout);
    }
  }

  const std::string tr_out = (fs::path(out_dir) / "train_ctrl.v4ctrl").string();
  const std::string va_out = (fs::path(out_dir) / "val_ctrl.v4ctrl").string();
  v4::write_ctrl_shard(tr_out, static_cast<uint32_t>(hop_lfr), static_cast<uint32_t>(lookahead_lfr), tr_lens, tr_steps);
  v4::write_ctrl_shard(va_out, static_cast<uint32_t>(hop_lfr), static_cast<uint32_t>(lookahead_lfr), va_lens, va_steps);

  std::printf("\n[extract] DONE!\n");
  std::printf("  Train (%d files, %.2fh): %zu seqs, %zu steps -> %s\n",
              n_tr_files, tr_sec / 3600.0, tr_lens.size(), tr_steps.size(), tr_out.c_str());
  for (int c = 0; c < v4::kNumCtrlClasses; ++c) {
    std::printf("    tr %-15s: %llu\n", v4::ctrl_action_name(c), static_cast<unsigned long long>(tr_cnt[c]));
  }
  std::printf("  Val   (%d files, %.2fh): %zu seqs, %zu steps -> %s\n",
              n_va_files, va_sec / 3600.0, va_lens.size(), va_steps.size(), va_out.c_str());
  for (int c = 0; c < v4::kNumCtrlClasses; ++c) {
    std::printf("    va %-15s: %llu\n", v4::ctrl_action_name(c), static_cast<unsigned long long>(va_cnt[c]));
  }
  return 0;
}
