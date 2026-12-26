#pragma once

#include <cstdint>
#include <cstring>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include "common/prosody_features.hpp"

namespace v4 {

// 5-class Control State (S_ctrl) Turn-Taking & Barge-In Actions
enum CtrlAction : int8_t {
  kCtrlIgnore = -100,
  kCtrlIdle = 0,           // No active user speech / background
  kCtrlKeepListening = 1,  // User speaking or mid-utterance hesitation pause (DO NOT interrupt)
  kCtrlTurnComplete = 2,   // User utterance semantically & prosodically complete (SPEAK NOW)
  kCtrlBackchannel = 3,    // Short user backchannel while agent speaks ("嗯/好/对", KEEP SPEAKING)
  kCtrlBargeIn = 4,        // True user interruption / correction while agent speaks (STOP + ROLLBACK)
};

constexpr int kNumCtrlClasses = 5;

enum AgentState : uint8_t {
  kAgentSilent = 0,        // Idle / normal listening
  kAgentSpeaking = 1,      // Agent speaking early/mid turn (0..60%)
  kAgentToolWait = 2,      // Thinking / pre-audio / tool wait
  kAgentSpeakingLate = 3,  // Agent speaking late turn (final 40%)
  kAgentPostBarge = 4,     // Immediately post-barge-in user turn (extra anti-cut-in)
};

constexpr int kNumAgentStates = 5;
constexpr int kSvAcousticDim = 512;
constexpr int kSvPrefixDim = 1024;  // x[1] emotion (512) + x[2] event (512)

constexpr uint8_t kFlagUserActive = 0x01;
constexpr uint8_t kFlagAgentActive = 0x02;
constexpr uint8_t kFlagHardNeg = 0x04;
constexpr uint8_t kFlagHardPause = 0x08;  // intra-turn hesitation/comma pause

constexpr char kShardMagic[4] = {'V', '4', 'C', 'T'};
constexpr uint32_t kShardVersionV1 = 1;
constexpr uint32_t kShardVersion = 2;

#pragma pack(push, 1)
struct CtrlShardHeader {
  char magic[4];
  uint32_t version;
  uint32_t hop_lfr;        // 6 = 360ms, 4 = 240ms
  uint32_t lookahead_lfr;  // 0 = strict causal, 1 = 60ms, 2 = 120ms
  uint32_t num_sequences;
  uint64_t total_steps;
  uint32_t acoustic_dim;   // 512
  uint32_t prefix_dim;     // 1024
  uint32_t num_classes;    // 5
  uint32_t prosody_dim;    // 0 in v1, 8 in v2
};

struct CtrlStepRecordV1 {
  uint16_t acoustic_bf16[kSvAcousticDim];
  uint16_t prefix_bf16[kSvPrefixDim];
  uint8_t agent_state;
  int8_t label;
  uint8_t flags;
  uint8_t doc_start;
  float weight;
};

struct CtrlStepRecord {
  uint16_t acoustic_bf16[kSvAcousticDim];  // pooled 512-dim raw SenseVoice output (BF16 bits)
  uint16_t prefix_bf16[kSvPrefixDim];      // x[1:3] emotion+event raw SenseVoice output (BF16 bits)
  float prosody[kCtrlProsodyDim];          // 8-dim causal acoustic prosody + VAD + F0 slope
  uint8_t agent_state;                     // AgentState (0..4)
  int8_t label;                            // CtrlAction (-100 or 0..4)
  uint8_t flags;                           // bit0=user, bit1=agent, bit2=hard_neg, bit3=hard_pause
  uint8_t doc_start;                       // 1 on first step of sequence, 0 otherwise
  float weight;                            // per-step CE loss weight
};
#pragma pack(pop)

static_assert(sizeof(CtrlStepRecordV1) == (kSvAcousticDim + kSvPrefixDim) * 2 + 8,
              "CtrlStepRecordV1 must remain tightly packed");
static_assert(sizeof(CtrlStepRecord) == (kSvAcousticDim + kSvPrefixDim) * 2 + kCtrlProsodyDim * 4 + 8,
              "CtrlStepRecord must remain tightly packed");

struct CtrlShardData {
  CtrlShardHeader header{};
  std::vector<uint32_t> seq_lengths;
  std::vector<CtrlStepRecord> steps;
};

inline void write_ctrl_shard(const std::string& path,
                             uint32_t hop_lfr,
                             uint32_t lookahead_lfr,
                             const std::vector<uint32_t>& seq_lengths,
                             const std::vector<CtrlStepRecord>& steps) {
  uint64_t seq_sum = 0;
  for (uint32_t len : seq_lengths) seq_sum += static_cast<uint64_t>(len);
  if (seq_sum != static_cast<uint64_t>(steps.size())) {
    throw std::invalid_argument("write_ctrl_shard: sum(seq_lengths) != steps.size()");
  }
  std::ofstream f(path, std::ios::binary | std::ios::trunc);
  if (!f) {
    throw std::runtime_error("Cannot open output shard for writing: " + path);
  }
  CtrlShardHeader hdr{};
  std::memcpy(hdr.magic, kShardMagic, 4);
  hdr.version = kShardVersion;
  hdr.hop_lfr = hop_lfr;
  hdr.lookahead_lfr = lookahead_lfr;
  hdr.num_sequences = static_cast<uint32_t>(seq_lengths.size());
  hdr.total_steps = static_cast<uint64_t>(steps.size());
  hdr.acoustic_dim = kSvAcousticDim;
  hdr.prefix_dim = kSvPrefixDim;
  hdr.num_classes = kNumCtrlClasses;
  hdr.prosody_dim = kCtrlProsodyDim;

  f.write(reinterpret_cast<const char*>(&hdr), sizeof(hdr));
  if (!seq_lengths.empty()) {
    f.write(reinterpret_cast<const char*>(seq_lengths.data()),
            static_cast<std::streamsize>(seq_lengths.size() * sizeof(uint32_t)));
  }
  if (!steps.empty()) {
    f.write(reinterpret_cast<const char*>(steps.data()),
            static_cast<std::streamsize>(steps.size() * sizeof(CtrlStepRecord)));
  }
  if (!f.good()) {
    throw std::runtime_error("Write error on shard: " + path);
  }
}

inline CtrlShardData read_ctrl_shard(const std::string& path) {
  std::ifstream f(path, std::ios::binary);
  if (!f) {
    throw std::runtime_error("Cannot open shard for reading: " + path);
  }
  CtrlShardData out;
  f.read(reinterpret_cast<char*>(&out.header), sizeof(out.header));
  if (!f || std::memcmp(out.header.magic, kShardMagic, 4) != 0 ||
      (out.header.version != kShardVersionV1 && out.header.version != kShardVersion)) {
    throw std::runtime_error("Invalid V4CT shard header: " + path);
  }
  if (out.header.acoustic_dim != kSvAcousticDim ||
      out.header.prefix_dim != kSvPrefixDim ||
      out.header.num_classes != kNumCtrlClasses) {
    throw std::runtime_error("Mismatched V4CT shard dimensions: " + path);
  }
  out.seq_lengths.resize(out.header.num_sequences);
  if (!out.seq_lengths.empty()) {
    f.read(reinterpret_cast<char*>(out.seq_lengths.data()),
           static_cast<std::streamsize>(out.seq_lengths.size() * sizeof(uint32_t)));
    if (!f) {
      throw std::runtime_error("Truncated V4CT shard seq_lengths: " + path);
    }
  }
  uint64_t seq_sum = 0;
  for (uint32_t len : out.seq_lengths) {
    seq_sum += static_cast<uint64_t>(len);
  }
  if (seq_sum != out.header.total_steps ||
      out.header.total_steps > static_cast<uint64_t>(std::numeric_limits<size_t>::max())) {
    throw std::runtime_error("Corrupt V4CT shard (sum(seq_lengths)=" + std::to_string(seq_sum) +
                             " != total_steps=" + std::to_string(out.header.total_steps) + "): " + path);
  }
  out.steps.resize(static_cast<size_t>(out.header.total_steps));
  if (!out.steps.empty()) {
    if (out.header.version == kShardVersion) {
      f.read(reinterpret_cast<char*>(out.steps.data()),
             static_cast<std::streamsize>(out.steps.size() * sizeof(CtrlStepRecord)));
    } else {
      std::vector<CtrlStepRecordV1> v1(out.steps.size());
      f.read(reinterpret_cast<char*>(v1.data()),
             static_cast<std::streamsize>(v1.size() * sizeof(CtrlStepRecordV1)));
      for (size_t i = 0; i < v1.size(); ++i) {
        std::memcpy(out.steps[i].acoustic_bf16, v1[i].acoustic_bf16, sizeof(v1[i].acoustic_bf16));
        std::memcpy(out.steps[i].prefix_bf16, v1[i].prefix_bf16, sizeof(v1[i].prefix_bf16));
        std::memset(out.steps[i].prosody, 0, sizeof(out.steps[i].prosody));
        out.steps[i].agent_state = v1[i].agent_state;
        out.steps[i].label = v1[i].label;
        out.steps[i].flags = v1[i].flags;
        out.steps[i].doc_start = v1[i].doc_start;
        out.steps[i].weight = v1[i].weight;
      }
    }
  }
  if (!f.good() || seq_sum != static_cast<uint64_t>(out.steps.size())) {
    throw std::runtime_error("Truncated V4CT shard: " + path);
  }
  return out;
}

inline const char* ctrl_action_name(int c) {
  switch (c) {
    case kCtrlIdle: return "IDLE";
    case kCtrlKeepListening: return "KEEP_LISTENING";
    case kCtrlTurnComplete: return "TURN_COMPLETE";
    case kCtrlBackchannel: return "BACKCHANNEL";
    case kCtrlBargeIn: return "BARGE_IN";
    default: return "UNKNOWN";
  }
}

}  // namespace v4
