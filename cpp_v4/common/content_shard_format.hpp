#pragma once

#include <cstdint>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace v4 {

constexpr char kContentShardMagic[4] = {'V', '4', 'C', 'B'};
constexpr uint32_t kContentShardVersion = 1;
constexpr uint32_t kContentFeatDim = 512;

enum ContentSampleMode : uint8_t {
  kContentModeZeroState = 0,  // Phase B1 dictation: start from zero RWKV state (prompt in prefix_tokens)
  kContentModeSysState = 1,   // Phase B2 March 7th DSH: start from precomputed S_sys state + shifts
};

struct ContentShardHeader {
  char magic[4] = {'V', '4', 'C', 'B'};
  uint32_t version = kContentShardVersion;
  uint32_t num_samples = 0;
  uint32_t feat_dim = kContentFeatDim;
  uint32_t flags = 0;
  uint8_t reserved[44]{};
};
static_assert(sizeof(ContentShardHeader) == 64, "ContentShardHeader must be 64 bytes");

struct ContentTurnRecord {
  // Audio frames: [audio_frames, 512] BF16 raw uint16_t.
  // When audio_frames >= 2:
  //   row 0 = x[1] emotion prefix (512)
  //   row 1 = x[2] acoustic event prefix (512)
  //   rows 2..audio_frames-1 = 60ms SenseVoice acoustic frames (L_ac = audio_frames - 2)
  // When audio_frames == 0: pure-text intermediate turn (e.g., <tool_response> continuation).
  uint32_t audio_frames = 0;
  std::vector<uint16_t> audio_bf16;
  std::vector<int32_t> prefix_tokens;  // e.g. "User: " (unsupervised)
  std::vector<int32_t> mid_tokens;     // e.g. "\n\nAssistant: <think" (unsupervised, last tok predicts target[0])
  std::vector<int32_t> target_tokens;  // supervised output tokens ending with 261 ("\n\n")
};

struct ContentSampleRecord {
  uint8_t mode = kContentModeZeroState;
  std::vector<ContentTurnRecord> turns;

  // Computes total stacked sequence length for a given temporal stack factor `stack_k` (default 2).
  int total_seq_len(int stack_k = 2) const {
    int total = 0;
    for (const auto& t : turns) {
      total += static_cast<int>(t.prefix_tokens.size());
      if (t.audio_frames >= 2) {
        const int n_ac = static_cast<int>(t.audio_frames) - 2;
        const int n_stack = 1 + (n_ac + stack_k - 1) / stack_k;
        total += 2 + n_stack;  // AUD_BOS + (emo_evt + acoustic_stacks) + AUD_EOS
      }
      total += static_cast<int>(t.mid_tokens.size());
      total += static_cast<int>(t.target_tokens.size());
    }
    return total;
  }
};

class ContentShardWriter {
 public:
  explicit ContentShardWriter(const std::string& path, uint32_t flags = 0)
      : path_(path), out_(path, std::ios::binary | std::ios::trunc) {
    if (!out_) throw std::runtime_error("ContentShardWriter: cannot open " + path);
    hdr_.flags = flags;
    out_.write(reinterpret_cast<const char*>(&hdr_), sizeof(hdr_));
  }

  ~ContentShardWriter() {
    if (out_.is_open()) close();
  }

  void write_sample(const ContentSampleRecord& rec) {
    const uint32_t num_turns = static_cast<uint32_t>(rec.turns.size());
    uint8_t meta[4] = {rec.mode, 0, 0, 0};
    out_.write(reinterpret_cast<const char*>(&num_turns), sizeof(uint32_t));
    out_.write(reinterpret_cast<const char*>(meta), sizeof(meta));
    for (const auto& t : rec.turns) {
      if (t.audio_bf16.size() != static_cast<size_t>(t.audio_frames) * kContentFeatDim) {
        throw std::invalid_argument("ContentShardWriter: audio_bf16 size mismatch");
      }
      const uint32_t lens[4] = {
          static_cast<uint32_t>(t.prefix_tokens.size()),
          t.audio_frames,
          static_cast<uint32_t>(t.mid_tokens.size()),
          static_cast<uint32_t>(t.target_tokens.size()),
      };
      out_.write(reinterpret_cast<const char*>(lens), sizeof(lens));
      if (!t.audio_bf16.empty()) {
        out_.write(reinterpret_cast<const char*>(t.audio_bf16.data()),
                   static_cast<std::streamsize>(t.audio_bf16.size() * sizeof(uint16_t)));
      }
      if (!t.prefix_tokens.empty()) {
        out_.write(reinterpret_cast<const char*>(t.prefix_tokens.data()),
                   static_cast<std::streamsize>(t.prefix_tokens.size() * sizeof(int32_t)));
      }
      if (!t.mid_tokens.empty()) {
        out_.write(reinterpret_cast<const char*>(t.mid_tokens.data()),
                   static_cast<std::streamsize>(t.mid_tokens.size() * sizeof(int32_t)));
      }
      if (!t.target_tokens.empty()) {
        out_.write(reinterpret_cast<const char*>(t.target_tokens.data()),
                   static_cast<std::streamsize>(t.target_tokens.size() * sizeof(int32_t)));
      }
    }
    ++hdr_.num_samples;
  }

  void close() {
    if (!out_.is_open()) return;
    out_.seekp(0, std::ios::beg);
    out_.write(reinterpret_cast<const char*>(&hdr_), sizeof(hdr_));
    out_.flush();
    out_.close();
  }

  uint32_t num_samples() const noexcept { return hdr_.num_samples; }

 private:
  std::string path_;
  std::ofstream out_;
  ContentShardHeader hdr_{};
};

// Lightweight on-disk index entry for random-access streaming without loading 5+ GB into RAM!
struct ContentSampleIndex {
  uint32_t shard_id = 0;
  uint64_t byte_offset = 0;
  uint16_t approx_seq_len = 0;
  uint8_t mode = 0;
};

inline void index_content_shard(const std::string& path,
                                uint32_t shard_id,
                                std::vector<ContentSampleIndex>& out_index,
                                int stack_k = 2) {
  std::ifstream in(path, std::ios::binary);
  if (!in) throw std::runtime_error("index_content_shard: cannot open " + path);
  ContentShardHeader hdr{};
  in.read(reinterpret_cast<char*>(&hdr), sizeof(hdr));
  if (!in || std::memcmp(hdr.magic, kContentShardMagic, 4) != 0 ||
      hdr.version != kContentShardVersion || hdr.feat_dim != kContentFeatDim) {
    throw std::runtime_error("index_content_shard: invalid header in " + path);
  }
  out_index.reserve(out_index.size() + hdr.num_samples);
  for (uint32_t s = 0; s < hdr.num_samples; ++s) {
    const uint64_t off = static_cast<uint64_t>(in.tellg());
    uint32_t num_turns = 0;
    uint8_t meta[4]{};
    in.read(reinterpret_cast<char*>(&num_turns), sizeof(uint32_t));
    in.read(reinterpret_cast<char*>(meta), sizeof(meta));
    if (!in) throw std::runtime_error("index_content_shard: truncated sample in " + path);
    int total_len = 0;
    for (uint32_t t = 0; t < num_turns; ++t) {
      uint32_t lens[4]{};
      in.read(reinterpret_cast<char*>(lens), sizeof(lens));
      if (!in) throw std::runtime_error("index_content_shard: truncated turn in " + path);
      total_len += static_cast<int>(lens[0] + lens[2] + lens[3]);
      if (lens[1] >= 2) {
        const int n_ac = static_cast<int>(lens[1]) - 2;
        total_len += 2 + 1 + (n_ac + stack_k - 1) / stack_k;
      }
      const std::streamoff skip =
          static_cast<std::streamoff>(lens[1]) * kContentFeatDim * sizeof(uint16_t) +
          static_cast<std::streamoff>(lens[0] + lens[2] + lens[3]) * sizeof(int32_t);
      in.seekg(skip, std::ios::cur);
      if (!in) throw std::runtime_error("index_content_shard: seek failed in " + path);
    }
    ContentSampleIndex idx{};
    idx.shard_id = shard_id;
    idx.byte_offset = off;
    idx.approx_seq_len = static_cast<uint16_t>(std::min(65535, total_len));
    idx.mode = meta[0];
    out_index.push_back(idx);
  }
}

inline ContentSampleRecord read_content_sample_at(std::ifstream& in, uint64_t byte_offset) {
  in.clear();
  in.seekg(static_cast<std::streamoff>(byte_offset), std::ios::beg);
  ContentSampleRecord rec{};
  uint32_t num_turns = 0;
  uint8_t meta[4]{};
  in.read(reinterpret_cast<char*>(&num_turns), sizeof(uint32_t));
  in.read(reinterpret_cast<char*>(meta), sizeof(meta));
  if (!in) throw std::runtime_error("read_content_sample_at: failed reading sample header");
  rec.mode = meta[0];
  rec.turns.resize(num_turns);
  for (uint32_t t = 0; t < num_turns; ++t) {
    uint32_t lens[4]{};
    in.read(reinterpret_cast<char*>(lens), sizeof(lens));
    if (!in) throw std::runtime_error("read_content_sample_at: failed reading turn header");
    auto& tr = rec.turns[t];
    tr.audio_frames = lens[1];
    tr.audio_bf16.resize(static_cast<size_t>(lens[1]) * kContentFeatDim);
    tr.prefix_tokens.resize(lens[0]);
    tr.mid_tokens.resize(lens[2]);
    tr.target_tokens.resize(lens[3]);
    if (!tr.audio_bf16.empty()) {
      in.read(reinterpret_cast<char*>(tr.audio_bf16.data()),
              static_cast<std::streamsize>(tr.audio_bf16.size() * sizeof(uint16_t)));
    }
    if (!tr.prefix_tokens.empty()) {
      in.read(reinterpret_cast<char*>(tr.prefix_tokens.data()),
              static_cast<std::streamsize>(tr.prefix_tokens.size() * sizeof(int32_t)));
    }
    if (!tr.mid_tokens.empty()) {
      in.read(reinterpret_cast<char*>(tr.mid_tokens.data()),
              static_cast<std::streamsize>(tr.mid_tokens.size() * sizeof(int32_t)));
    }
    if (!tr.target_tokens.empty()) {
      in.read(reinterpret_cast<char*>(tr.target_tokens.data()),
              static_cast<std::streamsize>(tr.target_tokens.size() * sizeof(int32_t)));
    }
    if (!in) throw std::runtime_error("read_content_sample_at: truncated turn body");
  }
  return rec;
}

}  // namespace v4
