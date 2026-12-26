#include "audio/sensevoice_hip.hpp"
#include "common/content_shard_format.hpp"

#include "rwkv/inference/rwkv_tokenizer.hpp"

#include <json/json.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

struct TurnJob {
  std::string wav_path;
  double start_s = 0.0;
  double end_s = -1.0;
  int channel = -1;  // -1 = mono/avg, 0 = left, 1 = right
  std::string prefix_text;
  std::string mid_text;
  std::string target_text;
};

struct SampleJob {
  uint8_t mode = v4::kContentModeZeroState;
  std::vector<TurnJob> turns;
};

struct CachedWav {
  std::string path;
  int sample_rate = 0;
  int channels = 0;
  std::vector<float> samples;  // interleaved [-1, 1]
};

bool load_wav_cached(const std::string& path, CachedWav& cache) {
  if (cache.path == path && !cache.samples.empty()) return true;
  cache = CachedWav{};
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
  uint16_t audio_fmt = 0, num_ch = 0, bits = 0;
  uint32_t sr = 0;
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
      std::memcpy(&sr, buf.data() + 4, 4);
      std::memcpy(&bits, buf.data() + 14, 2);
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
  if (sr == 0 || num_ch == 0 || raw_data.empty()) return false;
  if (audio_fmt == 1 && bits == 16) {
    const size_t n = raw_data.size() / 2;
    if (n < static_cast<size_t>(num_ch)) return false;
    cache.samples.resize(n);
    for (size_t i = 0; i < n; ++i) {
      const uint16_t u = static_cast<uint16_t>(raw_data[i * 2]) |
                         (static_cast<uint16_t>(raw_data[i * 2 + 1]) << 8);
      cache.samples[i] = static_cast<float>(static_cast<int16_t>(u)) * (1.0f / 32768.0f);
    }
  } else if (audio_fmt == 3 && bits == 32) {
    const size_t n = raw_data.size() / 4;
    if (n < static_cast<size_t>(num_ch)) return false;
    cache.samples.resize(n);
    std::memcpy(cache.samples.data(), raw_data.data(), n * sizeof(float));
  } else {
    return false;
  }
  cache.path = path;
  cache.sample_rate = static_cast<int>(sr);
  cache.channels = static_cast<int>(num_ch);
  return true;
}

// Reads mono/stereo PCM16/Float32 WAV + optional segment slicing + 16kHz resample
bool read_wav_segment_16k(const std::string& path,
                          double start_s,
                          double end_s,
                          int channel,
                          CachedWav& cache,
                          std::vector<float>& out_pcm) {
  if (!load_wav_cached(path, cache)) return false;
  const int sr = cache.sample_rate;
  const int ch = std::max(1, cache.channels);
  const size_t total_frames = cache.samples.size() / static_cast<size_t>(ch);
  const size_t f0 = (start_s > 0.0) ? std::min(total_frames, static_cast<size_t>(start_s * sr)) : 0;
  const size_t f1 = (end_s > start_s)
                        ? std::min(total_frames, static_cast<size_t>(std::ceil(end_s * sr)))
                        : total_frames;
  if (f1 <= f0) return false;

  const size_t n_frames = f1 - f0;
  std::vector<float> mono(n_frames);
  if (ch == 1) {
    std::copy(cache.samples.begin() + static_cast<ptrdiff_t>(f0),
              cache.samples.begin() + static_cast<ptrdiff_t>(f1),
              mono.begin());
  } else if (channel >= 0 && channel < ch) {
    for (size_t i = 0; i < n_frames; ++i) {
      mono[i] = cache.samples[(f0 + i) * static_cast<size_t>(ch) + static_cast<size_t>(channel)];
    }
  } else {
    const float inv_ch = 1.0f / static_cast<float>(ch);
    for (size_t i = 0; i < n_frames; ++i) {
      float acc = 0.0f;
      for (int c = 0; c < ch; ++c) acc += cache.samples[(f0 + i) * static_cast<size_t>(ch) + c];
      mono[i] = acc * inv_ch;
    }
  }

  if (sr == 16000) {
    out_pcm = std::move(mono);
    return true;
  }
  if (sr == 48000) {
    const size_t n16 = n_frames / 3;
    out_pcm.resize(n16);
    for (size_t i = 0; i < n16; ++i) {
      const size_t j = i * 3;
      out_pcm[i] = 0.25f * mono[j] + 0.50f * mono[j + 1] + 0.25f * mono[j + 2];
    }
    return true;
  }
  const size_t out_n = static_cast<size_t>(std::llround(double(n_frames) * 16000.0 / double(sr)));
  out_pcm.resize(out_n);
  const double ratio = double(sr) / 16000.0;
  for (size_t i = 0; i < out_n; ++i) {
    const double pos = i * ratio;
    const size_t idx = static_cast<size_t>(pos);
    const double frac = pos - double(idx);
    const float a = mono[std::min(idx, n_frames - 1)];
    const float b = mono[std::min(idx + 1, n_frames - 1)];
    out_pcm[i] = static_cast<float>(a + (b - a) * frac);
  }
  return true;
}

std::vector<int32_t> encode_i32(const rwkv7_server::TrieTokenizer& tok, const std::string& text) {
  std::vector<int32_t> out;
  if (text.empty()) return out;
  const auto ids = tok.encode(text);
  out.reserve(ids.size());
  for (int id : ids) out.push_back(static_cast<int32_t>(id));
  return out;
}

}  // namespace

int main(int argc, char** argv) {
  std::string manifest_jsonl;
  std::string sensevoice_st;
  std::string vocab_txt;
  std::string out_shard;
  int batch_size = 32;
  int chunk_samples = 512;
  double max_sec = 22.0;
  double min_sec = 0.25;
  bool load_tp_encoders = true;

  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    auto need = [&](const char* f) -> std::string {
      if (i + 1 >= argc) throw std::runtime_error(std::string("Missing value for ") + f);
      return argv[++i];
    };
    if (a == "--manifest") manifest_jsonl = need("--manifest");
    else if (a == "--sensevoice") sensevoice_st = need("--sensevoice");
    else if (a == "--vocab") vocab_txt = need("--vocab");
    else if (a == "--out") out_shard = need("--out");
    else if (a == "--batch-size") batch_size = std::stoi(need("--batch-size"));
    else if (a == "--chunk-samples") chunk_samples = std::stoi(need("--chunk-samples"));
    else if (a == "--max-sec") max_sec = std::stod(need("--max-sec"));
    else if (a == "--min-sec") min_sec = std::stod(need("--min-sec"));
    else if (a == "--no-sv-tp") load_tp_encoders = false;
    else {
      std::fprintf(stderr, "Unknown arg: %s\n", a.c_str());
      return 2;
    }
  }

  if (manifest_jsonl.empty() || sensevoice_st.empty() || vocab_txt.empty() || out_shard.empty()) {
    std::fprintf(stderr,
                 "Usage: duplex_extract_content --manifest in.jsonl --sensevoice sv.safetensors "
                 "--vocab rwkv_vocab.txt --out out.v4cb [--batch-size 32] [--max-sec 22.0]\n");
    return 1;
  }

  rwkv7_server::TrieTokenizer tokenizer;
  if (tokenizer.load(vocab_txt) != rwkv7_server::kTokenizerSuccess) {
    std::fprintf(stderr, "Failed to load vocab %s\n", vocab_txt.c_str());
    return 1;
  }

  v4::SenseVoiceHipEncoder encoder(sensevoice_st, batch_size, /*load_ctc=*/false, load_tp_encoders);

  // Parse manifest JSONL
  std::ifstream mf(manifest_jsonl);
  if (!mf) {
    std::fprintf(stderr, "Cannot open manifest %s\n", manifest_jsonl.c_str());
    return 1;
  }
  Json::CharReaderBuilder rb;
  std::vector<SampleJob> jobs;
  std::string line;
  while (std::getline(mf, line)) {
    if (line.empty()) continue;
    Json::Value obj;
    std::string errs;
    std::istringstream iss(line);
    if (!Json::parseFromStream(rb, iss, &obj, &errs) || !obj.isObject()) continue;
    SampleJob sj;
    sj.mode = static_cast<uint8_t>(obj.get("mode", 0).asInt());
    if (obj.isMember("turns") && obj["turns"].isArray()) {
      for (const auto& t : obj["turns"]) {
        TurnJob tj;
        tj.wav_path = t.get("wav", "").asString();
        tj.start_s = t.get("start_s", 0.0).asDouble();
        tj.end_s = t.get("end_s", -1.0).asDouble();
        tj.channel = t.get("channel", -1).asInt();
        tj.prefix_text = t.get("prefix", "").asString();
        tj.mid_text = t.get("mid", "").asString();
        tj.target_text = t.get("target", "").asString();
        sj.turns.push_back(std::move(tj));
      }
    } else {
      TurnJob tj;
      tj.wav_path = obj.get("wav", "").asString();
      tj.start_s = obj.get("start_s", 0.0).asDouble();
      tj.end_s = obj.get("end_s", -1.0).asDouble();
      tj.channel = obj.get("channel", -1).asInt();
      tj.prefix_text = obj.get("prefix", "").asString();
      tj.mid_text = obj.get("mid", "").asString();
      tj.target_text = obj.get("target", "").asString();
      sj.turns.push_back(std::move(tj));
    }
    if (!sj.turns.empty()) jobs.push_back(std::move(sj));
  }

  std::printf("[extract_content] Loaded %zu manifest samples -> writing %s\n",
              jobs.size(), out_shard.c_str());
  const auto t0 = std::chrono::steady_clock::now();

  v4::ContentShardWriter writer(out_shard);
  CachedWav wav_cache;
  size_t written = 0;
  size_t skipped = 0;
  uint64_t total_ac_frames = 0;
  uint64_t total_tgt_tokens = 0;

  for (size_t c0 = 0; c0 < jobs.size(); c0 += static_cast<size_t>(chunk_samples)) {
    const size_t c1 = std::min(jobs.size(), c0 + static_cast<size_t>(chunk_samples));

    struct AudioRef {
      size_t local_sample;
      size_t turn_idx;
      std::vector<std::array<float, v4::kSvLfrDim>> lfr;
    };
    std::vector<v4::ContentSampleRecord> recs(c1 - c0);
    std::vector<uint8_t> sample_ok(c1 - c0, 1);
    std::vector<AudioRef> audio_refs;

    for (size_t i = c0; i < c1; ++i) {
      const size_t li = i - c0;
      const auto& sj = jobs[i];
      auto& rec = recs[li];
      rec.mode = sj.mode;
      rec.turns.resize(sj.turns.size());
      for (size_t ti = 0; ti < sj.turns.size(); ++ti) {
        const auto& tj = sj.turns[ti];
        auto& tr = rec.turns[ti];
        tr.prefix_tokens = encode_i32(tokenizer, tj.prefix_text);
        tr.mid_tokens = encode_i32(tokenizer, tj.mid_text);
        tr.target_tokens = encode_i32(tokenizer, tj.target_text);
        if (!tj.wav_path.empty()) {
          std::vector<float> pcm;
          if (!read_wav_segment_16k(tj.wav_path, tj.start_s, tj.end_s, tj.channel, wav_cache, pcm)) {
            sample_ok[li] = 0;
            break;
          }
          const double dur = static_cast<double>(pcm.size()) / 16000.0;
          if (dur < min_sec || dur > max_sec) {
            sample_ok[li] = 0;
            break;
          }
          auto lfr = encoder.extract_lfr_16k(pcm.data(), pcm.size());
          if (lfr.empty()) {
            sample_ok[li] = 0;
            break;
          }
          audio_refs.push_back({li, ti, std::move(lfr)});
        }
      }
    }

    // Length-sort audio turns before batched SenseVoice GPU encoding for minimal padding waste!
    std::vector<size_t> order(audio_refs.size());
    std::iota(order.begin(), order.end(), 0);
    std::sort(order.begin(), order.end(), [&](size_t a, size_t b) {
      return audio_refs[a].lfr.size() < audio_refs[b].lfr.size();
    });

    std::vector<std::vector<std::array<float, v4::kSvLfrDim>>> sorted_lfrs;
    sorted_lfrs.reserve(order.size());
    for (size_t idx : order) sorted_lfrs.push_back(std::move(audio_refs[idx].lfr));

    const auto feats = encoder.encode_batch_lfr_features(sorted_lfrs);
    for (size_t k = 0; k < order.size(); ++k) {
      const auto& ref = audio_refs[order[k]];
      if (!sample_ok[ref.local_sample]) continue;
      auto& tr = recs[ref.local_sample].turns[ref.turn_idx];
      if (feats[k].num_acoustic <= 0) {
        sample_ok[ref.local_sample] = 0;
        continue;
      }
      tr.audio_frames = static_cast<uint32_t>(2 + feats[k].num_acoustic);
      tr.audio_bf16 = feats[k].frames_bf16;
    }

    for (size_t li = 0; li < recs.size(); ++li) {
      if (!sample_ok[li]) {
        ++skipped;
        continue;
      }
      for (const auto& tr : recs[li].turns) {
        if (tr.audio_frames >= 2) total_ac_frames += (tr.audio_frames - 2);
        total_tgt_tokens += tr.target_tokens.size();
      }
      writer.write_sample(recs[li]);
      ++written;
    }

    if (c1 % 5120 == 0 || c1 == jobs.size()) {
      const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
      std::printf("[extract_content] %zu/%zu done (written=%zu skipped=%zu, %.1f samp/s)\n",
                  c1, jobs.size(), written, skipped, written / std::max(sec, 1e-3));
      std::fflush(stdout);
    }
  }

  writer.close();
  const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  std::printf("[extract_content] COMPLETE: written=%zu skipped=%zu total_audio_h=%.2fh total_tgt_tok=%llu in %.1fs\n",
              written, skipped,
              static_cast<double>(total_ac_frames) * 0.06 / 3600.0,
              static_cast<unsigned long long>(total_tgt_tokens),
              sec);
  return 0;
}
