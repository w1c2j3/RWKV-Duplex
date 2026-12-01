#pragma once

#include "duplex/types.hpp"

#include <cstddef>
#include <cstdint>
#include <fstream>
#include <string>
#include <vector>

namespace duplex {

enum DuplexSampleFlags : uint16_t {
    kFlagNone           = 0,
    kFlagHasAudioFeat   = 1u << 0,
    kFlagHasToolChannel = 1u << 1,
    kFlagHasMimiCodes   = 1u << 2,
    kFlagBargeIn        = 1u << 3,
    kFlagBackchannel    = 1u << 4,
    kFlagToolCall       = 1u << 5,
};

struct DuplexSample {
    std::string sample_id;
    uint32_t num_frames = 0;
    uint32_t audio_feat_dim = 512;
    uint32_t mimi_num_codebooks = kMimiNumCodebooks;
    uint16_t flags = kFlagNone;

    // [num_frames * audio_feat_dim] raw IEEE-754 FP16 bits when kFlagHasAudioFeat is set
    std::vector<uint16_t> audio_feat_fp16;

    // Frame-locked 12.5 Hz (80ms) token & loss weight trajectories [num_frames]
    std::vector<int32_t> prev_text_tokens;
    std::vector<int32_t> target_text_tokens;
    std::vector<int32_t> prev_tool_tokens;
    std::vector<int32_t> target_tool_tokens;
    std::vector<float> text_loss_weights;
    std::vector<float> tool_loss_weights;

    // [num_frames * mimi_num_codebooks] (-1 on silent frames) when kFlagHasMimiCodes is set
    std::vector<int16_t> mimi_codes;
};

/**
 * Sequential writer for compact binary `.duplex` 12.5 Hz training shards ("RWKVDPX1").
 * Appends samples and writes a trailing uint64_t offset index on close() for O(1) random access.
 */
class DuplexShardWriter {
public:
    DuplexShardWriter(
        const std::string& path,
        uint32_t audio_feat_dim = 512,
        uint32_t mimi_num_codebooks = kMimiNumCodebooks
    );
    ~DuplexShardWriter();

    DuplexShardWriter(const DuplexShardWriter&) = delete;
    DuplexShardWriter& operator=(const DuplexShardWriter&) = delete;

    void write_sample(const DuplexSample& sample);
    void close();

    uint64_t num_samples() const noexcept { return offsets_.size(); }

private:
    std::string path_;
    uint32_t audio_feat_dim_ = 512;
    uint32_t mimi_num_codebooks_ = kMimiNumCodebooks;
    std::ofstream file_;
    std::vector<uint64_t> offsets_;
    bool closed_ = false;
};

/**
 * Random-access reader for `.duplex` binary shards.
 */
class DuplexShardReader {
public:
    explicit DuplexShardReader(const std::string& path);

    size_t num_samples() const noexcept { return offsets_.size(); }
    uint32_t audio_feat_dim() const noexcept { return audio_feat_dim_; }
    uint32_t mimi_num_codebooks() const noexcept { return mimi_num_codebooks_; }

    DuplexSample read_sample(size_t index) const;

private:
    std::string path_;
    uint32_t audio_feat_dim_ = 0;
    uint32_t mimi_num_codebooks_ = 0;
    std::vector<uint64_t> offsets_;
};

} // namespace duplex
