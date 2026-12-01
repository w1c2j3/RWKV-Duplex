#include "duplex/dataset.hpp"

#include <cstring>
#include <stdexcept>

namespace duplex {

namespace {

constexpr char kMagic[8] = {'R', 'W', 'K', 'V', 'D', 'P', 'X', '1'};
constexpr uint32_t kFormatVersion = 1;

struct ShardHeader {
    char magic[8];
    uint32_t version;
    uint32_t audio_feat_dim;
    uint32_t mimi_num_codebooks;
    uint32_t reserved;
    uint64_t num_samples;
    uint64_t index_offset;
};

static_assert(sizeof(ShardHeader) == 40, "ShardHeader must be 40 bytes");

template <typename T>
void write_pod(std::ostream& os, const T& val) {
    os.write(reinterpret_cast<const char*>(&val), sizeof(T));
}

template <typename T>
void read_pod(std::istream& is, T& val) {
    is.read(reinterpret_cast<char*>(&val), sizeof(T));
}

template <typename T>
void write_vec(std::ostream& os, const std::vector<T>& v) {
    if (!v.empty()) {
        os.write(reinterpret_cast<const char*>(v.data()),
                 static_cast<std::streamsize>(v.size() * sizeof(T)));
    }
}

template <typename T>
void read_vec(std::istream& is, std::vector<T>& v, size_t count) {
    v.resize(count);
    if (count > 0) {
        is.read(reinterpret_cast<char*>(v.data()),
                static_cast<std::streamsize>(count * sizeof(T)));
    }
}

} // namespace

DuplexShardWriter::DuplexShardWriter(
    const std::string& path,
    uint32_t audio_feat_dim,
    uint32_t mimi_num_codebooks
)
    : path_(path),
      audio_feat_dim_(audio_feat_dim),
      mimi_num_codebooks_(mimi_num_codebooks),
      file_(path, std::ios::binary | std::ios::trunc) {
    if (!file_) {
        throw std::runtime_error("DuplexShardWriter: failed to open " + path);
    }
    ShardHeader hdr{};
    std::memcpy(hdr.magic, kMagic, sizeof(kMagic));
    hdr.version = kFormatVersion;
    hdr.audio_feat_dim = audio_feat_dim_;
    hdr.mimi_num_codebooks = mimi_num_codebooks_;
    write_pod(file_, hdr);
    if (!file_) {
        throw std::runtime_error("DuplexShardWriter: failed writing header");
    }
}

DuplexShardWriter::~DuplexShardWriter() {
    if (!closed_) {
        try {
            close();
        } catch (...) {
        }
    }
}

void DuplexShardWriter::write_sample(const DuplexSample& sample) {
    if (closed_) {
        throw std::runtime_error("DuplexShardWriter: cannot write to closed shard");
    }
    if (sample.audio_feat_dim != audio_feat_dim_ ||
        sample.mimi_num_codebooks != mimi_num_codebooks_) {
        throw std::runtime_error("DuplexShardWriter: sample dimensions do not match shard header");
    }
    const size_t T = sample.num_frames;
    if (sample.prev_text_tokens.size() != T ||
        sample.target_text_tokens.size() != T ||
        sample.text_loss_weights.size() != T) {
        throw std::runtime_error("DuplexShardWriter: text trajectory length mismatch");
    }

    uint16_t flags = sample.flags;
    if (!sample.audio_feat_fp16.empty()) {
        if (sample.audio_feat_fp16.size() != T * audio_feat_dim_) {
            throw std::runtime_error("DuplexShardWriter: audio_feat_fp16 size mismatch");
        }
        flags |= kFlagHasAudioFeat;
    } else {
        flags &= static_cast<uint16_t>(~kFlagHasAudioFeat);
    }

    const bool has_tool = !sample.prev_tool_tokens.empty() ||
                          !sample.target_tool_tokens.empty() ||
                          !sample.tool_loss_weights.empty();
    if (has_tool) {
        if (sample.prev_tool_tokens.size() != T ||
            sample.target_tool_tokens.size() != T ||
            sample.tool_loss_weights.size() != T) {
            throw std::runtime_error("DuplexShardWriter: tool trajectory length mismatch");
        }
        flags |= kFlagHasToolChannel;
    } else {
        flags &= static_cast<uint16_t>(~kFlagHasToolChannel);
    }

    if (!sample.mimi_codes.empty()) {
        if (sample.mimi_codes.size() != T * mimi_num_codebooks_) {
            throw std::runtime_error("DuplexShardWriter: mimi_codes size mismatch");
        }
        flags |= kFlagHasMimiCodes;
    } else {
        flags &= static_cast<uint16_t>(~kFlagHasMimiCodes);
    }

    const auto pos = file_.tellp();
    if (pos < 0) {
        throw std::runtime_error("DuplexShardWriter: tellp failed");
    }
    offsets_.push_back(static_cast<uint64_t>(pos));

    const uint32_t id_len = static_cast<uint32_t>(sample.sample_id.size());
    write_pod(file_, id_len);
    if (id_len > 0) {
        file_.write(sample.sample_id.data(), static_cast<std::streamsize>(id_len));
    }
    write_pod(file_, sample.num_frames);
    write_pod(file_, sample.audio_feat_dim);
    write_pod(file_, sample.mimi_num_codebooks);
    write_pod(file_, flags);

    if (flags & kFlagHasAudioFeat) {
        write_vec(file_, sample.audio_feat_fp16);
    }
    write_vec(file_, sample.prev_text_tokens);
    write_vec(file_, sample.target_text_tokens);
    write_vec(file_, sample.text_loss_weights);
    if (flags & kFlagHasToolChannel) {
        write_vec(file_, sample.prev_tool_tokens);
        write_vec(file_, sample.target_tool_tokens);
        write_vec(file_, sample.tool_loss_weights);
    }
    if (flags & kFlagHasMimiCodes) {
        write_vec(file_, sample.mimi_codes);
    }
    if (!file_) {
        throw std::runtime_error("DuplexShardWriter: write error on sample " + sample.sample_id);
    }
}

void DuplexShardWriter::close() {
    if (closed_) return;
    closed_ = true;

    const auto idx_pos = file_.tellp();
    if (idx_pos < 0) {
        throw std::runtime_error("DuplexShardWriter: tellp failed before index");
    }
    const uint64_t index_offset = static_cast<uint64_t>(idx_pos);
    write_vec(file_, offsets_);

    file_.seekp(0, std::ios::beg);
    ShardHeader hdr{};
    std::memcpy(hdr.magic, kMagic, sizeof(kMagic));
    hdr.version = kFormatVersion;
    hdr.audio_feat_dim = audio_feat_dim_;
    hdr.mimi_num_codebooks = mimi_num_codebooks_;
    hdr.num_samples = static_cast<uint64_t>(offsets_.size());
    hdr.index_offset = index_offset;
    write_pod(file_, hdr);
    file_.flush();
    if (!file_) {
        throw std::runtime_error("DuplexShardWriter: failed finalizing shard " + path_);
    }
    file_.close();
}

DuplexShardReader::DuplexShardReader(const std::string& path) : path_(path) {
    std::ifstream file(path_, std::ios::binary);
    if (!file) {
        throw std::runtime_error("DuplexShardReader: failed to open " + path_);
    }
    ShardHeader hdr{};
    read_pod(file, hdr);
    if (!file || std::memcmp(hdr.magic, kMagic, sizeof(kMagic)) != 0) {
        throw std::runtime_error("DuplexShardReader: invalid magic in " + path_);
    }
    if (hdr.version != kFormatVersion) {
        throw std::runtime_error("DuplexShardReader: unsupported version in " + path_);
    }
    audio_feat_dim_ = hdr.audio_feat_dim;
    mimi_num_codebooks_ = hdr.mimi_num_codebooks;

    file.seekg(static_cast<std::streamoff>(hdr.index_offset), std::ios::beg);
    read_vec(file, offsets_, static_cast<size_t>(hdr.num_samples));
    if (!file) {
        throw std::runtime_error("DuplexShardReader: failed reading offset index in " + path_);
    }
}

DuplexSample DuplexShardReader::read_sample(size_t index) const {
    if (index >= offsets_.size()) {
        throw std::out_of_range("DuplexShardReader::read_sample index out of range");
    }
    std::ifstream file(path_, std::ios::binary);
    if (!file) {
        throw std::runtime_error("DuplexShardReader: failed to reopen " + path_);
    }
    file.seekg(static_cast<std::streamoff>(offsets_[index]), std::ios::beg);

    DuplexSample sample;
    uint32_t id_len = 0;
    read_pod(file, id_len);
    if (id_len > 0) {
        sample.sample_id.resize(id_len);
        file.read(sample.sample_id.data(), static_cast<std::streamsize>(id_len));
    }
    read_pod(file, sample.num_frames);
    read_pod(file, sample.audio_feat_dim);
    read_pod(file, sample.mimi_num_codebooks);
    read_pod(file, sample.flags);

    const size_t T = sample.num_frames;
    if (sample.flags & kFlagHasAudioFeat) {
        read_vec(file, sample.audio_feat_fp16, T * sample.audio_feat_dim);
    }
    read_vec(file, sample.prev_text_tokens, T);
    read_vec(file, sample.target_text_tokens, T);
    read_vec(file, sample.text_loss_weights, T);
    if (sample.flags & kFlagHasToolChannel) {
        read_vec(file, sample.prev_tool_tokens, T);
        read_vec(file, sample.target_tool_tokens, T);
        read_vec(file, sample.tool_loss_weights, T);
    }
    if (sample.flags & kFlagHasMimiCodes) {
        read_vec(file, sample.mimi_codes, T * sample.mimi_num_codebooks);
    }
    if (!file) {
        throw std::runtime_error("DuplexShardReader: truncated sample at index " + std::to_string(index));
    }
    return sample;
}

} // namespace duplex
