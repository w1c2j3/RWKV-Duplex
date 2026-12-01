#include "duplex/dataset.hpp"
#include "duplex/timeline_synthesizer.hpp"
#include "duplex/types.hpp"

#include <cuda_fp16.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

void print_usage(const char* prog) {
    std::printf(
        "Usage:\n"
        "  %s --demo-bilingual <out.duplex> [--samples N] [--audio-dim 512]\n"
        "  %s --manifest <in.tsv> --output <out.duplex> [--audio-dim 512]\n"
        "  %s --help\n",
        prog, prog, prog
    );
}

std::vector<uint16_t> make_synth_audio(int frames, uint32_t dim, float amp, int seed) {
    std::vector<uint16_t> out(static_cast<size_t>(frames) * dim);
    for (size_t i = 0; i < out.size(); ++i) {
        const float v = amp * std::sin(static_cast<float>(i + static_cast<size_t>(seed) * 29) * 0.037f);
        out[i] = __half_raw(__float2half(v)).x;
    }
    return out;
}

std::vector<std::string> split_char(const std::string& s, char delim) {
    std::vector<std::string> parts;
    std::stringstream ss(s);
    std::string item;
    while (std::getline(ss, item, delim)) {
        parts.push_back(item);
    }
    return parts;
}

duplex::DuplexSample build_demo_scenario(
    const duplex::DuplexTimelineSynthesizer& synth,
    int idx,
    uint32_t audio_dim
) {
    const int mode = idx % 5;
    const std::string sid = "demo_" + std::to_string(idx) + "_mode" + std::to_string(mode);

    if (mode == 0) {
        duplex::TimedTurn u{true, 80, 400, {}, make_synth_audio(4, audio_dim, 0.7f, idx),
                            false, false, 1, false, 80, {}, 240, {}};
        duplex::TimedTurn a{false, 480, 960, {{101, 560, 640}, {102, 640, 720}, {103, 720, 800}}, {},
                            false, false, 1, false, 80, {}, 240, {}};
        return synth.build_sample(sid, {u, a}, audio_dim, 160);
    }
    if (mode == 1) {
        duplex::TimedTurn u1{true, 80, 320, {}, make_synth_audio(3, audio_dim, 0.6f, idx),
                             false, false, 1, false, 80, {}, 240, {}};
        duplex::TimedTurn u2{true, 720, 1040, {}, make_synth_audio(4, audio_dim, 0.8f, idx + 1),
                             false, false, 1, false, 80, {}, 240, {}};
        duplex::TimedTurn a{false, 1120, 1440, {{201, 1200, 1280}}, {},
                            false, false, 1, false, 80, {}, 240, {}};
        return synth.build_sample(sid, {u1, u2, a}, audio_dim, 160);
    }
    if (mode == 2) {
        duplex::TimedTurn a{false, 320, 960, {{301, 400, 480}, {302, 560, 640}, {303, 720, 800}}, {},
                            false, false, 1, false, 80, {}, 240, {}};
        duplex::TimedTurn bc{true, 480, 640, {}, make_synth_audio(2, audio_dim, 0.4f, idx + 2),
                             true, false, 1, false, 80, {}, 240, {}};
        return synth.build_sample(sid, {a, bc}, audio_dim, 160);
    }
    if (mode == 3) {
        duplex::TimedTurn a{false, 320, 1040, {{401, 400, 480}, {402, 480, 560}, {403, 560, 640}}, {},
                            false, false, 1, false, 80, {}, 240, {}};
        duplex::TimedTurn barge{true, 640, 1040, {}, make_synth_audio(5, audio_dim, 1.1f, idx + 3),
                                false, true, 1, false, 80, {}, 240, {}};
        return synth.build_sample(sid, {a, barge}, audio_dim, 160);
    }

    duplex::TimedTurn a;
    a.is_user = false;
    a.start_ms = 240;
    a.end_ms = 1120;
    a.tokens = {{501, 320, 400}, {502, 400, 480}, {503, 480, 560}, {504, 1040, 1120}};
    a.has_tool_call = true;
    a.tool_trigger_offset_ms = 80;
    a.tool_call_tokens = {61, 62, 63};
    a.tool_exec_latency_ms = 160;
    a.tool_result_tokens = {71, 72};
    duplex::TimedTurn u{true, 0, 160, {}, make_synth_audio(2, audio_dim, 0.7f, idx + 4),
                        false, false, 1, false, 80, {}, 240, {}};
    return synth.build_sample(sid, {u, a}, audio_dim, 160);
}

std::vector<duplex::DuplexSample> load_manifest_samples(
    const std::string& manifest_path,
    const duplex::DuplexTimelineSynthesizer& synth,
    uint32_t audio_dim
) {
    std::ifstream in(manifest_path);
    if (!in) {
        throw std::runtime_error("cannot open manifest: " + manifest_path);
    }

    std::vector<duplex::DuplexSample> samples;
    bool in_sample = false;
    std::string sample_id;
    std::vector<duplex::TimedTurn> turns;

    auto flush_sample = [&]() {
        if (in_sample) {
            samples.push_back(synth.build_sample(sample_id, turns, audio_dim, 160));
            in_sample = false;
            sample_id.clear();
            turns.clear();
        }
    };

    std::string line;
    int line_no = 0;
    while (std::getline(in, line)) {
        ++line_no;
        if (line.empty() || line[0] == '#') continue;
        const auto cols = split_char(line, '\t');
        if (cols.empty()) continue;

        if (cols[0] == "SAMPLE") {
            flush_sample();
            if (cols.size() < 2) {
                throw std::runtime_error("manifest line " + std::to_string(line_no) + ": SAMPLE requires id");
            }
            in_sample = true;
            sample_id = cols[1];
        } else if (cols[0] == "TURN") {
            if (!in_sample || cols.size() < 5) {
                throw std::runtime_error("manifest line " + std::to_string(line_no) + ": invalid TURN");
            }
            duplex::TimedTurn t;
            t.is_user = (cols[1] == "user");
            t.start_ms = std::stoi(cols[2]);
            t.end_ms = std::stoi(cols[3]);
            if (cols[4] == "barge_in") t.is_barge_in = true;
            else if (cols[4] == "backchannel") t.is_backchannel = true;
            if (cols.size() >= 6 && !cols[5].empty()) {
                for (const auto& tok_spec : split_char(cols[5], ',')) {
                    const auto f = split_char(tok_spec, ':');
                    if (f.size() != 3) {
                        throw std::runtime_error("manifest line " + std::to_string(line_no) + ": bad tok spec");
                    }
                    t.tokens.push_back({std::stoi(f[0]), std::stoi(f[1]), std::stoi(f[2])});
                }
            }
            if (t.is_user && t.end_ms > t.start_ms) {
                const int frames = std::max(1, (t.end_ms - t.start_ms + 79) / 80);
                t.audio_feat_fp16 = make_synth_audio(frames, audio_dim, 0.8f, line_no);
            }
            turns.push_back(std::move(t));
        } else if (cols[0] == "TOOL") {
            if (!in_sample || turns.empty() || cols.size() < 5) {
                throw std::runtime_error("manifest line " + std::to_string(line_no) + ": invalid TOOL");
            }
            auto& t = turns.back();
            t.has_tool_call = true;
            t.tool_trigger_offset_ms = std::stoi(cols[1]);
            t.tool_exec_latency_ms = std::stoi(cols[2]);
            for (const auto& s : split_char(cols[3], ',')) {
                if (!s.empty()) t.tool_call_tokens.push_back(std::stoi(s));
            }
            for (const auto& s : split_char(cols[4], ',')) {
                if (!s.empty()) t.tool_result_tokens.push_back(std::stoi(s));
            }
        } else if (cols[0] == "END") {
            flush_sample();
        } else {
            throw std::runtime_error("manifest line " + std::to_string(line_no) + ": unknown tag " + cols[0]);
        }
    }
    flush_sample();
    return samples;
}

} // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        print_usage(argv[0]);
        return 1;
    }

    std::string demo_out;
    std::string manifest_in;
    std::string manifest_out;
    int num_samples = 5;
    uint32_t audio_dim = 512;

    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--help" || arg == "-h") {
            print_usage(argv[0]);
            return 0;
        } else if (arg == "--demo-bilingual" && i + 1 < argc) {
            demo_out = argv[++i];
        } else if (arg == "--manifest" && i + 1 < argc) {
            manifest_in = argv[++i];
        } else if (arg == "--output" && i + 1 < argc) {
            manifest_out = argv[++i];
        } else if (arg == "--samples" && i + 1 < argc) {
            num_samples = std::stoi(argv[++i]);
        } else if (arg == "--audio-dim" && i + 1 < argc) {
            audio_dim = static_cast<uint32_t>(std::stoul(argv[++i]));
        } else {
            std::fprintf(stderr, "Unknown or incomplete argument: %s\n", arg.c_str());
            print_usage(argv[0]);
            return 1;
        }
    }

    try {
        duplex::DuplexTimelineSynthesizer synth;
        std::vector<duplex::DuplexSample> samples;
        std::string out_path;

        if (!demo_out.empty()) {
            out_path = demo_out;
            for (int i = 0; i < num_samples; ++i) {
                samples.push_back(build_demo_scenario(synth, i, audio_dim));
            }
        } else if (!manifest_in.empty() && !manifest_out.empty()) {
            out_path = manifest_out;
            samples = load_manifest_samples(manifest_in, synth, audio_dim);
        } else {
            print_usage(argv[0]);
            return 1;
        }

        if (samples.empty()) {
            std::fprintf(stderr, "No samples generated.\n");
            return 1;
        }

        {
            duplex::DuplexShardWriter writer(out_path, audio_dim);
            for (const auto& s : samples) {
                writer.write_sample(s);
            }
            writer.close();
        }

        duplex::DuplexShardReader reader(out_path);
        std::printf("[duplex_pack] wrote %zu sample(s) to %s (audio_dim=%u)\n",
                    reader.num_samples(), out_path.c_str(), reader.audio_feat_dim());
        const auto first = reader.read_sample(0);
        std::printf("%s", synth.format_timeline_ascii(first, 24).c_str());
    } catch (const std::exception& e) {
        std::fprintf(stderr, "duplex_pack error: %s\n", e.what());
        return 1;
    }

    return 0;
}
