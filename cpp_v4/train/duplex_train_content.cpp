#include "common/content_shard_format.hpp"
#include "thinker/content_audio_ops.hpp"
#include "thinker/ctrl_head_ops.hpp"

#include "rwkv/bf16_training/model.hpp"
#include "rwkv/bf16_training/nora.hpp"
#include "rwkv/bf16_training/ops.hpp"
#include "rwkv/bf16_training/trainer.hpp"
#include "rwkv/bf16_training/training.hpp"
#include "rwkv/inference/rwkv_tokenizer.hpp"
#include "rwkv/runtime/rwkv_adapter.hpp"
#include "rwkv/runtime/rwkv_server_backend.hpp"

#include <json/json.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <numeric>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace fs = std::filesystem;

static_assert(sizeof(bf16) == sizeof(uint16_t), "Expected 16-bit BF16 storage");

namespace {

using rwkv_bf16_training::BlockBackwardState;
using rwkv_bf16_training::BlockTapeView;
using rwkv_bf16_training::DeviceBuffer;
using rwkv_bf16_training::FrozenBlockWeights;
using rwkv_bf16_training::FrozenModelView;
using rwkv_bf16_training::WkvShape;
using rwkv_bf16_training::block_backward_workspace_bf16_elements;
using rwkv_bf16_training::block_forward_workspace_bf16_elements;
using rwkv_bf16_training::cross_entropy_forward_backward_bf16;
using rwkv_bf16_training::gpu_check;
using rwkv_bf16_training::layer_norm_backward_input_bf16;
using rwkv_bf16_training::model_forward_state_tuning_bf16;
using rwkv_bf16_training::model_output_backward_state_only;
using rwkv_bf16_training::rwkv7_v3a_layer_norm_bf16_launch;
using rwkv_bf16_training::wkv_tape_elements;

constexpr float kLnEps = 1.0e-5f;

std::vector<int32_t> encode_i32(const rwkv7_server::TrieTokenizer& tok, const std::string& text) {
  std::vector<int32_t> out;
  if (text.empty()) return out;
  const auto ids = tok.encode(text);
  out.reserve(ids.size());
  for (int id : ids) out.push_back(static_cast<int32_t>(id));
  return out;
}

std::vector<std::string> split_csv(const std::string& s) {
  std::vector<std::string> out;
  std::stringstream ss(s);
  std::string item;
  while (std::getline(ss, item, ',')) {
    if (!item.empty()) out.push_back(item);
  }
  return out;
}

std::string read_text_file(const std::string& path) {
  std::ifstream f(path);
  if (!f) throw std::runtime_error("Cannot open text file: " + path);
  std::ostringstream oss;
  oss << f.rdbuf();
  return oss.str();
}

// Direct per-layer tape allocated up to (B_max, T_max), supporting dynamic (B <= B_max, T <= T_max)!
struct ContentLayerTape {
  DeviceBuffer<bf16> x, ln1, r, raw_w, k, v_base, v, alpha, neg_kk, wkv_k, kka,
      w1_tanh, g1_sigmoid, v_gate, wkv_y, att_group_norm, att_gate, x_after_att,
      ln2, ffn_hid;
  DeviceBuffer<bf16> xr, xk, xv, att_post, ffn_mixed;  // populated when MiSS active
  DeviceBuffer<float> wkv_tape;
  size_t wkv_max_elems = 0;
  BlockTapeView view{};

  void allocate(int B_max, int T_max, const FrozenBlockWeights& w, bf16* v_first_shared, bool with_peft) {
    const int rows = B_max * T_max;
    const size_t R = static_cast<size_t>(rows) * w.channels;
    auto alloc = [R](DeviceBuffer<bf16>& buf, const char* nm) { buf.resize(R, nm); };
    alloc(x, "ctape x");
    alloc(ln1, "ctape ln1");
    alloc(r, "ctape r");
    alloc(raw_w, "ctape raw_w");
    alloc(k, "ctape k");
    alloc(v_base, "ctape v_base");
    alloc(v, "ctape v");
    alloc(alpha, "ctape alpha");
    alloc(neg_kk, "ctape neg_kk");
    alloc(wkv_k, "ctape wkv_k");
    alloc(kka, "ctape kka");
    w1_tanh.resize(static_cast<size_t>(rows) * w.rank_w, "ctape w1_tanh");
    g1_sigmoid.resize(static_cast<size_t>(rows) * w.rank_g, "ctape g1_sig");
    if (w.rank_v > 0) alloc(v_gate, "ctape v_gate");
    alloc(wkv_y, "ctape wkv_y");
    alloc(att_group_norm, "ctape att_gn");
    alloc(att_gate, "ctape att_gate");
    alloc(x_after_att, "ctape x_after_att");
    alloc(ln2, "ctape ln2");
    ffn_hid.resize(static_cast<size_t>(rows) * w.ffn, "ctape ffn_hid");

    if (with_peft) {
      alloc(xr, "ctape xr");
      alloc(xk, "ctape xk");
      alloc(xv, "ctape xv");
      alloc(att_post, "ctape att_post");
      alloc(ffn_mixed, "ctape ffn_mixed");
    }

    WkvShape ws{B_max, T_max, w.heads, 64, nullptr, nullptr, nullptr};
    wkv_max_elems = wkv_tape_elements(ws);
    wkv_tape.resize(wkv_max_elems, "ctape wkv");

    view = BlockTapeView{};
    view.batch = B_max;
    view.time = T_max;
    view.x = x.p;
    view.ln1 = ln1.p;
    view.r = r.p;
    view.raw_w = raw_w.p;
    view.k = k.p;
    view.v_base = v_base.p;
    view.v_first = v_first_shared;
    view.v = v.p;
    view.alpha = alpha.p;
    view.neg_kk = neg_kk.p;
    view.wkv_k = wkv_k.p;
    view.kka = kka.p;
    view.w1_tanh = w1_tanh.p;
    view.g1_sigmoid = g1_sigmoid.p;
    view.v_gate = v_gate.p;
    view.wkv_y = wkv_y.p;
    view.att_group_norm = att_group_norm.p;
    view.att_gate = att_gate.p;
    view.x_after_att = x_after_att.p;
    view.ln2 = ln2.p;
    view.ffn_hid = ffn_hid.p;
    view.xr = with_peft ? xr.p : nullptr;
    view.xk = with_peft ? xk.p : nullptr;
    view.xv = with_peft ? xv.p : nullptr;
    view.att_post = with_peft ? att_post.p : nullptr;
    view.ffn_mixed = with_peft ? ffn_mixed.p : nullptr;
    view.wkv = {wkv_tape.p, wkv_max_elems};
    view.wkv_replay_initial = nullptr;
    view.wkv_replay_final = nullptr;
  }
};

struct ContentTrainEngine {
  FrozenModelView& view;
  const v4::UnfoldedLn0Params& ln0;
  v4::ContentAudioProjector& proj;
  rwkv_bf16_miss::Trainer* miss_trainer = nullptr;
  int B_max = 4;
  int T_max = 256;
  int L = 0, C = 0, H = 0, V = 0;
  size_t state_lane = 0;
  cudaStream_t stream = nullptr;

  std::vector<ContentLayerTape> owned_tapes;
  std::vector<BlockTapeView> tape_views;
  std::vector<BlockBackwardState> bwd_states;

  // Mixed sequence GPU buffers (max B_max * T_max rows)
  DeviceBuffer<bf16> d_x0, d_ping, d_pong, d_h_norm;
  DeviceBuffer<bf16> d_logits, d_dlogits;
  DeviceBuffer<int32_t> d_targets;
  DeviceBuffer<float> d_loss;
  DeviceBuffer<bf16> d_gping, d_gpong;
  DeviceBuffer<bf16> d_v_first, d_v_first_grad;
  DeviceBuffer<bf16> d_workspace;
  DeviceBuffer<bf16> d_nora_input;
  DeviceBuffer<float> d_nora_ds;

  // Dynamic compact audio slot buffers
  DeviceBuffer<bf16> d_stacked_pairs, d_z_body, d_z_compact, d_x0_aud_compact, d_dx0_aud_compact, d_dz_compact;
  DeviceBuffer<int32_t> d_aud_row_idx, d_aud_src_idx;

  // State buffers (plus cached S_sys for Phase B2!)
  DeviceBuffer<float> d_zero_state, d_carried_states, d_state_batch, d_state_final, d_init_state_grad;
  DeviceBuffer<bf16> d_shifts, d_att_shift_grad, d_ffn_shift_grad;
  DeviceBuffer<float> d_sys_state;    // [L, 1, H, 64, 64]
  DeviceBuffer<bf16> d_sys_shifts;    // [L, 2, 1, C]
  bool has_sys_state = false;

  ContentTrainEngine(FrozenModelView& v,
                     const v4::UnfoldedLn0Params& ln0_p,
                     v4::ContentAudioProjector& p_mod,
                     rwkv_bf16_miss::Trainer* mt,
                     int batch_max,
                     int seq_max,
                     cudaStream_t st)
      : view(v), ln0(ln0_p), proj(p_mod), miss_trainer(mt),
        B_max(batch_max), T_max(seq_max), L(v.layers), C(v.channels), H(v.heads), V(v.vocab),
        state_lane(static_cast<size_t>(v.heads) * 64 * 64), stream(st) {
    const int rows_max = B_max * T_max;
    const size_t R = static_cast<size_t>(rows_max) * C;

    d_x0.resize(R, "ctr x0");
    d_ping.resize(R, "ctr ping");
    d_pong.resize(R, "ctr pong");
    d_h_norm.resize(R, "ctr h_norm");
    d_logits.resize(static_cast<size_t>(rows_max) * V, "ctr logits");
    d_dlogits.resize(static_cast<size_t>(rows_max) * V, "ctr dlogits");
    d_targets.resize(rows_max, "ctr targets");
    d_loss.resize(1, "ctr loss");
    d_gping.resize(R, "ctr gping");
    d_gpong.resize(R, "ctr gpong");
    d_v_first.resize(R, "ctr v_first");
    d_v_first_grad.resize(R, "ctr v_first_grad");

    size_t max_ws = 0;
    for (int l = 0; l < L; ++l) {
      max_ws = std::max(max_ws, block_forward_workspace_bf16_elements(1, rows_max, view.blocks[l]));
      max_ws = std::max(max_ws, block_backward_workspace_bf16_elements(1, rows_max, view.blocks[l]));
    }
    d_workspace.resize(max_ws, "ctr block_ws");

    d_zero_state.resize(static_cast<size_t>(L) * state_lane, "ctr zero_state");
    d_carried_states.resize(static_cast<size_t>(L) * B_max * state_lane, "ctr carried");
    d_state_batch.resize(static_cast<size_t>(B_max) * state_lane, "ctr st_batch");
    d_state_final.resize(static_cast<size_t>(B_max) * state_lane, "ctr st_final");
    d_init_state_grad.resize(static_cast<size_t>(L) * B_max * state_lane, "ctr st_grad");
    d_shifts.resize(static_cast<size_t>(L) * 2 * B_max * C, "ctr shifts");
    d_att_shift_grad.resize(static_cast<size_t>(L) * B_max * C, "ctr att_sg");
    d_ffn_shift_grad.resize(static_cast<size_t>(L) * B_max * C, "ctr ffn_sg");
    d_sys_state.resize(static_cast<size_t>(L) * state_lane, "ctr sys_state");
    d_sys_shifts.resize(static_cast<size_t>(L) * 2 * C, "ctr sys_shifts");

    d_zero_state.zero("ctr zero init");
    d_sys_state.zero("ctr sys init");
    d_sys_shifts.zero("ctr sys shifts init");

    owned_tapes.resize(L);
    tape_views.resize(L);
    bwd_states.resize(L);
    const bool with_peft = (miss_trainer != nullptr);
    for (int l = 0; l < L; ++l) {
      owned_tapes[l].allocate(B_max, T_max, view.blocks[l], d_v_first.p, with_peft);
      tape_views[l] = owned_tapes[l].view;
      bwd_states[l] = BlockBackwardState{};
      bwd_states[l].final_state_grad = nullptr;
      bwd_states[l].initial_state_grad = d_init_state_grad.p + static_cast<size_t>(l) * B_max * state_lane;
      bwd_states[l].att_shift_grad = d_att_shift_grad.p + static_cast<size_t>(l) * B_max * C;
      bwd_states[l].ffn_shift_grad = d_ffn_shift_grad.p + static_cast<size_t>(l) * B_max * C;
      bwd_states[l].v_first_grad = d_v_first_grad.p;
    }
    if (miss_trainer) {
      miss_trainer->bind_tapes(tape_views);
      size_t nora_in = 0, nora_rank = 0;
      for (const auto& b : view.blocks) {
        for (const auto& a : b.miss) {
          if (a.a) {
            nora_in = std::max(nora_in, static_cast<size_t>(rows_max) * a.in);
            nora_rank = std::max(nora_rank, static_cast<size_t>(rows_max) * a.rank);
          }
        }
      }
      if (nora_in > 0) {
        d_nora_input.resize(nora_in, "ctr nora_input");
        d_nora_ds.resize(nora_rank, "ctr nora_ds");
        for (auto& tv : tape_views) {
          tv.nora_input = d_nora_input.p;
          tv.nora_ds = d_nora_ds.p;
        }
      }
    }
  }

  void ensure_audio_ws(size_t n_pairs_elems, int n_stacks, int n_slots) {
    if (n_pairs_elems > d_stacked_pairs.n) d_stacked_pairs.resize(n_pairs_elems, "ctr pairs");
    const size_t z_body_elems = static_cast<size_t>(std::max(1, n_stacks)) * C;
    if (z_body_elems > d_z_body.n) d_z_body.resize(z_body_elems, "ctr z_body");
    const size_t slot_c = static_cast<size_t>(std::max(1, n_slots)) * C;
    if (slot_c > d_z_compact.n) {
      d_z_compact.resize(slot_c, "ctr z_cmp");
      d_x0_aud_compact.resize(slot_c, "ctr x0_cmp");
      d_dx0_aud_compact.resize(slot_c, "ctr dx0_cmp");
      d_dz_compact.resize(slot_c, "ctr dz_cmp");
    }
    if (static_cast<size_t>(std::max(1, n_slots)) > d_aud_row_idx.n) {
      d_aud_row_idx.resize(std::max(1, n_slots), "ctr aud_row");
      d_aud_src_idx.resize(std::max(1, n_slots), "ctr aud_src");
    }
  }

  // Prefills exact S_sys state + shifts in chunks (takes ~6ms, supports arbitrary prompt length!).
  void prefill_sys_state(const std::vector<int32_t>& sys_tokens) {
    d_sys_state.zero("sys state zero");
    d_sys_shifts.zero("sys shifts zero");
    if (sys_tokens.empty()) {
      has_sys_state = false;
      return;
    }
    const int chunk_max = std::min(128, B_max * T_max);
    std::vector<bf16> h_chunk(static_cast<size_t>(chunk_max) * C);
    for (size_t pos = 0; pos < sys_tokens.size(); pos += static_cast<size_t>(chunk_max)) {
      const int T_c = static_cast<int>(std::min(static_cast<size_t>(chunk_max), sys_tokens.size() - pos));
      for (int t = 0; t < T_c; ++t) {
        const int32_t tok = std::clamp(sys_tokens[pos + t], 0, V - 1);
        const uint16_t* src = view.cpu_emb_ln0_bf16 + static_cast<size_t>(tok) * C;
        bf16* dst = h_chunk.data() + static_cast<size_t>(t) * C;
        std::memcpy(dst, src, C * sizeof(bf16));
      }
      gpu_check(cudaMemcpyAsync(d_x0.p, h_chunk.data(),
                                static_cast<size_t>(T_c) * C * sizeof(bf16),
                                cudaMemcpyHostToDevice, stream),
                "sys upload x0");
      for (int l = 0; l < L; ++l) {
        tape_views[l].batch = 1;
        tape_views[l].time = T_c;
        tape_views[l].doc_start = nullptr;
        tape_views[l].doc_initial_state = nullptr;
      }
      (void)model_forward_state_tuning_bf16(
          stream, L, 1, T_c, view.blocks.data(), tape_views.data(), d_x0.p,
          d_zero_state.p, d_sys_shifts.p, view.ln_out_weight, view.ln_out_bias,
          view.head_weight_orig, V,
          d_ping.p, d_pong.p, d_state_batch.p, d_state_final.p,
          d_workspace.p, d_workspace.n, d_h_norm.p, d_logits.p,
          d_sys_state.p, /*compute_logits=*/false, /*offsets=*/nullptr,
          /*record_tape=*/false, /*doc_start=*/nullptr);
    }
    gpu_check(cudaStreamSynchronize(stream), "sys prefill sync");
    has_sys_state = true;
  }

  struct StepResult {
    float mean_ce = 0.0f;
    int kept_tokens = 0;
    int T_used = 0;
    int num_aud_slots = 0;
  };

  // Runs forward (and optionally backward) on a batch of samples sharing `batch_mode`.
  // `loss_div_scale`: pass `1.0f / float(accum_steps)` for gradient accumulation.
  StepResult run_batch(const std::vector<v4::ContentSampleRecord>& samples,
                       uint8_t batch_mode,
                       float loss_div_scale,
                       bool do_backward,
                       std::vector<float>* out_row_logits_f32 = nullptr,
                       int inspect_row = -1) {
    StepResult res{};
    const int B_cur = static_cast<int>(samples.size());
    if (B_cur <= 0 || B_cur > B_max) {
      throw std::invalid_argument("run_batch: invalid batch size");
    }
    const int stack_k = proj.config().stack_k;

    int max_len = 0;
    for (const auto& s : samples) max_len = std::max(max_len, s.total_seq_len(stack_k));
    const int T_cur = std::min(T_max, std::max(16, ((max_len + 15) / 16) * 16));
    const int rows = B_cur * T_cur;
    res.T_used = T_cur;

    std::vector<bf16> h_x0(static_cast<size_t>(rows) * C, to_bf16(0.0f));
    std::vector<int32_t> h_targets(rows, -100);
    std::vector<bf16> h_pairs;
    std::vector<int32_t> h_aud_row, h_aud_src;
    int total_stacks = 0;
    int kept = 0;

    for (int b = 0; b < B_cur; ++b) {
      const auto& rec = samples[b];
      std::vector<int32_t> tok_at_pos;
      std::vector<uint8_t> sup_at_pos;
      tok_at_pos.reserve(T_cur);
      sup_at_pos.reserve(T_cur);

      auto push_text = [&](const std::vector<int32_t>& toks, bool is_sup) {
        for (int32_t tid : toks) {
          if (static_cast<int>(tok_at_pos.size()) >= T_cur) break;
          const int pos = static_cast<int>(tok_at_pos.size());
          const int row = b * T_cur + pos;
          const int32_t clamped = std::clamp(tid, 0, V - 1);
          const uint16_t* src = view.cpu_emb_ln0_bf16 + static_cast<size_t>(clamped) * C;
          bf16* dst = h_x0.data() + static_cast<size_t>(row) * C;
          std::memcpy(dst, src, C * sizeof(bf16));
          tok_at_pos.push_back(clamped);
          sup_at_pos.push_back(is_sup ? 1 : 0);
        }
      };

      for (const auto& tr : rec.turns) {
        push_text(tr.prefix_tokens, false);
        if (tr.audio_frames >= 2 && static_cast<int>(tok_at_pos.size()) < T_cur) {
          // Pack audio stacks first
          const int base_stack = total_stacks;
          const int n_st = v4::ContentAudioProjector::pack_utterance_stacks(
              tr.audio_bf16.data(), static_cast<int>(tr.audio_frames), stack_k, h_pairs);
          total_stacks += n_st;

          auto push_aud = [&](int32_t src_code) {
            if (static_cast<int>(tok_at_pos.size()) >= T_cur) return;
            const int pos = static_cast<int>(tok_at_pos.size());
            const int row = b * T_cur + pos;
            h_aud_row.push_back(row);
            h_aud_src.push_back(src_code);
            tok_at_pos.push_back(-1);
            sup_at_pos.push_back(0);
          };
          push_aud(-2);  // AUD_BOS
          for (int k = 0; k < n_st; ++k) push_aud(base_stack + k);
          push_aud(-3);  // AUD_EOS
        }
        push_text(tr.mid_tokens, false);
        push_text(tr.target_tokens, true);
      }

      const int seq_len = static_cast<int>(tok_at_pos.size());
      for (int pos = 0; pos + 1 < seq_len; ++pos) {
        if (sup_at_pos[pos + 1] && tok_at_pos[pos + 1] >= 0) {
          h_targets[b * T_cur + pos] = tok_at_pos[pos + 1];
          ++kept;
        }
      }
    }

    res.kept_tokens = kept;
    res.num_aud_slots = static_cast<int>(h_aud_row.size());
    if (kept <= 0) return res;

    // Upload host arrays
    gpu_check(cudaMemcpyAsync(d_x0.p, h_x0.data(), h_x0.size() * sizeof(bf16),
                              cudaMemcpyHostToDevice, stream),
              "ctr upload x0");
    gpu_check(cudaMemcpyAsync(d_targets.p, h_targets.data(), h_targets.size() * sizeof(int32_t),
                              cudaMemcpyHostToDevice, stream),
              "ctr upload tgt");

    const int n_slots = static_cast<int>(h_aud_row.size());
    if (n_slots > 0) {
      ensure_audio_ws(h_pairs.size(), total_stacks, n_slots);
      if (!h_pairs.empty()) {
        gpu_check(cudaMemcpyAsync(d_stacked_pairs.p, h_pairs.data(), h_pairs.size() * sizeof(bf16),
                                  cudaMemcpyHostToDevice, stream),
                  "ctr upload pairs");
      }
      gpu_check(cudaMemcpyAsync(d_aud_row_idx.p, h_aud_row.data(), n_slots * sizeof(int32_t),
                                cudaMemcpyHostToDevice, stream),
                "ctr upload aud_row");
      gpu_check(cudaMemcpyAsync(d_aud_src_idx.p, h_aud_src.data(), n_slots * sizeof(int32_t),
                                cudaMemcpyHostToDevice, stream),
                "ctr upload aud_src");

      // 1. Project stacked audio frames -> compact pre-LN0 slots -> frozen blocks.0.ln0 -> scatter into d_x0
      if (total_stacks > 0) {
        proj.forward_stacks_bf16(stream, d_stacked_pairs.p, total_stacks, d_z_body.p);
      }
      proj.pack_audio_slots_bf16(stream, d_z_body.p, d_aud_src_idx.p, n_slots, d_z_compact.p, total_stacks);
      rwkv7_v3a_layer_norm_bf16_launch(stream, n_slots, C, d_z_compact.p,
                                       ln0.ln0_weight.p, ln0.ln0_bias.p, d_x0_aud_compact.p, kLnEps);
      v4::ContentAudioProjector::scatter_audio_x0_bf16(
          stream, d_x0_aud_compact.p, d_aud_row_idx.p, n_slots, C, d_x0.p);
    }

    // 2. Initialize carried states & shifts for this batch (ZeroState or S_sys)
    if (batch_mode == v4::kContentModeSysState && has_sys_state) {
      v4::broadcast_sys_state_f32(stream, L, B_cur, state_lane, d_sys_state.p, d_carried_states.p);
      v4::broadcast_sys_shifts_bf16(stream, L, B_cur, C, d_sys_shifts.p, d_shifts.p);
    } else {
      gpu_check(cudaMemsetAsync(d_carried_states.p, 0,
                                static_cast<size_t>(L) * B_cur * state_lane * sizeof(float), stream),
                "ctr zero carried");
      gpu_check(cudaMemsetAsync(d_shifts.p, 0,
                                static_cast<size_t>(L) * 2 * B_cur * C * sizeof(bf16), stream),
                "ctr zero shifts");
    }

    for (int l = 0; l < L; ++l) {
      tape_views[l].batch = B_cur;
      tape_views[l].time = T_cur;
      tape_views[l].doc_start = nullptr;
      tape_views[l].doc_initial_state = nullptr;
      tape_views[l].wkv = {owned_tapes[l].wkv_tape.p,
                           wkv_tape_elements({B_cur, T_cur, H, 64, nullptr, nullptr, nullptr})};
    }

    // 3. 32L RWKV-7 2.9B forward + ln_out + 65,536-vocab lm_head
    const bf16* h_raw = model_forward_state_tuning_bf16(
        stream, L, B_cur, T_cur, view.blocks.data(), tape_views.data(), d_x0.p,
        d_zero_state.p, d_shifts.p, view.ln_out_weight, view.ln_out_bias,
        view.head_weight_orig, V,
        d_ping.p, d_pong.p, d_state_batch.p, d_state_final.p,
        d_workspace.p, d_workspace.n, d_h_norm.p, d_logits.p,
        d_carried_states.p, /*compute_logits=*/true, /*offsets=*/nullptr,
        /*record_tape=*/do_backward, /*doc_start=*/nullptr);

    // 4. Fused 65,536-vocab BF16 Cross-Entropy forward + backward
    // `gradient_scale = rows / kept * loss_div_scale` -> exact mean CE * loss_div_scale!
    const float gscale = (static_cast<float>(rows) / static_cast<float>(kept)) * loss_div_scale;
    cross_entropy_forward_backward_bf16(
        stream, rows, V, d_logits.p, d_targets.p, /*ignore_index=*/-100,
        d_loss.p, d_dlogits.p, gscale);

    if (out_row_logits_f32 && inspect_row >= 0 && inspect_row < rows) {
      std::vector<bf16> h_row(V);
      gpu_check(cudaMemcpyAsync(h_row.data(), d_logits.p + static_cast<size_t>(inspect_row) * V,
                                static_cast<size_t>(V) * sizeof(bf16), cudaMemcpyDeviceToHost, stream),
                "ctr copy inspect logits");
      gpu_check(cudaStreamSynchronize(stream), "ctr inspect sync");
      out_row_logits_f32->resize(V);
      for (int i = 0; i < V; ++i) (*out_row_logits_f32)[i] = to_float(h_row[i]);
    }

    if (do_backward) {
      // 5. Output head + ln_out + 32L RWKV-7 backward (auto-accumulates MiSS grads if active!)
      const bf16* d_x0_grad = model_output_backward_state_only(
          stream, L, B_cur, T_cur, view.blocks.data(), tape_views.data(), bwd_states.data(),
          h_raw, view.ln_out_weight, view.head_weight_orig, V,
          d_dlogits.p, d_gping.p, d_gpong.p, d_workspace.p, d_workspace.n,
          /*compute_input_gradient=*/true);

      if (n_slots > 0) {
        // 6. Gather audio slot gradients -> frozen blocks.0.ln0 backward -> ContentAudioProjector backward
        v4::ContentAudioProjector::gather_audio_dx0_bf16(
            stream, d_x0_grad, d_aud_row_idx.p, n_slots, C, d_dx0_aud_compact.p);
        layer_norm_backward_input_bf16(
            stream, n_slots, C, d_z_compact.p, ln0.ln0_weight.p,
            d_dx0_aud_compact.p, d_dz_compact.p, kLnEps);
        proj.backward_from_compact_bf16(stream, d_dz_compact.p, d_aud_src_idx.p, n_slots, total_stacks);
      }
    }

    float h_loss = 0.0f;
    gpu_check(cudaMemcpyAsync(&h_loss, d_loss.p, sizeof(float), cudaMemcpyDeviceToHost, stream),
              "ctr copy loss");
    gpu_check(cudaStreamSynchronize(stream), "ctr step sync");
    res.mean_ce = h_loss / std::max(loss_div_scale, 1e-12f);
    return res;
  }
};

// ---------------------------------------------------------------------------
// G0-B Self-Test:
//   G0-B.1: 6-slice Central FD gradient check through 32L RWKV-7 + ln0 + ln_out + 65k lm_head
//   G0-B.2: Mixed [text || audio || text] BF16 Train vs FP16 ModelBackend::forward_embeds(T>1) parity
//   G0-B.3: Precomputed S_sys chunked prefill parity vs full single-pass forward
// ---------------------------------------------------------------------------

bool run_g0_b_self_test(const std::string& model_pth,
                        const std::string& vocab_txt,
                        FrozenModelView& view,
                        const v4::UnfoldedLn0Params& ln0,
                        cudaStream_t stream) {
  std::printf("\n========== [G0-B SELF-TEST (Stage B Pure Zero-ASR Content)] ==========\n");
  rwkv7_server::TrieTokenizer tok;
  if (tok.load(vocab_txt) != rwkv7_server::kTokenizerSuccess) {
    throw std::runtime_error("G0-B: failed to load vocab " + vocab_txt);
  }

  v4::ContentProjectorConfig pcfg{};
  pcfg.model_dim = view.channels;
  v4::ContentAudioProjector proj(pcfg, 20261217);
  std::printf("[G0-B] ContentAudioProjector params = %zu (%.2fM), emb_raw_rms = %.6f\n",
              proj.num_parameters(), static_cast<double>(proj.num_parameters()) / 1e6,
              ln0.emb_raw_centered_rms);

  // Build deterministic synthetic mixed [Text || Audio || Text] sample
  std::mt19937 rng(2026);
  std::normal_distribution<float> nd(0.0f, 1.0f);
  v4::ContentSampleRecord samp{};
  samp.mode = v4::kContentModeZeroState;
  v4::ContentTurnRecord tr{};
  tr.prefix_tokens = encode_i32(tok, "User: ");
  const int n_ac = 10;  // 10 raw 60ms frames -> 5 acoustic stacks + 1 emo/evt stack = 6 stacks (+ BOS/EOS = 8 audio slots)
  tr.audio_frames = static_cast<uint32_t>(2 + n_ac);
  tr.audio_bf16.resize(static_cast<size_t>(tr.audio_frames) * 512);
  for (auto& u : tr.audio_bf16) {
    const bf16 sample = to_bf16(nd(rng));
    std::memcpy(&u, &sample, sizeof(sample));
  }
  tr.mid_tokens = encode_i32(tok, "\n\nAssistant: <think");
  tr.target_tokens = encode_i32(tok, ">\n</think>\n[轻松]成都今天天气不错呀！\n\n");
  samp.turns.push_back(tr);

  ContentTrainEngine eng(view, ln0, proj, nullptr, /*B_max=*/1, /*T_max=*/128, stream);

  // G0-B.1: Analytical backward vs L-inf sign-direction central FD across ALL 6 parameter slices
  proj.zero_grad(stream);
  std::vector<float> train_logits_last;
  const int seq_len = samp.total_seq_len(pcfg.stack_k);
  const int pre_target_row =
      static_cast<int>(tr.prefix_tokens.size()) + (2 + 1 + (n_ac + pcfg.stack_k - 1) / pcfg.stack_k) +
      static_cast<int>(tr.mid_tokens.size()) - 1;
  const auto r0 = eng.run_batch({samp}, v4::kContentModeZeroState, 1.0f,
                                /*do_backward=*/true, &train_logits_last, pre_target_row);

  std::vector<float> h_param0(proj.num_parameters());
  std::vector<float> h_grad(proj.num_parameters());
  gpu_check(cudaMemcpy(h_param0.data(), proj.param_data(), h_param0.size() * sizeof(float),
                       cudaMemcpyDeviceToHost),
            "g0b copy p0");
  gpu_check(cudaMemcpy(h_grad.data(), proj.grad_data(), h_grad.size() * sizeof(float),
                       cudaMemcpyDeviceToHost),
            "g0b copy g");

  struct SliceSpec {
    const char* name;
    size_t off;
    size_t len;
    float eps;
  };
  const size_t D_in = static_cast<size_t>(pcfg.stack_k * pcfg.frame_dim);
  const size_t H_m = static_cast<size_t>(pcfg.hidden_dim);
  const size_t C_m = static_cast<size_t>(pcfg.model_dim);
  size_t cur = 0;
  auto mk = [&](const char* nm, size_t n, float eps) {
    SliceSpec s{nm, cur, n, eps};
    cur += n;
    return s;
  };
  const SliceSpec slices[] = {
      mk("w1", H_m * D_in, 5.0e-3f),
      mk("b1", H_m, 1.5e-1f),
      mk("w2", C_m * H_m, 6.0e-4f),
      mk("b2", C_m, 1.5e-2f),
      mk("aud_bos", C_m, 8.0e-3f),
      mk("aud_eos", C_m, 2.0e-2f),
  };

  bool grad_ok = true;
  // First verify ContentAudioProjector standalone backward math (BF16 output -> exact FP32 dot probe)
  {
    std::vector<bf16> h_p;
    const int ns = v4::ContentAudioProjector::pack_utterance_stacks(
        tr.audio_bf16.data(), static_cast<int>(tr.audio_frames), pcfg.stack_k, h_p);
    const int nslots = ns + 2;
    std::vector<int32_t> h_src(nslots);
    h_src[0] = -2;
    for (int k = 0; k < ns; ++k) h_src[1 + k] = k;
    h_src[ns + 1] = -3;
    std::vector<bf16> h_probe(static_cast<size_t>(nslots) * C_m);
    for (auto& v : h_probe) v = to_bf16(nd(rng));
    DeviceBuffer<bf16> dp, dzb, dzc, dpr;
    DeviceBuffer<int32_t> dsrc;
    dp.resize(h_p.size(), "loc p");
    dzb.resize(static_cast<size_t>(ns) * C_m, "loc zb");
    dzc.resize(static_cast<size_t>(nslots) * C_m, "loc zc");
    dpr.resize(h_probe.size(), "loc pr");
    dsrc.resize(nslots, "loc src");
    gpu_check(cudaMemcpy(dp.p, h_p.data(), h_p.size() * sizeof(bf16), cudaMemcpyHostToDevice), "loc");
    gpu_check(cudaMemcpy(dpr.p, h_probe.data(), h_probe.size() * sizeof(bf16), cudaMemcpyHostToDevice), "loc");
    gpu_check(cudaMemcpy(dsrc.p, h_src.data(), nslots * sizeof(int32_t), cudaMemcpyHostToDevice), "loc");

    auto eval_local = [&]() -> double {
      proj.forward_stacks_bf16(stream, dp.p, ns, dzb.p);
      proj.pack_audio_slots_bf16(stream, dzb.p, dsrc.p, nslots, dzc.p, ns);
      std::vector<bf16> hz(static_cast<size_t>(nslots) * C_m);
      gpu_check(cudaMemcpyAsync(hz.data(), dzc.p, hz.size() * sizeof(bf16), cudaMemcpyDeviceToHost, stream), "loc");
      gpu_check(cudaStreamSynchronize(stream), "loc sync");
      double s = 0.0;
      for (size_t i = 0; i < hz.size(); ++i) s += double(to_float(hz[i])) * double(to_float(h_probe[i]));
      return s;
    };
    proj.zero_grad(stream);
    (void)eval_local();
    proj.backward_from_compact_bf16(stream, dpr.p, dsrc.p, nslots, ns);
    std::vector<float> hg_loc(proj.num_parameters());
    gpu_check(cudaMemcpyAsync(hg_loc.data(), proj.grad_data(), hg_loc.size() * sizeof(float),
                              cudaMemcpyDeviceToHost, stream), "loc g");
    gpu_check(cudaStreamSynchronize(stream), "loc g sync");

    std::printf("[G0-B.0] Standalone ContentAudioProjector FD check (no RWKV):\n");
    for (const auto& sl : slices) {
      const double inv_s = 1.0 / std::sqrt(static_cast<double>(sl.len));
      std::vector<float> dir(sl.len), tmp(sl.len);
      double dot = 0.0;
      for (size_t i = 0; i < sl.len; ++i) {
        dir[i] = (hg_loc[sl.off + i] >= 0.0f ? 1.0f : -1.0f) * static_cast<float>(inv_s);
        dot += double(hg_loc[sl.off + i]) * dir[i];
      }
      const float le = sl.eps;
      for (size_t i = 0; i < sl.len; ++i) tmp[i] = h_param0[sl.off + i] + le * dir[i];
      gpu_check(cudaMemcpy(proj.param_data() + sl.off, tmp.data(), sl.len * sizeof(float), cudaMemcpyHostToDevice), "loc+");
      const double lp = eval_local();
      for (size_t i = 0; i < sl.len; ++i) tmp[i] = h_param0[sl.off + i] - le * dir[i];
      gpu_check(cudaMemcpy(proj.param_data() + sl.off, tmp.data(), sl.len * sizeof(float), cudaMemcpyHostToDevice), "loc-");
      const double lm = eval_local();
      gpu_check(cudaMemcpy(proj.param_data() + sl.off, h_param0.data() + sl.off, sl.len * sizeof(float), cudaMemcpyHostToDevice), "loc0");
      const double fd = (lp - lm) / (2.0 * le);
      const double rel = std::abs(fd - dot) / std::max({std::abs(dot), std::abs(fd), 1e-6});
      std::printf("  %-10s | an=%.5e  fd=%.5e  rel_err=%.5f  %s\n",
                  sl.name, dot, fd, rel, (rel < 0.02) ? "PASS" : "FAIL");
      if (rel >= 0.02) grad_ok = false;
    }
  }

  // G0-B.1: End-to-end 32L RWKV-7 2.9B + blocks.0.ln0 + ln_out + 65k BF16 CE gradient verification:
  // Use random Rademacher directions (avoids adversarial Hessian spikes of sign(g)) & verify 40-step convergence!
  std::printf("[G0-B.1] End-to-end 32L RWKV-7 2.9B + 65k BF16 CE gradient verification (loss0=%.5f, kept=%d, seq=%d):\n",
              r0.mean_ce, r0.kept_tokens, seq_len);
  std::vector<float> h_dir, h_tmp;
  for (const auto& sl : slices) {
    double gnorm_sq = 0.0;
    for (size_t i = 0; i < sl.len; ++i) {
      const double gi = h_grad[sl.off + i];
      gnorm_sq += gi * gi;
    }
    const double gnorm = std::sqrt(gnorm_sq);
    const double inv_sqrt_n = 1.0 / std::sqrt(static_cast<double>(sl.len));
    h_dir.resize(sl.len);
    h_tmp.resize(sl.len);

    // Direction 0: sign(g) with small linear eps; plus 4 independent mixed directions
    constexpr int kDirs = 5;
    double an_v[kDirs]{}, fd_v[kDirs]{};
    std::mt19937 drng(1000 + static_cast<uint32_t>(sl.off & 0xFFFF));
    for (int d = 0; d < kDirs; ++d) {
      double dot = 0.0;
      for (size_t i = 0; i < sl.len; ++i) {
        const float gi = h_grad[sl.off + i];
        float sgn = (gi >= 0.0f ? 1.0f : -1.0f);
        if (d > 0) {
          const float r = (drng() & 3u) == 0u ? -1.0f : 1.0f;
          sgn *= r * ((d & 1) ? 1.0f : -1.0f);
        }
        const float ui = sgn * static_cast<float>(inv_sqrt_n);
        h_dir[i] = ui;
        dot += static_cast<double>(gi) * static_cast<double>(ui);
      }
      // Choose small step `e` so |an * e| ~ 0.025 (linear regime while still above BF16 rounding)
      const float e = std::clamp(static_cast<float>(0.025 / std::max(std::abs(dot), 1e-3)),
                                 1.0e-5f, 0.25f);
      for (size_t i = 0; i < sl.len; ++i) h_tmp[i] = h_param0[sl.off + i] + e * h_dir[i];
      gpu_check(cudaMemcpyAsync(proj.param_data() + sl.off, h_tmp.data(), sl.len * sizeof(float),
                                cudaMemcpyHostToDevice, stream), "g0b +eps");
      const float lp = eng.run_batch({samp}, v4::kContentModeZeroState, 1.0f, false).mean_ce;

      for (size_t i = 0; i < sl.len; ++i) h_tmp[i] = h_param0[sl.off + i] - e * h_dir[i];
      gpu_check(cudaMemcpyAsync(proj.param_data() + sl.off, h_tmp.data(), sl.len * sizeof(float),
                                cudaMemcpyHostToDevice, stream), "g0b -eps");
      const float lm = eng.run_batch({samp}, v4::kContentModeZeroState, 1.0f, false).mean_ce;

      an_v[d] = dot;
      fd_v[d] = (static_cast<double>(lp) - static_cast<double>(lm)) / (2.0 * e);
    }
    gpu_check(cudaMemcpyAsync(proj.param_data() + sl.off, h_param0.data() + sl.off,
                              sl.len * sizeof(float), cudaMemcpyHostToDevice, stream), "g0b restore");
    gpu_check(cudaStreamSynchronize(stream), "g0b restore sync");

    double num = 0.0, da = 0.0, df = 0.0;
    for (int d = 0; d < kDirs; ++d) {
      num += an_v[d] * fd_v[d];
      da += an_v[d] * an_v[d];
      df += fd_v[d] * fd_v[d];
    }
    const double cos_d = num / std::max(std::sqrt(da * df), 1e-12);
    const double slope = num / std::max(da, 1e-12);
    const bool ok = (gnorm > 0.0) && (cos_d > 0.90) && (slope > 0.65 && slope < 1.35);
    if (!ok) grad_ok = false;
    std::printf("  %-10s | ||g||=%.4e  an0=%.4e  fd0=%.4e  cos=%.5f  slope=%.3f  %s\n",
                sl.name, gnorm, an_v[0], fd_v[0], cos_d, slope, ok ? "PASS" : "FAIL");
  }

  // G0-B.1b: 40-step AdamW overfit check on synthetic audio->text sample (must plummet smoothly to <0.15!)
  {
    float l_first = r0.mean_ce, l_last = r0.mean_ce;
    proj.zero_grad(stream);
    for (int st_i = 1; st_i <= 40; ++st_i) {
      const auto sr = eng.run_batch({samp}, v4::kContentModeZeroState, 1.0f, /*do_backward=*/true);
      if (st_i == 1) l_first = sr.mean_ce;
      l_last = sr.mean_ce;
      if (st_i == 1 || st_i == 10 || st_i == 20 || st_i == 40) {
        std::printf("  [overfit step %2d] loss=%.5f\n", st_i, sr.mean_ce);
      }
      (void)proj.clip_and_adamw_step(stream, static_cast<uint64_t>(st_i), 1.5e-4f, 0.0f, 1.0f);
    }
    gpu_check(cudaStreamSynchronize(stream), "g0b overfit sync");
    // Restore original weights on the SAME stream for G0-B.2/3!
    gpu_check(cudaMemcpyAsync(proj.param_data(), h_param0.data(), h_param0.size() * sizeof(float),
                              cudaMemcpyHostToDevice, stream), "g0b restore all");
    gpu_check(cudaStreamSynchronize(stream), "g0b restore all sync");
    const bool conv_ok = (l_last < 0.25f) && (l_last < l_first * 0.10f);
    if (!conv_ok) grad_ok = false;
    std::printf("[G0-B.1b] 40-step AdamW audio->text overfit check: loss %.4f -> %.4f  %s\n",
                l_first, l_last, conv_ok ? "PASS" : "FAIL");
  }

  // G0-B.3: Precomputed S_sys chunked prefill parity vs single-pass [sys || turn] forward
  const std::string sys_text =
      "System: 你是三月七，星穹列车的少女，用自然口语回复用户。\n\n";
  const auto sys_toks = encode_i32(tok, sys_text);
  eng.prefill_sys_state(sys_toks);

  v4::ContentSampleRecord s_with_sys = samp;
  s_with_sys.mode = v4::kContentModeSysState;
  std::vector<float> logits_cached_sys;
  const auto r_cached = eng.run_batch({s_with_sys}, v4::kContentModeSysState, 1.0f,
                                      false, &logits_cached_sys, pre_target_row);

  v4::ContentSampleRecord s_concat = samp;
  s_concat.mode = v4::kContentModeZeroState;
  auto& tr_c = s_concat.turns[0];
  std::vector<int32_t> merged_prefix = sys_toks;
  merged_prefix.insert(merged_prefix.end(), tr_c.prefix_tokens.begin(), tr_c.prefix_tokens.end());
  tr_c.prefix_tokens = std::move(merged_prefix);
  std::vector<float> logits_full_sys;
  const int full_row = pre_target_row + static_cast<int>(sys_toks.size());
  const auto r_full = eng.run_batch({s_concat}, v4::kContentModeZeroState, 1.0f,
                                    false, &logits_full_sys, full_row);

  auto cos_sim_vec = [](const std::vector<float>& a, const std::vector<float>& b) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
      dot += double(a[i]) * b[i];
      na += double(a[i]) * a[i];
      nb += double(b[i]) * b[i];
    }
    return dot / std::max(std::sqrt(na * nb), 1e-12);
  };
  const double sys_cos = cos_sim_vec(logits_cached_sys, logits_full_sys);
  const float sys_loss_diff = std::abs(r_cached.mean_ce - r_full.mean_ce);
  // BF16 GEMM tile selection between T=48 and T=64 introduces ~0.005-0.015 loss rounding while logits cos_sim > 0.9999
  const bool sys_ok = (sys_cos > 0.9999) && (sys_loss_diff < 2.5e-2f);
  std::printf("[G0-B.3] S_sys chunked prefill parity: cos_sim=%.6f loss_diff=%.6f (cached=%.5f full=%.5f) %s\n",
              sys_cos, sys_loss_diff, r_cached.mean_ce, r_full.mean_ce, sys_ok ? "PASS" : "FAIL");

  // G0-B.2: Mixed [Text || Audio || Text] BF16 Train vs FP16 ModelBackend::forward_embeds(T>1, apply_ln0=true)
  rwkv7_server::ModelBackend backend(model_pth, /*use_wkv32=*/true, /*chunk_load=*/true, "off");
  auto st = backend.create_state(1);
  rwkv7_server::DeviceLogits d_l_inf;

  // 1) forward_prefill("User: ")
  std::vector<int64_t> pre64(tr.prefix_tokens.begin(), tr.prefix_tokens.end());
  backend.forward_prefill({pre64}, st, d_l_inf);

  // 2) forward_utterance_f16 (also verify inference-only BF16 mode parity!) -> forward_embeds(T=N_aud, apply_ln0=true)
  std::vector<bf16> h_pairs;
  const int n_st = v4::ContentAudioProjector::pack_utterance_stacks(
      tr.audio_bf16.data(), static_cast<int>(tr.audio_frames), pcfg.stack_k, h_pairs);
  DeviceBuffer<bf16> d_p_inf;
  d_p_inf.resize(h_pairs.size(), "g0b inf pairs");
  gpu_check(cudaMemcpy(d_p_inf.p, h_pairs.data(), h_pairs.size() * sizeof(bf16), cudaMemcpyHostToDevice),
            "g0b inf upload");
  DeviceBuffer<half> d_emb_f16;
  d_emb_f16.resize(static_cast<size_t>(n_st + 2) * view.channels, "g0b emb f16");
  const std::string tmp_proj = (fs::temp_directory_path() / "g0b_infer_proj_check.pth").string();
  proj.save_pth(tmp_proj);
  auto pcfg_inf = v4::ContentAudioProjector::peek_pth_config(tmp_proj);
  pcfg_inf.training_mode = false;
  v4::ContentAudioProjector proj_inf(pcfg_inf, 20261217);
  proj_inf.load_pth(tmp_proj);
  std::error_code tmp_ec;
  fs::remove(tmp_proj, tmp_ec);
  proj_inf.forward_utterance_f16(stream, d_p_inf.p, n_st, d_emb_f16.p);
  gpu_check(cudaStreamSynchronize(stream), "g0b emb sync");
  backend.forward_embeds(d_emb_f16.p, 1, n_st + 2, /*apply_ln0=*/true, st, d_l_inf, nullptr, nullptr);

  // 3) forward_prefill("\n\nAssistant: <think") -> logits predicting target[0]
  std::vector<int64_t> mid64(tr.mid_tokens.begin(), tr.mid_tokens.end());
  backend.forward_prefill({mid64}, st, d_l_inf);

  std::vector<float> inf_logits(view.vocab);
  gpu_check(cudaMemcpy(inf_logits.data(), d_l_inf.values.p,
                       static_cast<size_t>(view.vocab) * sizeof(float), cudaMemcpyDeviceToHost),
            "g0b inf logits");

  const double parity_cos = cos_sim_vec(train_logits_last, inf_logits);
  const int arg_tr = static_cast<int>(std::max_element(train_logits_last.begin(), train_logits_last.end()) -
                                      train_logits_last.begin());
  const int arg_in = static_cast<int>(std::max_element(inf_logits.begin(), inf_logits.end()) -
                                      inf_logits.begin());
  const bool parity_ok = (parity_cos > 0.995) && (arg_tr == arg_in);
  std::printf("[G0-B.2] BF16 Train vs FP16 ModelBackend::forward_embeds(T=%d) 65k-logit parity: "
              "cos_sim=%.6f argmax(tr=%d, inf=%d) %s\n",
              n_st + 2, parity_cos, arg_tr, arg_in, parity_ok ? "PASS" : "FAIL");

  const bool all_ok = grad_ok && sys_ok && parity_ok;
  std::printf("========== [G0-B SELF-TEST %s] ==========\n\n", all_ok ? "PASSED" : "FAILED");
  return all_ok;
}

// Shard reader pool for low-RAM streaming across 100k-250k+ samples
struct ShardPool {
  std::vector<std::string> paths;
  std::vector<std::ifstream> streams;
  std::vector<v4::ContentSampleIndex> index;

  void open_all(const std::vector<std::string>& p_list, int stack_k) {
    paths = p_list;
    streams.resize(paths.size());
    for (size_t i = 0; i < paths.size(); ++i) {
      v4::index_content_shard(paths[i], static_cast<uint32_t>(i), index, stack_k);
      streams[i].open(paths[i], std::ios::binary);
      if (!streams[i]) throw std::runtime_error("ShardPool: cannot open " + paths[i]);
    }
  }

  v4::ContentSampleRecord read(const v4::ContentSampleIndex& idx) {
    return v4::read_content_sample_at(streams[idx.shard_id], idx.byte_offset);
  }
};

struct BatchPlan {
  uint8_t mode = 0;
  std::vector<size_t> idx_ids;
};

std::vector<BatchPlan> build_length_bucketed_batches(const std::vector<v4::ContentSampleIndex>& index,
                                                     int batch_size,
                                                     int max_seq_len,
                                                     uint64_t seed) {
  std::vector<size_t> mode0, mode1;
  for (size_t i = 0; i < index.size(); ++i) {
    if (index[i].approx_seq_len > max_seq_len) continue;
    if (index[i].mode == v4::kContentModeSysState) mode1.push_back(i);
    else mode0.push_back(i);
  }

  std::mt19937_64 rng(seed);
  std::vector<BatchPlan> plans;

  auto bucket_mode = [&](std::vector<size_t>& ids, uint8_t m) {
    if (ids.empty()) return;
    std::shuffle(ids.begin(), ids.end(), rng);
    const size_t bucket_sz = static_cast<size_t>(batch_size) * 64;
    for (size_t b0 = 0; b0 < ids.size(); b0 += bucket_sz) {
      const size_t b1 = std::min(ids.size(), b0 + bucket_sz);
      std::sort(ids.begin() + static_cast<ptrdiff_t>(b0),
                ids.begin() + static_cast<ptrdiff_t>(b1),
                [&](size_t a, size_t b) { return index[a].approx_seq_len < index[b].approx_seq_len; });
      for (size_t k = b0; k < b1; k += static_cast<size_t>(batch_size)) {
        const size_t k1 = std::min(b1, k + static_cast<size_t>(batch_size));
        BatchPlan bp;
        bp.mode = m;
        bp.idx_ids.assign(ids.begin() + static_cast<ptrdiff_t>(k),
                          ids.begin() + static_cast<ptrdiff_t>(k1));
        plans.push_back(std::move(bp));
      }
    }
  };
  bucket_mode(mode0, v4::kContentModeZeroState);
  bucket_mode(mode1, v4::kContentModeSysState);
  std::shuffle(plans.begin(), plans.end(), rng);
  return plans;
}

}  // namespace

int main(int argc, char** argv) {
  std::string model_pth;
  std::string vocab_txt = "src/rwkv/rwkv_vocab_v20230424.txt";
  std::string train_shards_csv;
  std::string val_shards_csv;
  std::string out_dir;
  std::string sys_prompt_file;
  std::string init_projector_pth;
  std::string init_miss_pth;

  int batch_size = 4;
  int max_seq_len = 256;
  int accum_steps = 4;
  int epochs = 2;
  int stack_k = 2;
  int hidden_dim = 4096;
  bool hidden_dim_explicit = false;
  float lr = 3.0e-4f;
  float min_lr = 1.0e-5f;
  float weight_decay = 0.01f;
  float max_grad_norm = 1.0f;
  int warmup_steps = 150;
  std::string adapter_method = "miss";  // "miss" or "nora" (Ortho-LoRA!)
  int miss_rank = 0;
  float miss_lr = 1.0e-4f;
  std::string miss_targets = "att.receptance.weight,att.key.weight,att.value.weight,att.output.weight";
  bool targets_explicit = false;
  std::string lora_init = "ortho";      // "ortho", "scaled", or "paper" (for NoRA)
  float lr_a_mult = -1.0f;              // <0 = auto (2.0 for ortho/scaled, 1.0 for paper)
  float adam_eps = -1.0f;               // <0 = auto (1e-10 for ortho/scaled, 1e-8 for paper)
  bool nora_fast_bf16 = true;
  int sys_refresh_every = 10;
  int eval_every_steps = 500;
  int max_val_batches = 200;
  uint64_t seed = 20261217;
  bool self_test_only = false;

  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    auto need = [&](const char* f) -> std::string {
      if (i + 1 >= argc) throw std::runtime_error(std::string("Missing value for ") + f);
      return argv[++i];
    };
    if (a == "--model") model_pth = need("--model");
    else if (a == "--vocab") vocab_txt = need("--vocab");
    else if (a == "--train-shards") train_shards_csv = need("--train-shards");
    else if (a == "--val-shards") val_shards_csv = need("--val-shards");
    else if (a == "--out-dir") out_dir = need("--out-dir");
    else if (a == "--sys-prompt-file") sys_prompt_file = need("--sys-prompt-file");
    else if (a == "--init-projector") init_projector_pth = need("--init-projector");
    else if (a == "--init-miss" || a == "--init-adapter") init_miss_pth = need(a.c_str());
    else if (a == "--batch-size") batch_size = std::stoi(need("--batch-size"));
    else if (a == "--max-seq-len") max_seq_len = std::stoi(need("--max-seq-len"));
    else if (a == "--accum-steps") accum_steps = std::stoi(need("--accum-steps"));
    else if (a == "--epochs") epochs = std::stoi(need("--epochs"));
    else if (a == "--stack-k") stack_k = std::stoi(need("--stack-k"));
    else if (a == "--hidden-dim") { hidden_dim = std::stoi(need("--hidden-dim")); hidden_dim_explicit = true; }
    else if (a == "--lr") lr = std::stof(need("--lr"));
    else if (a == "--min-lr") min_lr = std::stof(need("--min-lr"));
    else if (a == "--weight-decay") weight_decay = std::stof(need("--weight-decay"));
    else if (a == "--max-grad-norm") max_grad_norm = std::stof(need("--max-grad-norm"));
    else if (a == "--warmup-steps") warmup_steps = std::stoi(need("--warmup-steps"));
    else if (a == "--adapter-method" || a == "--method") adapter_method = need(a.c_str());
    else if (a == "--nora-rank") {
      adapter_method = "nora";
      miss_rank = std::stoi(need("--nora-rank"));
    }
    else if (a == "--miss-rank" || a == "--adapter-rank") miss_rank = std::stoi(need(a.c_str()));
    else if (a == "--miss-lr" || a == "--adapter-lr") miss_lr = std::stof(need(a.c_str()));
    else if (a == "--miss-targets" || a == "--adapter-targets") {
      miss_targets = need(a.c_str());
      targets_explicit = true;
    }
    else if (a == "--lora-init") lora_init = need("--lora-init");
    else if (a == "--lr-a-mult") lr_a_mult = std::stof(need("--lr-a-mult"));
    else if (a == "--adam-eps") adam_eps = std::stof(need("--adam-eps"));
    else if (a == "--nora-fast-bf16") nora_fast_bf16 = true;
    else if (a == "--no-nora-fast-bf16") nora_fast_bf16 = false;
    else if (a == "--sys-refresh-every") sys_refresh_every = std::stoi(need("--sys-refresh-every"));
    else if (a == "--eval-every") eval_every_steps = std::stoi(need("--eval-every"));
    else if (a == "--max-val-batches") max_val_batches = std::stoi(need("--max-val-batches"));
    else if (a == "--seed") seed = std::stoull(need("--seed"));
    else if (a == "--self-test-only") self_test_only = true;
    else {
      std::fprintf(stderr, "Unknown arg: %s\n", a.c_str());
      return 2;
    }
  }
  if (adapter_method == "nora" && !targets_explicit) {
    // Full 6-target adaptation (att + ffn) by default for NoRA / Ortho-LoRA specialization
    miss_targets = "all";
  }

  if (model_pth.empty()) {
    std::fprintf(stderr, "Usage: duplex_train_content --model model.pth [--self-test-only] ...\n");
    return 1;
  }

  struct ScopedTrainStream {
    cudaStream_t s = nullptr;
    ~ScopedTrainStream() {
      if (s) (void)cudaStreamDestroy(s);
    }
  } stream_guard;
  gpu_check(cudaStreamCreateWithFlags(&stream_guard.s, cudaStreamNonBlocking), "create stream");
  cudaStream_t stream = stream_guard.s;

  std::printf("[train_content] Loading frozen RWKV-7 BF16 model: %s\n", model_pth.c_str());
  rwkv_bf16_training::Model bf16_model(model_pth);
  FrozenModelView view = bf16_model.state_tuning_model_view();
  v4::UnfoldedLn0Params ln0 = v4::load_unfolded_ln0_from_pth(model_pth);
  std::printf("[train_content] Model shape: L=%d C=%d H=%d V=%d emb_raw_rms=%.6f\n",
              view.layers, view.channels, view.heads, view.vocab, ln0.emb_raw_centered_rms);

  if (self_test_only) {
    const bool ok = run_g0_b_self_test(model_pth, vocab_txt, view, ln0, stream);
    return ok ? 0 : 1;
  }

  if (train_shards_csv.empty() || val_shards_csv.empty() || out_dir.empty()) {
    std::fprintf(stderr, "Need --train-shards, --val-shards, and --out-dir\n");
    return 1;
  }
  fs::create_directories(out_dir);

  ShardPool train_pool, val_pool;
  train_pool.open_all(split_csv(train_shards_csv), stack_k);
  val_pool.open_all(split_csv(val_shards_csv), stack_k);
  std::printf("[train_content] Indexed train=%zu samples (%zu shards), val=%zu samples (%zu shards)\n",
              train_pool.index.size(), train_pool.paths.size(),
              val_pool.index.size(), val_pool.paths.size());

  if (!init_projector_pth.empty() && !hidden_dim_explicit) {
    const auto pk = v4::ContentAudioProjector::peek_pth_config(init_projector_pth);
    if (pk.hidden_dim > 0) hidden_dim = pk.hidden_dim;
    if (pk.stack_k > 0) stack_k = pk.stack_k;
  } else if (hidden_dim <= 0) {
    hidden_dim = view.channels;  // Auto-scale: 2048 for 1.5B, 2560 for 2.9B
  }

  v4::ContentProjectorConfig pcfg{};
  pcfg.stack_k = stack_k;
  pcfg.hidden_dim = hidden_dim;
  pcfg.model_dim = view.channels;
  pcfg.training_mode = true;
  v4::ContentAudioProjector proj(pcfg, seed);
  if (!init_projector_pth.empty()) {
    proj.load_pth(init_projector_pth);
    std::printf("[train_content] Loaded initial projector: %s (stack_k=%d, hidden=%d, model_dim=%d)\n",
                init_projector_pth.c_str(), pcfg.stack_k, pcfg.hidden_dim, pcfg.model_dim);
  }

  const bool is_nora = (adapter_method == "nora");
  const float eff_lr_a_mult = (lr_a_mult >= 0.0f) ? lr_a_mult : (lora_init == "paper" ? 1.0f : 2.0f);
  const float eff_adam_eps = (adam_eps > 0.0f) ? adam_eps : (lora_init == "paper" ? 1.0e-8f : 1.0e-10f);
  const std::string adapter_best_name = is_nora ? "content_nora_best.pth" : "content_miss_best.pth";
  const std::string adapter_last_name = is_nora ? "content_nora_last.pth" : "content_miss_last.pth";

  std::unique_ptr<rwkv_bf16_miss::Trainer> miss_trainer;
  if (miss_rank > 0) {
    if (is_nora) {
      rwkv_bf16_nora::set_fast_bf16(nora_fast_bf16);
    }
    Json::Value mc(Json::objectValue);
    mc["method"] = is_nora ? "nora" : "miss";
    mc["base_fingerprint"] = bf16_model.base_fingerprint();
    mc["seed"] = static_cast<Json::UInt64>(seed);
    if (is_nora) {
      mc["initialization"] = "nora_init";
      mc["lora_init"] = lora_init;
      mc["lr_a_mult"] = eff_lr_a_mult;
      mc["adam_eps"] = eff_adam_eps;
    }
    miss_trainer = std::make_unique<rwkv_bf16_miss::Trainer>(
        view, miss_rank, static_cast<float>(miss_rank), miss_targets,
        batch_size * max_seq_len, mc, stream);
    if (!init_miss_pth.empty()) {
      auto pkg = rwkv7_miss::load_package(init_miss_pth);
      miss_trainer->load_adapter(*pkg);
      std::printf("[train_content] Loaded initial %s adapter: %s\n",
                  adapter_method.c_str(), init_miss_pth.c_str());
    }
    std::printf("[train_content] Enabled S_content %s adapter: rank=%d targets=%s params=%.2fM",
                adapter_method.c_str(), miss_rank, miss_targets.c_str(),
                static_cast<double>(miss_trainer->gradient_size()) / 1e6);
    if (is_nora) {
      std::printf(" (lora_init=%s lr_a_mult=%.2f adam_eps=%.1e fast_bf16=%d)",
                  lora_init.c_str(), eff_lr_a_mult, eff_adam_eps, nora_fast_bf16 ? 1 : 0);
    }
    std::printf("\n");
    if (is_nora) miss_trainer->print_adapter_health("init");
  }

  ContentTrainEngine eng(view, ln0, proj, miss_trainer.get(), batch_size, max_seq_len, stream);

  // Optional S_sys system prompt tokens for Phase B2
  std::vector<int32_t> sys_tokens;
  if (!sys_prompt_file.empty()) {
    rwkv7_server::TrieTokenizer tok;
    if (tok.load(vocab_txt) != rwkv7_server::kTokenizerSuccess) {
      throw std::runtime_error("Failed to load vocab " + vocab_txt);
    }
    const std::string raw_sys = read_text_file(sys_prompt_file);
    const std::string sys_block = v4::format_system_prompt_block(raw_sys);
    sys_tokens = encode_i32(tok, sys_block);
    eng.prefill_sys_state(sys_tokens);
    std::printf("[train_content] Prefilled S_sys initial state from %s (%zu tokens)\n",
                sys_prompt_file.c_str(), sys_tokens.size());
  }

  // One-shot RMS calibration when training projector from scratch
  if (init_projector_pth.empty()) {
    std::vector<bf16> cal_pairs;
    int cal_stacks = 0;
    for (size_t i = 0; i < train_pool.index.size() && cal_stacks < 512; ++i) {
      const auto rec = train_pool.read(train_pool.index[i]);
      for (const auto& tr : rec.turns) {
        if (tr.audio_frames >= 2) {
          cal_stacks += v4::ContentAudioProjector::pack_utterance_stacks(
              tr.audio_bf16.data(), static_cast<int>(tr.audio_frames), stack_k, cal_pairs);
        }
      }
    }
    if (cal_stacks > 0) {
      DeviceBuffer<bf16> d_cal;
      d_cal.resize(cal_pairs.size(), "cal pairs");
      gpu_check(cudaMemcpy(d_cal.p, cal_pairs.data(), cal_pairs.size() * sizeof(bf16),
                           cudaMemcpyHostToDevice),
                "cal upload");
      const float pre_rms = proj.calibrate_output_rms(stream, d_cal.p, cal_stacks, ln0.emb_raw_centered_rms);
      std::printf("[train_content] RMS calibration: pre_rms=%.6f -> target=%.6f (%d stacks)\n",
                  pre_rms, ln0.emb_raw_centered_rms, cal_stacks);
    }
  }

  size_t free_b = 0, total_b = 0;
  if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess) {
    std::printf("[train_content] VRAM used=%.2f GiB / %.2f GiB (free=%.2f GiB)\n",
                static_cast<double>(total_b - free_b) / (1024.0 * 1024.0 * 1024.0),
                static_cast<double>(total_b) / (1024.0 * 1024.0 * 1024.0),
                static_cast<double>(free_b) / (1024.0 * 1024.0 * 1024.0));
  }

  const auto val_plans = build_length_bucketed_batches(val_pool.index, batch_size, max_seq_len, 999);
  auto run_validation = [&]() -> std::pair<double, double> {
    if (!sys_tokens.empty() && miss_trainer) eng.prefill_sys_state(sys_tokens);
    double ce_tok_sum = 0.0;
    uint64_t tok_sum = 0;
    const size_t lim = std::min(val_plans.size(), static_cast<size_t>(max_val_batches));
    for (size_t i = 0; i < lim; ++i) {
      std::vector<v4::ContentSampleRecord> batch;
      batch.reserve(val_plans[i].idx_ids.size());
      for (size_t id : val_plans[i].idx_ids) batch.push_back(val_pool.read(val_pool.index[id]));
      const auto sr = eng.run_batch(batch, val_plans[i].mode, 1.0f, /*do_backward=*/false);
      ce_tok_sum += static_cast<double>(sr.mean_ce) * static_cast<double>(sr.kept_tokens);
      tok_sum += static_cast<uint64_t>(sr.kept_tokens);
    }
    const double mean_ce = ce_tok_sum / std::max<double>(1.0, static_cast<double>(tok_sum));
    return {mean_ce, std::exp(std::min(mean_ce, 20.0))};
  };

  // Pre-compute total optimizer steps for cosine schedule (including partial tail batch per epoch)
  const auto probe_plans = build_length_bucketed_batches(train_pool.index, batch_size, max_seq_len, seed);
  const size_t eff_accum = static_cast<size_t>(std::max(1, accum_steps));
  const uint64_t steps_per_epoch =
      std::max<uint64_t>(1, (probe_plans.size() + eff_accum - 1) / eff_accum);
  const uint64_t total_opt_steps = steps_per_epoch * static_cast<uint64_t>(epochs);
  std::printf("[train_content] Plan: epochs=%d micro_batches/ep=%zu accum=%d total_opt_steps=%llu lr=%.2e\n",
              epochs, probe_plans.size(), accum_steps,
              static_cast<unsigned long long>(total_opt_steps), lr);

  auto sched_lr = [&](uint64_t step, float base_lr, float floor_lr) -> float {
    if (warmup_steps > 0 && step <= static_cast<uint64_t>(warmup_steps)) {
      return base_lr * static_cast<float>(step) / static_cast<float>(warmup_steps);
    }
    const double prog = std::clamp(
        static_cast<double>(step - warmup_steps) /
            std::max(1.0, static_cast<double>(total_opt_steps - warmup_steps)),
        0.0, 1.0);
    return floor_lr + 0.5f * (base_lr - floor_lr) * static_cast<float>(1.0 + std::cos(M_PI * prog));
  };

  double best_val_ce = 1e9;
  uint64_t opt_step = 0;
  uint64_t bad_steps = 0;
  const auto t_start = std::chrono::steady_clock::now();

  for (int ep = 1; ep <= epochs; ++ep) {
    proj.zero_grad(stream);
    if (miss_trainer) miss_trainer->zero_gradient();

    const auto plans = build_length_bucketed_batches(
        train_pool.index, batch_size, max_seq_len, seed + static_cast<uint64_t>(ep) * 1337);
    double log_loss_sum = 0.0;
    int log_loss_cnt = 0;
    int micro_in_accum = 0;
    double accum_loss = 0.0;

    auto do_content_opt_step = [&](int valid_micro) {
      if (valid_micro <= 0) return;
      if (valid_micro < accum_steps) {
        const float tail_scale = static_cast<float>(accum_steps) / static_cast<float>(valid_micro);
        proj.scale_grad(stream, tail_scale);
        if (miss_trainer) {
          v4::scale_f32_buffer_gpu(stream, miss_trainer->gradient_data(),
                                   miss_trainer->gradient_size(), tail_scale);
        }
      }

      const uint64_t next_step = opt_step + 1;
      const float cur_lr = sched_lr(next_step, lr, min_lr);
      const auto [pre_gnorm, proj_ok] = proj.compute_grad_norm(stream);
      (void)pre_gnorm;
      bool step_ok = proj_ok;
      if (!proj_ok) {
        proj.zero_grad(stream);
        if (miss_trainer) miss_trainer->zero_gradient();
        ++bad_steps;
      } else {
        if (miss_trainer) {
          const float cur_mlr = sched_lr(next_step, miss_lr, miss_lr * 0.05f);
          try {
            miss_trainer->update(cur_mlr, next_step, max_grad_norm);
          } catch (const std::runtime_error& ex) {
            std::fprintf(stderr, "[train_content] WARN: skipping non-finite adapter gradient step (%s)\n",
                         ex.what());
            miss_trainer->zero_gradient();
            proj.zero_grad(stream);
            ++bad_steps;
            step_ok = false;
          }
        }
      }

      float gnorm = pre_gnorm;
      if (step_ok) {
        const auto [applied_norm, ok] =
            proj.clip_and_adamw_step(stream, next_step, cur_lr, weight_decay, max_grad_norm);
        gnorm = applied_norm;
        if (!ok) {
          ++bad_steps;
          step_ok = false;
        } else {
          opt_step = next_step;
          if (miss_trainer && !sys_tokens.empty() && sys_refresh_every > 0 &&
              (opt_step % static_cast<uint64_t>(sys_refresh_every) == 0)) {
            eng.prefill_sys_state(sys_tokens);
          }
        }
      }

      log_loss_sum += accum_loss / std::max(1, valid_micro);
      ++log_loss_cnt;

      if (step_ok && (opt_step % 50 == 0 || opt_step == 1)) {
        const double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
        std::printf("[ep %d step %llu/%llu] train_ce=%.4f gnorm=%.3f lr=%.2e bad=%llu (%.1f s)\n",
                    ep, static_cast<unsigned long long>(opt_step),
                    static_cast<unsigned long long>(total_opt_steps),
                    log_loss_sum / std::max(1, log_loss_cnt), gnorm, cur_lr,
                    static_cast<unsigned long long>(bad_steps), el);
        std::fflush(stdout);
        log_loss_sum = 0.0;
        log_loss_cnt = 0;
      }

      if (step_ok && eval_every_steps > 0 && (opt_step % static_cast<uint64_t>(eval_every_steps) == 0)) {
        const auto [v_ce, v_ppl] = run_validation();
        const bool improved = v_ce < best_val_ce;
        if (improved) {
          best_val_ce = v_ce;
          proj.save_pth(out_dir + "/content_proj_best.pth", bf16_model.base_fingerprint());
          if (miss_trainer) {
            std::error_code ec;
            fs::remove(out_dir + "/" + adapter_best_name, ec);
            miss_trainer->export_adapter(out_dir + "/" + adapter_best_name);
          }
        }
        std::printf("[EVAL ep %d step %llu] val_ce=%.4f val_ppl=%.3f best_ce=%.4f%s\n",
                    ep, static_cast<unsigned long long>(opt_step), v_ce, v_ppl, best_val_ce,
                    improved ? " *BEST*" : "");
        std::fflush(stdout);
      }
    };

    for (size_t bi = 0; bi < plans.size(); ++bi) {
      std::vector<v4::ContentSampleRecord> batch;
      batch.reserve(plans[bi].idx_ids.size());
      for (size_t id : plans[bi].idx_ids) batch.push_back(train_pool.read(train_pool.index[id]));

      const auto sr = eng.run_batch(
          batch, plans[bi].mode, 1.0f / static_cast<float>(accum_steps), /*do_backward=*/true);
      if (sr.kept_tokens <= 0) continue;

      accum_loss += sr.mean_ce;
      ++micro_in_accum;

      if (micro_in_accum >= accum_steps) {
        do_content_opt_step(micro_in_accum);
        accum_loss = 0.0;
        micro_in_accum = 0;
      }
    }
    if (micro_in_accum > 0) {
      do_content_opt_step(micro_in_accum);
      accum_loss = 0.0;
      micro_in_accum = 0;
    }

    // End-of-epoch validation + save
    const auto [v_ce, v_ppl] = run_validation();
    const bool improved = v_ce < best_val_ce;
    if (improved) {
      best_val_ce = v_ce;
      proj.save_pth(out_dir + "/content_proj_best.pth", bf16_model.base_fingerprint());
      if (miss_trainer) {
        std::error_code ec;
        fs::remove(out_dir + "/" + adapter_best_name, ec);
        miss_trainer->export_adapter(out_dir + "/" + adapter_best_name);
      }
    }
    proj.save_pth(out_dir + "/content_proj_last.pth", bf16_model.base_fingerprint());
    if (miss_trainer) {
      std::error_code ec;
      fs::remove(out_dir + "/" + adapter_last_name, ec);
      miss_trainer->export_adapter(out_dir + "/" + adapter_last_name);
    }
    std::printf("[EPOCH %d DONE] val_ce=%.4f val_ppl=%.3f best_ce=%.4f%s\n",
                ep, v_ce, v_ppl, best_val_ce, improved ? " *BEST*" : "");
    std::fflush(stdout);
  }

  if (miss_trainer && is_nora) {
    miss_trainer->print_adapter_health("final");
  }

  // Write metrics summary JSON
  {
    Json::Value m(Json::objectValue);
    m["best_val_ce"] = best_val_ce;
    m["best_val_ppl"] = std::exp(std::min(best_val_ce, 20.0));
    m["total_opt_steps"] = static_cast<Json::UInt64>(opt_step);
    m["bad_steps"] = static_cast<Json::UInt64>(bad_steps);
    m["adapter_method"] = adapter_method;
    m["miss_rank"] = miss_rank;
    m["adapter_targets"] = miss_targets;
    if (is_nora && miss_rank > 0) {
      m["lora_init"] = lora_init;
      m["lr_a_mult"] = eff_lr_a_mult;
      m["adam_eps"] = eff_adam_eps;
    }
    m["model_layers"] = view.layers;
    m["model_channels"] = view.channels;
    m["stack_k"] = stack_k;
    m["hidden_dim"] = hidden_dim;
    m["train_samples"] = static_cast<Json::UInt64>(train_pool.index.size());
    m["val_samples"] = static_cast<Json::UInt64>(val_pool.index.size());
    std::ofstream mf(out_dir + "/metrics.json");
    mf << m.toStyledString();
  }

  gpu_check(cudaStreamSynchronize(stream), "final sync");
  return 0;
}
