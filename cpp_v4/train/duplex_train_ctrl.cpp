#include "common/ctrl_shard_format.hpp"
#include "thinker/ctrl_head_ops.hpp"

#include "rwkv/bf16_training/model.hpp"
#include "rwkv/bf16_training/nora.hpp"
#include "rwkv/bf16_training/ops.hpp"
#include "rwkv/bf16_training/trainer.hpp"
#include "rwkv/bf16_training/training.hpp"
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
#include <stdexcept>
#include <string>
#include <vector>

namespace fs = std::filesystem;

namespace {

using rwkv_bf16_training::BlockBackwardState;
using rwkv_bf16_training::BlockTapeView;
using rwkv_bf16_training::DeviceBuffer;
using rwkv_bf16_training::FrozenBlockWeights;
using rwkv_bf16_training::FrozenModelView;
using rwkv_bf16_training::WkvShape;
using rwkv_bf16_training::block_backward_workspace_bf16_elements;
using rwkv_bf16_training::block_forward_workspace_bf16_elements;
using rwkv_bf16_training::gpu_check;
using rwkv_bf16_training::layer_norm_backward_input_bf16;
using rwkv_bf16_training::model_backward_state_only;
using rwkv_bf16_training::model_forward_state_tuning_bf16;
using rwkv_bf16_training::rwkv7_v3a_layer_norm_bf16_launch;
using rwkv_bf16_training::wkv_tape_elements;

constexpr float kLnEps = 1.0e-5f;

// Direct per-layer tape (zero forward recomputation on MI250 64 GiB HBM2e!)
struct DirectLayerTape {
  DeviceBuffer<bf16> x, ln1, r, raw_w, k, v_base, v, alpha, neg_kk, wkv_k, kka,
      w1_tanh, g1_sigmoid, v_gate, wkv_y, att_group_norm, att_gate, x_after_att,
      ln2, ffn_hid;
  DeviceBuffer<bf16> xr, xk, xv, att_post, ffn_mixed;  // populated for MiSS/NoRA
  DeviceBuffer<float> wkv_tape;
  BlockTapeView view{};

  void allocate(int B, int T, const FrozenBlockWeights& w, bf16* v_first_shared, bool with_peft) {
    const int rows = B * T;
    const size_t R = static_cast<size_t>(rows) * w.channels;
    auto alloc = [R](DeviceBuffer<bf16>& buf, const char* nm) { buf.resize(R, nm); };
    alloc(x, "tape x");
    alloc(ln1, "tape ln1");
    alloc(r, "tape r");
    alloc(raw_w, "tape raw_w");
    alloc(k, "tape k");
    alloc(v_base, "tape v_base");
    alloc(v, "tape v");
    alloc(alpha, "tape alpha");
    alloc(neg_kk, "tape neg_kk");
    alloc(wkv_k, "tape wkv_k");
    alloc(kka, "tape kka");
    w1_tanh.resize(static_cast<size_t>(rows) * w.rank_w, "tape w1_tanh");
    g1_sigmoid.resize(static_cast<size_t>(rows) * w.rank_g, "tape g1_sig");
    if (w.rank_v > 0) alloc(v_gate, "tape v_gate");
    alloc(wkv_y, "tape wkv_y");
    alloc(att_group_norm, "tape att_gn");
    alloc(att_gate, "tape att_gate");
    alloc(x_after_att, "tape x_after_att");
    alloc(ln2, "tape ln2");
    ffn_hid.resize(static_cast<size_t>(rows) * w.ffn, "tape ffn_hid");

    if (with_peft) {
      alloc(xr, "tape xr");
      alloc(xk, "tape xk");
      alloc(xv, "tape xv");
      alloc(att_post, "tape att_post");
      alloc(ffn_mixed, "tape ffn_mixed");
    }

    WkvShape ws{B, T, w.heads, 64, nullptr, nullptr, nullptr};
    const size_t wkv_elems = wkv_tape_elements(ws);
    wkv_tape.resize(wkv_elems, "tape wkv");

    view = BlockTapeView{};
    view.batch = B;
    view.time = T;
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
    view.wkv = {wkv_tape.p, wkv_elems};
    view.wkv_replay_initial = nullptr;
    view.wkv_replay_final = nullptr;
  }
};

// Complete GPU runtime workspace for 32-layer RWKV-7 + Control Branch forward & backward
struct CtrlTrainEngine {
  FrozenModelView& view;
  const v4::UnfoldedLn0Params& ln0;
  v4::CtrlBranchModule& ctrl;
  rwkv_bf16_miss::Trainer* miss_trainer = nullptr;  // optional S_ctrl-only adapter
  int B = 4;
  int T = 128;
  int L = 0, C = 0, H = 0;
  cudaStream_t stream = nullptr;

  std::vector<DirectLayerTape> owned_tapes;
  std::vector<BlockTapeView> tape_views;

  // Model activation & gradient buffers
  DeviceBuffer<bf16> d_acoustic, d_prefix;
  DeviceBuffer<float> d_prosody;
  DeviceBuffer<uint8_t> d_agent, d_doc_start, d_flags;
  DeviceBuffer<int8_t> d_labels;
  DeviceBuffer<float> d_weights;

  DeviceBuffer<bf16> d_z, d_x0, d_ping, d_pong, d_h_norm;
  DeviceBuffer<bf16> d_logits_dummy;
  DeviceBuffer<float> d_logits5, d_dlogits5, d_loss_sum;
  DeviceBuffer<bf16> d_dh_norm, d_dh_raw, d_gping, d_gpong, d_dz;
  DeviceBuffer<bf16> d_v_first, d_v_first_grad;
  DeviceBuffer<bf16> d_workspace;
  DeviceBuffer<bf16> d_nora_input;
  DeviceBuffer<float> d_nora_ds;

  // Persistent recurrent states across TBPTT windows
  DeviceBuffer<float> d_zero_state, d_carried_states, d_state_batch, d_state_final;
  DeviceBuffer<float> d_init_state_grad;
  DeviceBuffer<bf16> d_shifts, d_att_shift_grad, d_ffn_shift_grad;

  std::vector<BlockBackwardState> bwd_states;

  CtrlTrainEngine(FrozenModelView& v,
                  const v4::UnfoldedLn0Params& ln0_p,
                  v4::CtrlBranchModule& c_mod,
                  rwkv_bf16_miss::Trainer* mt,
                  int batch_size,
                  int seq_len,
                  cudaStream_t st)
      : view(v), ln0(ln0_p), ctrl(c_mod), miss_trainer(mt),
        B(batch_size), T(seq_len), L(v.layers), C(v.channels), H(v.heads), stream(st) {
    const int rows = B * T;
    const size_t R = static_cast<size_t>(rows) * C;
    const size_t state_lane = static_cast<size_t>(H) * 64 * 64;

    d_acoustic.resize(static_cast<size_t>(rows) * v4::kSvAcousticDim, "tr acoustic");
    d_prefix.resize(static_cast<size_t>(rows) * v4::kSvPrefixDim, "tr prefix");
    d_prosody.resize(static_cast<size_t>(rows) * v4::kCtrlProsodyDim, "tr prosody");
    d_agent.resize(rows, "tr agent");
    d_doc_start.resize(rows, "tr doc_start");
    d_flags.resize(rows, "tr flags");
    d_labels.resize(rows, "tr labels");
    d_weights.resize(rows, "tr weights");

    d_z.resize(R, "tr z");
    d_x0.resize(R, "tr x0");
    d_ping.resize(R, "tr ping");
    d_pong.resize(R, "tr pong");
    d_h_norm.resize(R, "tr h_norm");
    d_logits_dummy.resize(16, "tr logits_dummy");

    d_logits5.resize(static_cast<size_t>(rows) * v4::kNumCtrlClasses, "tr logits5");
    d_dlogits5.resize(static_cast<size_t>(rows) * v4::kNumCtrlClasses, "tr dlogits5");
    d_loss_sum.resize(1, "tr loss_sum");

    d_dh_norm.resize(R, "tr dh_norm");
    d_dh_raw.resize(R, "tr dh_raw");
    d_gping.resize(R, "tr gping");
    d_gpong.resize(R, "tr gpong");
    d_dz.resize(R, "tr dz");
    d_v_first.resize(R, "tr v_first");
    d_v_first_grad.resize(R, "tr v_first_grad");

    size_t max_ws = 0;
    for (int l = 0; l < L; ++l) {
      max_ws = std::max(max_ws, block_forward_workspace_bf16_elements(1, rows, view.blocks[l]));
      max_ws = std::max(max_ws, block_backward_workspace_bf16_elements(1, rows, view.blocks[l]));
    }
    d_workspace.resize(max_ws, "tr block_ws");

    d_zero_state.resize(static_cast<size_t>(L) * state_lane, "tr zero_state");
    d_carried_states.resize(static_cast<size_t>(L) * B * state_lane, "tr carried_states");
    d_state_batch.resize(static_cast<size_t>(B) * state_lane, "tr state_batch");
    d_state_final.resize(static_cast<size_t>(B) * state_lane, "tr state_final");
    d_init_state_grad.resize(static_cast<size_t>(L) * B * state_lane, "tr init_state_grad");
    d_shifts.resize(static_cast<size_t>(L) * 2 * B * C, "tr shifts");
    d_att_shift_grad.resize(static_cast<size_t>(L) * B * C, "tr att_shift_grad");
    d_ffn_shift_grad.resize(static_cast<size_t>(L) * B * C, "tr ffn_shift_grad");

    d_zero_state.zero("tr zero_state init");
    reset_states();

    owned_tapes.resize(L);
    tape_views.resize(L);
    bwd_states.resize(L);
    const bool with_peft = (miss_trainer != nullptr);
    for (int l = 0; l < L; ++l) {
      owned_tapes[l].allocate(B, T, view.blocks[l], d_v_first.p, with_peft);
      tape_views[l] = owned_tapes[l].view;
      bwd_states[l] = BlockBackwardState{};
      bwd_states[l].final_state_grad = nullptr;
      bwd_states[l].initial_state_grad = d_init_state_grad.p + static_cast<size_t>(l) * B * state_lane;
      bwd_states[l].att_shift_grad = d_att_shift_grad.p + static_cast<size_t>(l) * B * C;
      bwd_states[l].ffn_shift_grad = d_ffn_shift_grad.p + static_cast<size_t>(l) * B * C;
      bwd_states[l].v_first_grad = d_v_first_grad.p;
    }
    if (miss_trainer) {
      miss_trainer->bind_tapes(tape_views);
      size_t nora_in = 0, nora_rank = 0;
      for (const auto& b : view.blocks) {
        for (const auto& a : b.miss) {
          if (a.a) {
            nora_in = std::max(nora_in, static_cast<size_t>(rows) * a.in);
            nora_rank = std::max(nora_rank, static_cast<size_t>(rows) * a.rank);
          }
        }
      }
      if (nora_in > 0) {
        d_nora_input.resize(nora_in, "tr nora_input");
        d_nora_ds.resize(nora_rank, "tr nora_ds");
        for (auto& tv : tape_views) {
          tv.nora_input = d_nora_input.p;
          tv.nora_ds = d_nora_ds.p;
        }
      }
    }
  }

  void reset_states() {
    d_carried_states.zero("reset carried_states");
    d_shifts.zero("reset shifts");
  }

  // Runs forward (and optionally backward) on uploaded batch [B, T].
  // Returns summed weighted loss (before dividing by weight_sum).
  float run_step(const std::vector<bf16>& h_ac,
                 const std::vector<bf16>& h_pr,
                 const std::vector<float>& h_pros,
                 const std::vector<uint8_t>& h_ag,
                 const std::vector<uint8_t>& h_ds,
                 const std::vector<uint8_t>& h_flg,
                 const std::vector<int8_t>& h_lbl,
                 const std::vector<float>& h_w,
                 float inv_weight_norm,
                 bool do_backward,
                 const v4::CtrlLossConfig& loss_cfg = v4::CtrlLossConfig{},
                 bool zero_acoustic = false,
                 bool zero_prefix = false,
                 std::vector<float>* out_logits5 = nullptr) {
    const int rows = B * T;
    gpu_check(cudaMemcpyAsync(d_acoustic.p, h_ac.data(), h_ac.size() * sizeof(bf16),
                              cudaMemcpyHostToDevice, stream), "upload ac");
    gpu_check(cudaMemcpyAsync(d_prefix.p, h_pr.data(), h_pr.size() * sizeof(bf16),
                              cudaMemcpyHostToDevice, stream), "upload pr");
    gpu_check(cudaMemcpyAsync(d_prosody.p, h_pros.data(), h_pros.size() * sizeof(float),
                              cudaMemcpyHostToDevice, stream), "upload pros");
    gpu_check(cudaMemcpyAsync(d_agent.p, h_ag.data(), h_ag.size(),
                              cudaMemcpyHostToDevice, stream), "upload ag");
    gpu_check(cudaMemcpyAsync(d_doc_start.p, h_ds.data(), h_ds.size(),
                              cudaMemcpyHostToDevice, stream), "upload ds");
    gpu_check(cudaMemcpyAsync(d_flags.p, h_flg.data(), h_flg.size(),
                              cudaMemcpyHostToDevice, stream), "upload flg");
    gpu_check(cudaMemcpyAsync(d_labels.p, h_lbl.data(), h_lbl.size(),
                              cudaMemcpyHostToDevice, stream), "upload lbl");
    gpu_check(cudaMemcpyAsync(d_weights.p, h_w.data(), h_w.size() * sizeof(float),
                              cudaMemcpyHostToDevice, stream), "upload w");

    for (int l = 0; l < L; ++l) {
      tape_views[l].batch = B;
      tape_views[l].time = T;
      tape_views[l].doc_start = d_doc_start.p;
      tape_views[l].doc_initial_state = nullptr;
    }

    // 1. Input branches -> Pre-LN0 `d_z [rows, C]` BF16
    ctrl.forward_inputs_bf16(stream, d_acoustic.p, d_prefix.p, d_agent.p, rows, d_z.p,
                             zero_acoustic, zero_prefix, d_prosody.p);

    // 2. Explicit frozen `blocks.0.ln0` (fixing bf16_model_loader pre-folding!)
    rwkv7_v3a_layer_norm_bf16_launch(stream, rows, C, d_z.p, ln0.ln0_weight.p, ln0.ln0_bias.p,
                                     d_x0.p, kLnEps);

    // 3. L-layer RWKV-7 forward (`compute_logits=false` skips 65536 head, returns raw last residual!)
    const bf16* h_raw = model_forward_state_tuning_bf16(
        stream, L, B, T, view.blocks.data(), tape_views.data(), d_x0.p,
        d_zero_state.p, d_shifts.p, view.ln_out_weight, view.ln_out_bias,
        view.head_weight_orig, view.vocab,
        d_ping.p, d_pong.p, d_state_batch.p, d_state_final.p,
        d_workspace.p, d_workspace.n, d_h_norm.p, d_logits_dummy.p,
        d_carried_states.p, /*compute_logits=*/false, /*offsets=*/nullptr,
        /*record_tape=*/do_backward, d_doc_start.p);

    // 4. Explicit frozen `ln_out` (matching ModelBackend::forward_embeds post-ln_out hidden!)
    rwkv7_v3a_layer_norm_bf16_launch(stream, rows, C, h_raw, view.ln_out_weight, view.ln_out_bias,
                                     d_h_norm.p, kLnEps);

    // 5. TurnHead (2560 -> 5 FP32) + Weighted CE5 (with optional V4.2 logit-adj & anti-抢话 loss)
    ctrl.forward_head_from_bf16(stream, d_h_norm.p, rows, d_logits5.p);
    ctrl.weighted_ce5_forward_backward(stream, d_logits5.p, d_labels.p, d_weights.p, rows,
                                       inv_weight_norm, d_loss_sum.p, d_dlogits5.p,
                                       d_flags.p, loss_cfg);

    if (out_logits5) {
      out_logits5->resize(static_cast<size_t>(rows) * v4::kNumCtrlClasses);
      gpu_check(cudaMemcpyAsync(out_logits5->data(), d_logits5.p,
                                out_logits5->size() * sizeof(float),
                                cudaMemcpyDeviceToHost, stream),
                "copy logits5");
    }

    if (do_backward) {
      // 6. TurnHead backward -> BF16 d_dh_norm
      ctrl.backward_head_to_bf16(stream, d_dlogits5.p, d_h_norm.p, rows, d_dh_norm.p);

      // 7. Explicit `ln_out` backward -> d_dh_raw
      layer_norm_backward_input_bf16(stream, rows, C, h_raw, view.ln_out_weight,
                                     d_dh_norm.p, d_dh_raw.p, kLnEps);

      // 8. L-layer RWKV-7 backward with `compute_input_gradient=true` -> d_x0
      const bf16* d_x0_grad = model_backward_state_only(
          stream, L, view.blocks.data(), tape_views.data(), bwd_states.data(),
          d_dh_raw.p, d_gping.p, d_gpong.p, d_workspace.p, d_workspace.n,
          /*compute_input_gradient=*/true);

      // 9. Explicit `blocks.0.ln0` backward -> d_dz
      layer_norm_backward_input_bf16(stream, rows, C, d_z.p, ln0.ln0_weight.p,
                                     d_x0_grad, d_dz.p, kLnEps);

      // 10. Input branches backward -> accumulates FP32 grads into ctrl
      ctrl.backward_inputs_from_bf16(stream, d_dz.p, d_agent.p, rows, d_prosody.p);
    }

    float h_loss = 0.0f;
    gpu_check(cudaMemcpyAsync(&h_loss, d_loss_sum.p, sizeof(float), cudaMemcpyDeviceToHost, stream),
              "copy loss");
    gpu_check(cudaStreamSynchronize(stream), "step sync");
    return h_loss;
  }
};

// ---------------------------------------------------------------------------
// G0 Self-Test: Gradient Verification + Train-vs-Infer Parity + State Rollback
// ---------------------------------------------------------------------------

bool run_g0_self_test(const std::string& model_pth,
                      FrozenModelView& view,
                      const v4::UnfoldedLn0Params& ln0,
                      cudaStream_t stream) {
  std::printf("\n========== [G0 SELF-TEST (V4.2 Prosody + 5-State + AsymLoss)] ==========\n");
  v4::CtrlHeadConfig cfg{};
  cfg.model_dim = view.channels;
  cfg.use_prosody_branch = true;
  v4::CtrlBranchModule ctrl(cfg, 12345);
  std::printf("[G0] CtrlBranchModule params = %zu, emb_raw_rms = %.6f\n",
              ctrl.num_parameters(), ln0.emb_raw_centered_rms);

  constexpr int B = 1, T = 10;
  CtrlTrainEngine eng(view, ln0, ctrl, nullptr, B, T, stream);

  // Synthetic deterministic non-zero features covering all 5 agent states + 8-dim prosody + hard_pause!
  std::mt19937 rng(42);
  std::normal_distribution<float> nd(0.0f, 1.0f);
  std::vector<bf16> h_ac(B * T * v4::kSvAcousticDim);
  std::vector<bf16> h_pr(B * T * v4::kSvPrefixDim);
  std::vector<float> h_pros(B * T * v4::kCtrlProsodyDim);
  std::vector<uint8_t> h_ag(B * T);
  std::vector<uint8_t> h_ds(B * T, 0);
  std::vector<uint8_t> h_flg(B * T, 0);
  h_ds[0] = 1;
  std::vector<int8_t> h_lbl(B * T);
  std::vector<float> h_w(B * T, 1.0f);
  for (auto& x : h_ac) x = to_bf16(nd(rng));
  for (auto& x : h_pr) x = to_bf16(nd(rng));
  for (auto& x : h_pros) x = nd(rng);
  for (int t = 0; t < T; ++t) {
    h_ag[t] = static_cast<uint8_t>(t % v4::kNumAgentStates);
    h_lbl[t] = static_cast<int8_t>(t % v4::kNumCtrlClasses);
    if (h_lbl[t] == v4::kCtrlKeepListening) h_flg[t] = v4::kFlagHardPause;
  }
  v4::CtrlLossConfig g0_loss{};
  g0_loss.logit_adj[0] = 0.15f;
  g0_loss.logit_adj[1] = 0.10f;
  g0_loss.logit_adj[2] = -0.25f;
  g0_loss.logit_adj[3] = -0.35f;
  g0_loss.logit_adj[4] = -0.10f;
  g0_loss.asym_tc_penalty = 1.2f;
  g0_loss.hard_pause_boost = 2.0f;

  // Test 1: Analytical backward vs Central Finite-Difference directional derivative
  // across ALL 11 parameter slices (including wp/bp + V4.2 asymmetric logit-adjusted CE5)!
  ctrl.zero_grad(stream);
  eng.reset_states();
  std::vector<float> train_logits;
  const float loss0 = eng.run_step(h_ac, h_pr, h_pros, h_ag, h_ds, h_flg, h_lbl, h_w, 1.0f / float(T),
                                   /*do_backward=*/true, g0_loss, false, false, &train_logits);
  std::vector<float> h_param0(ctrl.num_parameters());
  std::vector<float> h_grad(ctrl.num_parameters());
  gpu_check(cudaMemcpy(h_param0.data(), ctrl.param_data(), h_param0.size() * sizeof(float),
                       cudaMemcpyDeviceToHost), "copy param0");
  gpu_check(cudaMemcpy(h_grad.data(), ctrl.grad_data(), h_grad.size() * sizeof(float),
                       cudaMemcpyDeviceToHost), "copy grad");

  struct SliceSpec {
    const char* name;
    size_t off;
    size_t len;
    float eps;
    float grad_mix;  // mix of g_unit + random unit so Δz_rms > BF16 ULP while ΔL stays linear
  };
  const size_t C_m = static_cast<size_t>(cfg.model_dim);
  const size_t H_m = static_cast<size_t>(cfg.hidden_dim);
  const size_t A_m = static_cast<size_t>(cfg.acoustic_dim);
  const size_t P_m = static_cast<size_t>(cfg.prefix_dim);
  const size_t Pr_m = static_cast<size_t>(cfg.prosody_dim);
  const size_t Ag_m = static_cast<size_t>(cfg.num_agent_states);
  const size_t K_m = static_cast<size_t>(cfg.num_classes);
  size_t cur = 0;
  auto mk = [&](const char* nm, size_t n, float eps, float gmix) {
    SliceSpec s{nm, cur, n, eps, gmix};
    cur += n;
    return s;
  };
  // Use L-inf uniform sign direction `u_i = sign(g_i) / sqrt(len)` with linear-regime eps:
  const SliceSpec slices[] = {
      mk("w1", H_m * A_m, 2.5e-3f, 0.0f),
      mk("b1", H_m, 4.0e-2f, 0.0f),
      mk("w2", C_m * H_m, 3.0e-4f, 0.0f),
      mk("b2", C_m, 8.0e-3f, 0.0f),
      mk("we", C_m * P_m, 2.0e-4f, 0.0f),
      mk("be", C_m, 8.0e-3f, 0.0f),
      mk("agent_emb", Ag_m * C_m, 5.0e-3f, 0.0f),
      mk("head_w", K_m * C_m, 1.0e-3f, 1.0f),
      mk("head_b", K_m, 1.0e-2f, 1.0f),
      mk("wp", C_m * Pr_m, 5.0e-4f, 0.0f),
      mk("bp", C_m, 8.0e-3f, 0.0f),
  };

  bool grad_ok = true;
  std::vector<float> h_dir, h_tmp;
  std::printf("[G0.1] L-inf sign-direction FD gradient check through 32L RWKV-7 2.9B (loss0=%.5f):\n",
              loss0 / T);
  for (const auto& sl : slices) {
    double gnorm_sq = 0.0;
    double gmax = 0.0;
    for (size_t i = 0; i < sl.len; ++i) {
      const double g = h_grad[sl.off + i];
      gnorm_sq += g * g;
      gmax = std::max(gmax, std::abs(g));
    }
    const double gnorm = std::sqrt(gnorm_sq);
    const double grms = std::sqrt(gnorm_sq / std::max<size_t>(1, sl.len));
    if (!std::isfinite(gnorm) || gnorm < 1e-8) {
      std::printf("  %-10s len=%-8zu gnorm=%.6e  FAIL (zero/non-finite grad)\n",
                  sl.name, sl.len, gnorm);
      grad_ok = false;
      continue;
    }

    h_dir.resize(sl.len);
    const double inv_sqrt_n = 1.0 / std::sqrt(static_cast<double>(sl.len));
    double analytic_dd = 0.0;
    for (size_t i = 0; i < sl.len; ++i) {
      const double sgn = (h_grad[sl.off + i] >= 0.0f) ? 1.0 : -1.0;
      const double ui = sgn * inv_sqrt_n;
      h_dir[i] = static_cast<float>(ui);
      analytic_dd += double(h_grad[sl.off + i]) * ui;
    }

    h_tmp.resize(sl.len);
    for (size_t i = 0; i < sl.len; ++i) {
      h_tmp[i] = h_param0[sl.off + i] + sl.eps * h_dir[i];
    }
    gpu_check(cudaMemcpy(ctrl.param_data() + sl.off, h_tmp.data(), sl.len * sizeof(float),
                         cudaMemcpyHostToDevice), "wr slice+");
    eng.reset_states();
    const float lp = eng.run_step(h_ac, h_pr, h_pros, h_ag, h_ds, h_flg, h_lbl, h_w,
                                  1.0f / float(T), false, g0_loss) / float(T);

    for (size_t i = 0; i < sl.len; ++i) {
      h_tmp[i] = h_param0[sl.off + i] - sl.eps * h_dir[i];
    }
    gpu_check(cudaMemcpy(ctrl.param_data() + sl.off, h_tmp.data(), sl.len * sizeof(float),
                         cudaMemcpyHostToDevice), "wr slice-");
    eng.reset_states();
    const float lm = eng.run_step(h_ac, h_pr, h_pros, h_ag, h_ds, h_flg, h_lbl, h_w,
                                  1.0f / float(T), false, g0_loss) / float(T);

    gpu_check(cudaMemcpy(ctrl.param_data() + sl.off, h_param0.data() + sl.off, sl.len * sizeof(float),
                         cudaMemcpyHostToDevice), "restore slice");
    const double fd = (double(lp) - double(lm)) / (2.0 * double(sl.eps));
    const double rel = std::abs(analytic_dd - fd) / std::max({1e-5, std::abs(analytic_dd), std::abs(fd)});
    const double tol = (sl.grad_mix > 0.5f) ? 0.01 : 0.25;  // FP32 head <1%, BF16 32L input branches <25%
    const bool ok = (analytic_dd * fd > 0.0) && (rel < tol);
    std::printf("  %-10s len=%-8zu max/rms=%5.1f  eps=%.1e  analytic=%+.5e  fd=%+.5e  rel_err=%.4f  %s\n",
                sl.name, sl.len, gmax / std::max(1e-12, grms), sl.eps, analytic_dd, fd, rel, ok ? "OK" : "FAIL");
    if (!ok) grad_ok = false;
  }

  // Test 2: Training (rwkv_bf16_training BF16) vs Inference (ModelBackend::forward_embeds FP16) parity!
  std::printf("[G0.2] Training (BF16 T=10) vs Inference (ModelBackend::forward_embeds FP16 T=1x10) parity:\n");
  rwkv7_server::ModelBackend backend(model_pth, /*use_wkv32=*/true, /*chunk_load=*/true, "off");
  auto s_ctrl = backend.create_state(1);
  auto s_snap = backend.create_state(1);
  rwkv7_server::DeviceLogits dummy_logits;

  DeviceBuffer<half> d_z_f16, d_h_f16;
  d_z_f16.resize(static_cast<size_t>(T) * view.channels, "g0 z_f16");
  d_h_f16.resize(view.channels, "g0 h_f16");
  DeviceBuffer<float> d_step_logits5;
  d_step_logits5.resize(v4::kNumCtrlClasses, "g0 step_l5");

  gpu_check(cudaMemcpy(eng.d_acoustic.p, h_ac.data(), h_ac.size() * sizeof(bf16), cudaMemcpyHostToDevice), "g0 ac");
  gpu_check(cudaMemcpy(eng.d_prefix.p, h_pr.data(), h_pr.size() * sizeof(bf16), cudaMemcpyHostToDevice), "g0 pr");
  gpu_check(cudaMemcpy(eng.d_prosody.p, h_pros.data(), h_pros.size() * sizeof(float), cudaMemcpyHostToDevice), "g0 pros");
  gpu_check(cudaMemcpy(eng.d_agent.p, h_ag.data(), h_ag.size(), cudaMemcpyHostToDevice), "g0 ag");
  // Verify inference-only BF16 CtrlBranchModule matches training FP32 path!
  const std::string tmp_ctrl = (fs::temp_directory_path() / "g0_infer_ctrl_check.pth").string();
  ctrl.save_pth(tmp_ctrl);
  auto hcfg_inf = v4::CtrlBranchModule::peek_pth_config(tmp_ctrl);
  hcfg_inf.training_mode = false;
  v4::CtrlBranchModule ctrl_inf(hcfg_inf, 42);
  ctrl_inf.load_pth(tmp_ctrl);
  std::error_code tmp_ec;
  fs::remove(tmp_ctrl, tmp_ec);
  ctrl_inf.forward_inputs_f16(stream, eng.d_acoustic.p, eng.d_prefix.p, eng.d_agent.p, T, d_z_f16.p,
                              false, false, eng.d_prosody.p);
  gpu_check(cudaStreamSynchronize(stream), "g0 f16 sync");

  float max_abs_diff = 0.0f;
  double dot = 0.0, na = 0.0, nb = 0.0;
  int argmax_match = 0;
  std::vector<float> inf_l5(v4::kNumCtrlClasses);
  for (int t = 0; t < T; ++t) {
    if (t == 4) {
      // Snapshot state at t=4 for rollback test
      backend.copy_state_slice(s_ctrl, 0, s_snap, 0, 1);
    }
    backend.forward_embeds(d_z_f16.p + static_cast<size_t>(t) * view.channels,
                           1, 1, /*apply_ln0=*/true, s_ctrl, dummy_logits, d_h_f16.p, stream);
    ctrl_inf.forward_head_from_f16(stream, d_h_f16.p, 1, d_step_logits5.p);
    gpu_check(cudaMemcpyAsync(inf_l5.data(), d_step_logits5.p, v4::kNumCtrlClasses * sizeof(float),
                              cudaMemcpyDeviceToHost, stream), "g0 l5");
    gpu_check(cudaStreamSynchronize(stream), "g0 step sync");

    int a_tr = 0, a_in = 0;
    for (int c = 0; c < v4::kNumCtrlClasses; ++c) {
      const float vt = train_logits[t * v4::kNumCtrlClasses + c];
      const float vi = inf_l5[c];
      max_abs_diff = std::max(max_abs_diff, std::abs(vt - vi));
      dot += double(vt) * vi;
      na += double(vt) * vt;
      nb += double(vi) * vi;
      if (vt > train_logits[t * v4::kNumCtrlClasses + a_tr]) a_tr = c;
      if (vi > inf_l5[a_in]) a_in = c;
    }
    if (a_tr == a_in) ++argmax_match;
  }
  const double cos_sim = dot / std::sqrt(std::max(1e-18, na * nb));
  std::printf("  train(BF16) vs infer(FP16): max_abs_diff=%.5f  cos_sim=%.6f  argmax_match=%d/%d\n",
              max_abs_diff, cos_sim, argmax_match, T);

  // Test 3: State Snapshot Rollback Exactness (`copy_state_slice` diff == 0.0!)
  std::vector<float> ref_last = inf_l5;
  auto s_rollback = backend.create_state(1);
  backend.copy_state_slice(s_snap, 0, s_rollback, 0, 1);
  for (int t = 4; t < T; ++t) {
    backend.forward_embeds(d_z_f16.p + static_cast<size_t>(t) * view.channels,
                           1, 1, /*apply_ln0=*/true, s_rollback, dummy_logits, d_h_f16.p, stream);
    ctrl_inf.forward_head_from_f16(stream, d_h_f16.p, 1, d_step_logits5.p);
    gpu_check(cudaMemcpyAsync(inf_l5.data(), d_step_logits5.p, v4::kNumCtrlClasses * sizeof(float),
                              cudaMemcpyDeviceToHost, stream), "g0 rb l5");
    gpu_check(cudaStreamSynchronize(stream), "g0 rb sync");
  }
  float rb_diff = 0.0f;
  for (int c = 0; c < v4::kNumCtrlClasses; ++c) {
    rb_diff = std::max(rb_diff, std::abs(ref_last[c] - inf_l5[c]));
  }
  std::printf("[G0.3] State rollback copy_state_slice max_abs_diff = %.8f (expected 0.0)\n", rb_diff);

  const bool passed = grad_ok && (cos_sim > 0.995) && (rb_diff == 0.0f);
  std::printf("========== [G0 RESULT: %s] ==========\n\n", passed ? "PASS" : "FAIL");
  return passed;
}

// ---------------------------------------------------------------------------
// Stateful TBPTT Sequence Packer + Evaluation & G1 Audio Ablation Gate
// ---------------------------------------------------------------------------

struct SeqSlice {
  size_t offset = 0;
  size_t length = 0;
};

struct EvalMetrics {
  double loss_real = 0.0;
  double loss_zero_audio = 0.0;
  double loss_shuf_audio = 0.0;
  double delta_zero = 0.0;
  double delta_shuf = 0.0;
  uint64_t conf[v4::kNumCtrlClasses][v4::kNumCtrlClasses]{};
  double f1[v4::kNumCtrlClasses]{};
  double prec[v4::kNumCtrlClasses]{};
  double rec[v4::kNumCtrlClasses]{};
  double macro_active_f1 = 0.0;  // mean F1 over classes 1..4
  double backchannel_false_barge_rate = 0.0;
  double keep_listening_premature_end_rate = 0.0;
  double hard_pause_premature_end_rate = 0.0;
};

void pack_lane_window(const v4::CtrlShardData& ds,
                      const std::vector<SeqSlice>& seqs,
                      std::vector<size_t>& lane_seq_idx,
                      std::vector<size_t>& lane_pos,
                      size_t& next_seq_cursor,
                      int B,
                      int T,
                      std::vector<bf16>& h_ac,
                      std::vector<bf16>& h_pr,
                      std::vector<float>& h_pros,
                      std::vector<uint8_t>& h_ag,
                      std::vector<uint8_t>& h_ds,
                      std::vector<uint8_t>& h_flg,
                      std::vector<int8_t>& h_lbl,
                      std::vector<float>& h_w,
                      double& valid_weight_sum,
                      bool& any_active,
                      float hard_pause_boost = 1.0f) {
  h_ac.assign(static_cast<size_t>(B) * T * v4::kSvAcousticDim, to_bf16(0.0f));
  h_pr.assign(static_cast<size_t>(B) * T * v4::kSvPrefixDim, to_bf16(0.0f));
  h_pros.assign(static_cast<size_t>(B) * T * v4::kCtrlProsodyDim, 0.0f);
  h_ag.assign(static_cast<size_t>(B) * T, 0);
  h_ds.assign(static_cast<size_t>(B) * T, 0);
  h_flg.assign(static_cast<size_t>(B) * T, 0);
  h_lbl.assign(static_cast<size_t>(B) * T, v4::kCtrlIgnore);
  h_w.assign(static_cast<size_t>(B) * T, 0.0f);
  valid_weight_sum = 0.0;
  any_active = false;

  for (int b = 0; b < B; ++b) {
    for (int t = 0; t < T; ++t) {
      while (lane_seq_idx[b] < seqs.size() && lane_pos[b] >= seqs[lane_seq_idx[b]].length) {
        if (next_seq_cursor < seqs.size()) {
          lane_seq_idx[b] = next_seq_cursor++;
          lane_pos[b] = 0;
        } else {
          lane_seq_idx[b] = seqs.size();
        }
      }
      if (lane_seq_idx[b] >= seqs.size()) break;

      any_active = true;
      const auto& sl = seqs[lane_seq_idx[b]];
      const auto& rec = ds.steps[sl.offset + lane_pos[b]];
      const size_t row = static_cast<size_t>(b) * T + t;

      std::memcpy(h_ac.data() + row * v4::kSvAcousticDim, rec.acoustic_bf16, sizeof(rec.acoustic_bf16));
      std::memcpy(h_pr.data() + row * v4::kSvPrefixDim, rec.prefix_bf16, sizeof(rec.prefix_bf16));
      std::memcpy(h_pros.data() + row * v4::kCtrlProsodyDim, rec.prosody, sizeof(rec.prosody));
      h_ag[row] = rec.agent_state;
      h_ds[row] = (lane_pos[b] == 0) ? 1u : 0u;
      h_flg[row] = rec.flags;
      h_lbl[row] = rec.label;
      h_w[row] = (rec.label >= 0 && rec.label < v4::kNumCtrlClasses) ? rec.weight : 0.0f;
      const float eff_w = ((rec.flags & v4::kFlagHardPause) && hard_pause_boost > 1.0f)
                              ? (h_w[row] * hard_pause_boost)
                              : h_w[row];
      valid_weight_sum += static_cast<double>(eff_w);
      ++lane_pos[b];
    }
  }
}

EvalMetrics evaluate_shard(CtrlTrainEngine& eng,
                           const v4::CtrlShardData& ds,
                           int max_windows = 120) {
  std::vector<SeqSlice> seqs;
  size_t off = 0;
  for (uint32_t len : ds.seq_lengths) {
    if (len >= 8) seqs.push_back({off, len});
    off += len;
  }

  uint64_t hp_tot = 0, hp_premature = 0;

  auto run_pass = [&](int mode, uint64_t (*conf)[v4::kNumCtrlClasses]) -> double {
    // mode: 0 = real, 1 = zero_audio (acoustic + prefix + prosody zeroed), 2 = shuffled audio+prosody matched by agent_state
    eng.reset_states();
    std::vector<size_t> lane_seq(eng.B, seqs.size());
    std::vector<size_t> lane_pos(eng.B, 0);
    size_t cursor = 0;
    for (int b = 0; b < eng.B && cursor < seqs.size(); ++b) {
      lane_seq[b] = cursor++;
      lane_pos[b] = 0;
    }

    std::vector<bf16> h_ac, h_pr;
    std::vector<float> h_pros;
    std::vector<uint8_t> h_ag, h_ds, h_flg;
    std::vector<int8_t> h_lbl;
    std::vector<float> h_w, logits5;
    double tot_loss = 0.0, tot_w = 0.0;
    std::mt19937 shuf_rng(999);

    for (int win = 0; win < max_windows; ++win) {
      double wsum = 0.0;
      bool active = false;
      pack_lane_window(ds, seqs, lane_seq, lane_pos, cursor, eng.B, eng.T,
                       h_ac, h_pr, h_pros, h_ag, h_ds, h_flg, h_lbl, h_w, wsum, active, 1.0f);
      if (!active || wsum <= 0.0) break;

      if (mode == 2) {
        // Permute acoustic + prefix + prosody strictly WITHIN matching agent_state buckets!
        std::array<std::vector<size_t>, v4::kNumAgentStates> buckets;
        const size_t rows = static_cast<size_t>(eng.B) * eng.T;
        for (size_t r = 0; r < rows; ++r) {
          const uint8_t st = (h_ag[r] < v4::kNumAgentStates) ? h_ag[r] : 0;
          buckets[st].push_back(r);
        }
        std::vector<bf16> ac_shuf = h_ac;
        std::vector<bf16> pr_shuf = h_pr;
        std::vector<float> pros_shuf = h_pros;
        for (int st = 0; st < v4::kNumAgentStates; ++st) {
          auto perm = buckets[st];
          if (perm.size() <= 1) continue;
          std::shuffle(perm.begin(), perm.end(), shuf_rng);
          for (size_t i = 0; i < buckets[st].size(); ++i) {
            const size_t dst_r = buckets[st][i];
            const size_t src_r = perm[i];
            std::memcpy(ac_shuf.data() + dst_r * v4::kSvAcousticDim,
                        h_ac.data() + src_r * v4::kSvAcousticDim,
                        v4::kSvAcousticDim * sizeof(bf16));
            std::memcpy(pr_shuf.data() + dst_r * v4::kSvPrefixDim,
                        h_pr.data() + src_r * v4::kSvPrefixDim,
                        v4::kSvPrefixDim * sizeof(bf16));
            std::memcpy(pros_shuf.data() + dst_r * v4::kCtrlProsodyDim,
                        h_pros.data() + src_r * v4::kCtrlProsodyDim,
                        v4::kCtrlProsodyDim * sizeof(float));
          }
        }
        h_ac.swap(ac_shuf);
        h_pr.swap(pr_shuf);
        h_pros.swap(pros_shuf);
      }

      const float lsum = eng.run_step(h_ac, h_pr, h_pros, h_ag, h_ds, h_flg, h_lbl, h_w, 1.0f,
                                      /*do_backward=*/false,
                                      v4::CtrlLossConfig{},
                                      /*zero_acoustic=*/(mode == 1),
                                      /*zero_prefix=*/(mode == 1),
                                      conf ? &logits5 : nullptr);
      tot_loss += static_cast<double>(lsum);
      tot_w += wsum;

      if (conf) {
        const size_t rows = static_cast<size_t>(eng.B) * eng.T;
        for (size_t r = 0; r < rows; ++r) {
          const int y = h_lbl[r];
          if (y < 0 || y >= v4::kNumCtrlClasses || h_w[r] <= 0.0f) continue;
          // Enforce legal 5-state mask matching runtime arbiter:
          // SILENT/POST_BARGE -> {0, 1, 2}; SPEAKING/SPEAKING_LATE/TOOL_WAIT -> {0, 3, 4}
          const bool ag_on = (h_ag[r] == v4::kAgentSpeaking ||
                              h_ag[r] == v4::kAgentSpeakingLate ||
                              h_ag[r] == v4::kAgentToolWait);
          int pred = 0;
          float best = -1e30f;
          for (int c = 0; c < v4::kNumCtrlClasses; ++c) {
            const bool legal = (!ag_on && (c == 0 || c == 1 || c == 2)) ||
                               (ag_on && (c == 0 || c == 3 || c == 4));
            if (!legal) continue;
            const float v = logits5[r * v4::kNumCtrlClasses + c];
            if (v > best) {
              best = v;
              pred = c;
            }
          }
          ++conf[y][pred];
          if ((h_flg[r] & v4::kFlagHardPause) && y == v4::kCtrlKeepListening) {
            ++hp_tot;
            if (pred == v4::kCtrlTurnComplete) ++hp_premature;
          }
        }
      }
    }
    return tot_w > 0.0 ? (tot_loss / tot_w) : 99.0;
  };

  EvalMetrics m{};
  m.loss_real = run_pass(0, m.conf);
  m.loss_zero_audio = run_pass(1, nullptr);
  m.loss_shuf_audio = run_pass(2, nullptr);
  m.delta_zero = m.loss_zero_audio - m.loss_real;
  m.delta_shuf = m.loss_shuf_audio - m.loss_real;

  double f1_sum = 0.0;
  for (int c = 0; c < v4::kNumCtrlClasses; ++c) {
    uint64_t tp = m.conf[c][c], fp = 0, fn = 0;
    for (int k = 0; k < v4::kNumCtrlClasses; ++k) {
      if (k != c) {
        fp += m.conf[k][c];
        fn += m.conf[c][k];
      }
    }
    m.prec[c] = (tp + fp > 0) ? (static_cast<double>(tp) / static_cast<double>(tp + fp)) : 0.0;
    m.rec[c] = (tp + fn > 0) ? (static_cast<double>(tp) / static_cast<double>(tp + fn)) : 0.0;
    m.f1[c] = (m.prec[c] + m.rec[c] > 0.0)
                  ? (2.0 * m.prec[c] * m.rec[c] / (m.prec[c] + m.rec[c]))
                  : 0.0;
    if (c >= 1) f1_sum += m.f1[c];
  }
  m.macro_active_f1 = f1_sum / 4.0;

  uint64_t bc_tot = 0, kl_tot = 0;
  for (int k = 0; k < v4::kNumCtrlClasses; ++k) {
    bc_tot += m.conf[v4::kCtrlBackchannel][k];
    kl_tot += m.conf[v4::kCtrlKeepListening][k];
  }
  m.backchannel_false_barge_rate = bc_tot > 0
      ? static_cast<double>(m.conf[v4::kCtrlBackchannel][v4::kCtrlBargeIn]) / static_cast<double>(bc_tot)
      : 0.0;
  m.keep_listening_premature_end_rate = kl_tot > 0
      ? static_cast<double>(m.conf[v4::kCtrlKeepListening][v4::kCtrlTurnComplete]) / static_cast<double>(kl_tot)
      : 0.0;
  m.hard_pause_premature_end_rate = hp_tot > 0
      ? static_cast<double>(hp_premature) / static_cast<double>(hp_tot)
      : 0.0;
  return m;
}

}  // namespace

int main(int argc, char** argv) {
  std::string model_pth;
  std::string train_shard;
  std::string val_shard;
  std::string out_dir = "./out_ctrl";
  int batch_size = 4;
  int seq_len = 128;
  int grad_accum = 4;
  int epochs = 10;
  float lr = 3.0e-4f;
  float miss_lr = 5.0e-5f;
  float weight_decay = 1.0e-2f;
  float max_grad_norm = 10.0f;
  int hidden_dim = 2048;  // 2048 for 2.9B, 1024 recommended for 1.5B (0 = auto)
  std::string adapter_method = "miss";  // "miss" or "nora" (Ortho-LoRA!)
  int miss_rank = 0;      // 0 = frozen backbone; >0 = S_ctrl-only MiSS/NoRA adapter
  std::string miss_targets = "att.receptance.weight,att.key.weight,att.value.weight,att.output.weight";
  bool targets_explicit = false;
  std::string lora_init = "ortho";
  float lr_a_mult = -1.0f;
  float adam_eps = -1.0f;
  bool nora_fast_bf16 = true;
  bool use_emo_branch = true;
  bool use_prosody_branch = true;
  float asym_tc_penalty = 0.0f;
  float hard_pause_boost = 1.0f;
  float logit_adj_tau = 0.0f;
  int ctrl_layers = 0;    // 0 = full layers; >0 = early-exit (e.g. 12L on 1.5B, 16L on 2.9B)
  bool self_test_only = false;
  bool run_self_test = true;
  uint64_t seed = 20261216;

  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    auto need = [&](const char* f) -> std::string {
      if (i + 1 >= argc) throw std::invalid_argument(std::string("Missing arg for ") + f);
      return argv[++i];
    };
    if (a == "--model") model_pth = need("--model");
    else if (a == "--train") train_shard = need("--train");
    else if (a == "--val") val_shard = need("--val");
    else if (a == "--out-dir") out_dir = need("--out-dir");
    else if (a == "--batch") batch_size = std::stoi(need("--batch"));
    else if (a == "--seq-len") seq_len = std::stoi(need("--seq-len"));
    else if (a == "--grad-accum") grad_accum = std::stoi(need("--grad-accum"));
    else if (a == "--epochs") epochs = std::stoi(need("--epochs"));
    else if (a == "--hidden-dim") hidden_dim = std::stoi(need("--hidden-dim"));
    else if (a == "--lr") lr = std::stof(need("--lr"));
    else if (a == "--miss-lr" || a == "--adapter-lr") miss_lr = std::stof(need(a.c_str()));
    else if (a == "--weight-decay") weight_decay = std::stof(need("--weight-decay"));
    else if (a == "--max-grad-norm") max_grad_norm = std::stof(need("--max-grad-norm"));
    else if (a == "--adapter-method" || a == "--method") adapter_method = need(a.c_str());
    else if (a == "--nora-rank") {
      adapter_method = "nora";
      miss_rank = std::stoi(need("--nora-rank"));
    }
    else if (a == "--miss-rank" || a == "--adapter-rank") miss_rank = std::stoi(need(a.c_str()));
    else if (a == "--miss-targets" || a == "--adapter-targets") {
      miss_targets = need(a.c_str());
      targets_explicit = true;
    }
    else if (a == "--lora-init") lora_init = need("--lora-init");
    else if (a == "--lr-a-mult") lr_a_mult = std::stof(need("--lr-a-mult"));
    else if (a == "--adam-eps") adam_eps = std::stof(need("--adam-eps"));
    else if (a == "--nora-fast-bf16") nora_fast_bf16 = true;
    else if (a == "--no-nora-fast-bf16") nora_fast_bf16 = false;
    else if (a == "--no-emo-branch") use_emo_branch = false;
    else if (a == "--no-prosody") use_prosody_branch = false;
    else if (a == "--asym-tc") asym_tc_penalty = std::stof(need("--asym-tc"));
    else if (a == "--hard-pause-boost") hard_pause_boost = std::stof(need("--hard-pause-boost"));
    else if (a == "--logit-adj-tau") logit_adj_tau = std::stof(need("--logit-adj-tau"));
    else if (a == "--ctrl-layers") ctrl_layers = std::stoi(need("--ctrl-layers"));
    else if (a == "--self-test-only") self_test_only = true;
    else if (a == "--skip-self-test") run_self_test = false;
    else if (a == "--seed") seed = std::stoull(need("--seed"));
  }
  if (adapter_method == "nora" && !targets_explicit) {
    miss_targets = "all";
  }

  if (model_pth.empty()) {
    std::cerr << "Usage: duplex_train_ctrl --model <v3-merged.pth> [--self-test-only] "
                 "[--train <train.v4ctrl> --val <val.v4ctrl> --out-dir <dir>]\n";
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

  std::printf("[train_ctrl] Loading unfolded LN0 & raw emb RMS from %s...\n", model_pth.c_str());
  auto ln0 = v4::load_unfolded_ln0_from_pth(model_pth);
  std::printf("[train_ctrl] Loading BF16 frozen RWKV-7 backbone (C=%d, emb_raw_rms=%.6f)...\n",
              ln0.channels, ln0.emb_raw_centered_rms);
  rwkv_bf16_training::Model bf16_model(model_pth);
  FrozenModelView view = bf16_model.state_tuning_model_view();
  std::printf("[train_ctrl] Model shape: L=%d C=%d H=%d V=%d\n",
              view.layers, view.channels, view.heads, view.vocab);

  if (run_self_test || self_test_only) {
    const bool g0_ok = run_g0_self_test(model_pth, view, ln0, stream);
    if (!g0_ok) {
      std::fprintf(stderr, "[ERROR] G0 self-test FAILED! Aborting training.\n");
      return 2;
    }
    if (self_test_only) return 0;
  }

  if (train_shard.empty() || val_shard.empty()) {
    std::cerr << "Need --train and --val shards for training.\n";
    return 1;
  }

  fs::create_directories(out_dir);
  auto train_ds = v4::read_ctrl_shard(train_shard);
  auto val_ds = v4::read_ctrl_shard(val_shard);
  std::printf("[train_ctrl] Loaded train=%zu seqs (%llu steps) | val=%zu seqs (%llu steps) | hop=%ums\n",
              train_ds.seq_lengths.size(), static_cast<unsigned long long>(train_ds.header.total_steps),
              val_ds.seq_lengths.size(), static_cast<unsigned long long>(val_ds.header.total_steps),
              train_ds.header.hop_lfr * 60);

  if (ctrl_layers > 0 && ctrl_layers < view.layers) {
    view.layers = ctrl_layers;
    view.blocks.resize(static_cast<size_t>(ctrl_layers));
    std::printf("[train_ctrl] Early-Exit S_ctrl ablation enabled: truncating backbone to %d layers!\n",
                view.layers);
  }

  v4::CtrlHeadConfig cfg{};
  cfg.hidden_dim = (hidden_dim > 0) ? hidden_dim : std::max(512, view.channels / 2);
  cfg.model_dim = view.channels;
  cfg.use_emo_branch = use_emo_branch;
  cfg.use_prosody_branch = use_prosody_branch && (train_ds.header.prosody_dim == v4::kCtrlProsodyDim);
  cfg.training_mode = true;
  v4::CtrlBranchModule ctrl(cfg, seed);

  // Build V4.2 training loss config (logit adjustment + asymmetric anti-抢话 + hard-pause boost)
  v4::CtrlLossConfig train_loss_cfg{};
  train_loss_cfg.asym_tc_penalty = asym_tc_penalty;
  train_loss_cfg.hard_pause_boost = hard_pause_boost;
  if (logit_adj_tau > 0.0f) {
    double cls_w[v4::kNumCtrlClasses]{};
    double tot_w = 0.0;
    for (const auto& rec : train_ds.steps) {
      if (rec.label >= 0 && rec.label < v4::kNumCtrlClasses && rec.weight > 0.0f) {
        const float ew = ((rec.flags & v4::kFlagHardPause) && hard_pause_boost > 1.0f)
                             ? (rec.weight * hard_pause_boost)
                             : rec.weight;
        cls_w[rec.label] += static_cast<double>(ew);
        tot_w += static_cast<double>(ew);
      }
    }
    for (int c = 0; c < v4::kNumCtrlClasses; ++c) {
      const double pi = std::max(1e-4, cls_w[c] / std::max(1.0, tot_w));
      train_loss_cfg.logit_adj[c] = static_cast<float>(logit_adj_tau * std::log(pi / 0.2));
    }
  }
  std::printf("[train_ctrl] V4.2 config: layers=%d prosody=%d asym_tc=%.2f hp_boost=%.2f tau=%.2f "
              "logit_adj=[%.3f,%.3f,%.3f,%.3f,%.3f]\n",
              view.layers, cfg.use_prosody_branch ? 1 : 0,
              train_loss_cfg.asym_tc_penalty, train_loss_cfg.hard_pause_boost, logit_adj_tau,
              train_loss_cfg.logit_adj[0], train_loss_cfg.logit_adj[1], train_loss_cfg.logit_adj[2],
              train_loss_cfg.logit_adj[3], train_loss_cfg.logit_adj[4]);

  const bool is_nora = (adapter_method == "nora");
  const float eff_lr_a_mult = (lr_a_mult >= 0.0f) ? lr_a_mult : (lora_init == "paper" ? 1.0f : 2.0f);
  const float eff_adam_eps = (adam_eps > 0.0f) ? adam_eps : (lora_init == "paper" ? 1.0e-8f : 1.0e-10f);
  const std::string adapter_best_name = is_nora ? "ctrl_nora_best.pth" : "ctrl_miss_best.pth";
  const std::string adapter_latest_name = is_nora ? "ctrl_nora_latest.pth" : "ctrl_miss_latest.pth";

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
        batch_size * seq_len, mc, stream);
    std::printf("[train_ctrl] Enabled S_ctrl-only %s adapter: rank=%d targets=%s params=%.2fM",
                adapter_method.c_str(), miss_rank, miss_targets.c_str(),
                static_cast<double>(miss_trainer->gradient_size()) / 1e6);
    if (is_nora) {
      std::printf(" (lora_init=%s lr_a_mult=%.2f adam_eps=%.1e fast_bf16=%d)",
                  lora_init.c_str(), eff_lr_a_mult, eff_adam_eps, nora_fast_bf16 ? 1 : 0);
    }
    std::printf("\n");
    if (is_nora) miss_trainer->print_adapter_health("init");
  }

  CtrlTrainEngine eng(view, ln0, ctrl, miss_trainer.get(), batch_size, seq_len, stream);

  // One-shot RMS calibration on first 512 real training steps
  {
    const int n_cal = std::min<int>(512, static_cast<int>(train_ds.steps.size()));
    std::vector<bf16> cal_ac(static_cast<size_t>(n_cal) * v4::kSvAcousticDim);
    std::vector<bf16> cal_pr(static_cast<size_t>(n_cal) * v4::kSvPrefixDim);
    std::vector<float> cal_pros(static_cast<size_t>(n_cal) * v4::kCtrlProsodyDim);
    std::vector<uint8_t> cal_ag(n_cal);
    for (int i = 0; i < n_cal; ++i) {
      std::memcpy(cal_ac.data() + static_cast<size_t>(i) * v4::kSvAcousticDim,
                  train_ds.steps[i].acoustic_bf16, sizeof(train_ds.steps[i].acoustic_bf16));
      std::memcpy(cal_pr.data() + static_cast<size_t>(i) * v4::kSvPrefixDim,
                  train_ds.steps[i].prefix_bf16, sizeof(train_ds.steps[i].prefix_bf16));
      std::memcpy(cal_pros.data() + static_cast<size_t>(i) * v4::kCtrlProsodyDim,
                  train_ds.steps[i].prosody, sizeof(train_ds.steps[i].prosody));
      cal_ag[i] = train_ds.steps[i].agent_state;
    }
    DeviceBuffer<bf16> d_cal_ac, d_cal_pr;
    DeviceBuffer<float> d_cal_pros;
    DeviceBuffer<uint8_t> d_cal_ag;
    d_cal_ac.resize(cal_ac.size(), "cal ac");
    d_cal_pr.resize(cal_pr.size(), "cal pr");
    d_cal_pros.resize(cal_pros.size(), "cal pros");
    d_cal_ag.resize(cal_ag.size(), "cal ag");
    gpu_check(cudaMemcpy(d_cal_ac.p, cal_ac.data(), cal_ac.size() * sizeof(bf16), cudaMemcpyHostToDevice), "cal");
    gpu_check(cudaMemcpy(d_cal_pr.p, cal_pr.data(), cal_pr.size() * sizeof(bf16), cudaMemcpyHostToDevice), "cal");
    gpu_check(cudaMemcpy(d_cal_pros.p, cal_pros.data(), cal_pros.size() * sizeof(float), cudaMemcpyHostToDevice), "cal");
    gpu_check(cudaMemcpy(d_cal_ag.p, cal_ag.data(), cal_ag.size(), cudaMemcpyHostToDevice), "cal");
    const float sc = ctrl.calibrate_output_rms(stream, d_cal_ac.p, d_cal_pr.p, d_cal_ag.p,
                                               n_cal, ln0.emb_raw_centered_rms, d_cal_pros.p);
    std::printf("[train_ctrl] One-shot RMS calibration scale=%.4f (target_rms=%.6f)\n",
                sc, ln0.emb_raw_centered_rms);
  }

  // Print VRAM footprint on MI250
  size_t free_b = 0, total_b = 0;
  if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess) {
    std::printf("[train_ctrl] GPU VRAM used=%.2f GiB / %.2f GiB (free=%.2f GiB)\n",
                static_cast<double>(total_b - free_b) / (1024.0 * 1024.0 * 1024.0),
                static_cast<double>(total_b) / (1024.0 * 1024.0 * 1024.0),
                static_cast<double>(free_b) / (1024.0 * 1024.0 * 1024.0));
  }

  std::vector<SeqSlice> train_seqs;
  {
    size_t off = 0;
    for (uint32_t len : train_ds.seq_lengths) {
      if (len >= 8) train_seqs.push_back({off, len});
      off += len;
    }
  }
  const size_t est_windows_per_ep =
      std::max<size_t>(1, train_ds.steps.size() / static_cast<size_t>(batch_size * seq_len));
  const size_t est_steps_per_ep =
      (est_windows_per_ep + static_cast<size_t>(std::max(1, grad_accum)) - 1) /
      static_cast<size_t>(std::max(1, grad_accum));
  const uint64_t total_opt_steps =
      std::max<uint64_t>(1, est_steps_per_ep * static_cast<size_t>(epochs));
  const uint64_t warmup_steps = std::max<uint64_t>(10, total_opt_steps / 20);

  std::mt19937 rng(static_cast<uint32_t>(seed));
  uint64_t opt_step = 0;
  uint64_t bad_steps = 0;
  double best_score = -1e9;
  bool any_gate_passed = false;

  for (int ep = 1; ep <= epochs; ++ep) {
    std::shuffle(train_seqs.begin(), train_seqs.end(), rng);
    eng.reset_states();
    ctrl.zero_grad(stream);
    if (miss_trainer) miss_trainer->zero_gradient();

    std::vector<size_t> lane_seq(batch_size, train_seqs.size());
    std::vector<size_t> lane_pos(batch_size, 0);
    size_t cursor = 0;
    for (int b = 0; b < batch_size && cursor < train_seqs.size(); ++b) {
      lane_seq[b] = cursor++;
      lane_pos[b] = 0;
    }

    std::vector<bf16> h_ac, h_pr;
    std::vector<float> h_pros;
    std::vector<uint8_t> h_ag, h_ds, h_flg;
    std::vector<int8_t> h_lbl;
    std::vector<float> h_w;

    int accum = 0;
    double ep_loss_sum = 0.0, ep_w_sum = 0.0;
    uint64_t ep_steps = 0;
    auto t_ep0 = std::chrono::steady_clock::now();

    auto do_ctrl_opt_step = [&](int valid_accum) {
      if (valid_accum <= 0) return;
      if (valid_accum < grad_accum) {
        const float tail_scale = static_cast<float>(grad_accum) / static_cast<float>(valid_accum);
        ctrl.scale_grad(stream, tail_scale);
        if (miss_trainer) {
          v4::scale_f32_buffer_gpu(stream, miss_trainer->gradient_data(),
                                   miss_trainer->gradient_size(), tail_scale);
        }
      }
      const uint64_t next_step = opt_step + 1;
      float lr_scale = 1.0f;
      if (next_step <= warmup_steps) {
        lr_scale = static_cast<float>(next_step) / static_cast<float>(warmup_steps);
      } else {
        const double prog = std::min(1.0, static_cast<double>(next_step - warmup_steps) /
                                              static_cast<double>(std::max<uint64_t>(1, total_opt_steps - warmup_steps)));
        lr_scale = static_cast<float>(0.05 + 0.95 * 0.5 * (1.0 + std::cos(3.141592653589793 * prog)));
      }

      // Check both `ctrl` and `miss_trainer` finiteness BEFORE mutating `ctrl` weights so they never desync!
      const auto [pre_gnorm, ctrl_ok] = ctrl.compute_grad_norm(stream);
      if (!ctrl_ok) {
        ctrl.zero_grad(stream);
        if (miss_trainer) miss_trainer->zero_gradient();
        ++bad_steps;
        return;
      }
      if (miss_trainer) {
        try {
          miss_trainer->update(miss_lr * lr_scale, next_step, max_grad_norm);
        } catch (const std::runtime_error& ex) {
          std::fprintf(stderr, "[train_ctrl] WARN: skipping non-finite adapter gradient step (%s)\n", ex.what());
          miss_trainer->zero_gradient();
          ctrl.zero_grad(stream);
          ++bad_steps;
          return;
        }
      }
      const auto [gnorm, ok] =
          ctrl.clip_and_adamw_step(stream, next_step, lr * lr_scale, weight_decay, max_grad_norm);
      (void)pre_gnorm;
      if (!ok) {
        ++bad_steps;
        return;
      }
      opt_step = next_step;
      if (opt_step % 25 == 0) {
        const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_ep0).count();
        std::printf("[Ep %02d | step %4llu] tr_loss=%.4f  gnorm=%.3f  lr=%.2e  bad=%llu  %.0f steps/s\n",
                    ep, static_cast<unsigned long long>(opt_step),
                    ep_loss_sum / std::max(1.0, ep_w_sum), gnorm, lr * lr_scale,
                    static_cast<unsigned long long>(bad_steps),
                    static_cast<double>(ep_steps) / std::max(1e-3, sec));
        std::fflush(stdout);
      }
    };

    while (true) {
      double wsum = 0.0;
      bool active = false;
      pack_lane_window(train_ds, train_seqs, lane_seq, lane_pos, cursor, batch_size, seq_len,
                       h_ac, h_pr, h_pros, h_ag, h_ds, h_flg, h_lbl, h_w, wsum, active,
                       train_loss_cfg.hard_pause_boost);
      if (!active) break;
      if (wsum <= 0.0) continue;

      const float inv_w = 1.0f / static_cast<float>(wsum * static_cast<double>(grad_accum));
      const float lsum = eng.run_step(h_ac, h_pr, h_pros, h_ag, h_ds, h_flg, h_lbl, h_w,
                                      inv_w, /*do_backward=*/true, train_loss_cfg);
      ep_loss_sum += static_cast<double>(lsum);
      ep_w_sum += wsum;
      ep_steps += static_cast<uint64_t>(batch_size * seq_len);
      ++accum;

      if (accum >= grad_accum) {
        do_ctrl_opt_step(accum);
        accum = 0;
      }
    }
    if (accum > 0) {
      do_ctrl_opt_step(accum);
      accum = 0;
    }

    const double ep_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_ep0).count();
    auto vm = evaluate_shard(eng, val_ds, /*max_windows=*/200);
    const bool g1_ok = (vm.delta_zero >= 0.40) && (vm.delta_shuf >= 0.40);
    if (g1_ok) any_gate_passed = true;

    std::printf(
        "\n[VAL Ep %02d/%02d | %.1fs | %.0f steps/s] "
        "tr_loss=%.4f | val_real=%.4f zero=%.4f (d=%.3f) shuf=%.4f (d=%.3f) | G1=%s\n",
        ep, epochs, ep_sec, static_cast<double>(ep_steps) / std::max(1e-3, ep_sec),
        ep_loss_sum / std::max(1.0, ep_w_sum),
        vm.loss_real, vm.loss_zero_audio, vm.delta_zero, vm.loss_shuf_audio, vm.delta_shuf,
        g1_ok ? "PASS" : "HOLD");
    for (int c = 0; c < v4::kNumCtrlClasses; ++c) {
      std::printf("  %-15s P=%.3f R=%.3f F1=%.3f\n",
                  v4::ctrl_action_name(c), vm.prec[c], vm.rec[c], vm.f1[c]);
    }
    std::printf("  macro_active_F1=%.4f | bc_false_barge=%.3f | pause_premature_end=%.3f | hard_pause_err=%.3f\n\n",
                vm.macro_active_f1, vm.backchannel_false_barge_rate,
                vm.keep_listening_premature_end_rate, vm.hard_pause_premature_end_rate);
    std::fflush(stdout);

    // Save latest + best promoted checkpoint
    ctrl.save_pth((fs::path(out_dir) / "ctrl_adapter_latest.pth").string(), bf16_model.base_fingerprint());
    if (miss_trainer) {
      const auto latest_miss = fs::path(out_dir) / adapter_latest_name;
      std::error_code ec;
      fs::remove_all(latest_miss, ec);
      miss_trainer->export_adapter(latest_miss.string());
    }
    const double score = vm.macro_active_f1 - 0.25 * vm.loss_real;
    if (score > best_score && g1_ok) {
      best_score = score;
      ctrl.save_pth((fs::path(out_dir) / "ctrl_adapter_best.pth").string(), bf16_model.base_fingerprint());
      if (miss_trainer) {
        const auto best_miss = fs::path(out_dir) / adapter_best_name;
        std::error_code ec;
        fs::remove_all(best_miss, ec);
        miss_trainer->export_adapter(best_miss.string());
      }
      Json::Value rep(Json::objectValue);
      rep["epoch"] = ep;
      rep["opt_step"] = static_cast<Json::UInt64>(opt_step);
      rep["g1_passed"] = g1_ok;
      rep["val_loss_real"] = vm.loss_real;
      rep["val_delta_zero"] = vm.delta_zero;
      rep["val_delta_shuf"] = vm.delta_shuf;
      rep["macro_active_f1"] = vm.macro_active_f1;
      rep["backchannel_false_barge_rate"] = vm.backchannel_false_barge_rate;
      rep["keep_listening_premature_end_rate"] = vm.keep_listening_premature_end_rate;
      rep["hard_pause_premature_end_rate"] = vm.hard_pause_premature_end_rate;
      rep["ctrl_layers"] = view.layers;
      rep["use_prosody"] = cfg.use_prosody_branch;
      rep["asym_tc_penalty"] = train_loss_cfg.asym_tc_penalty;
      rep["hard_pause_boost"] = train_loss_cfg.hard_pause_boost;
      rep["logit_adj_tau"] = logit_adj_tau;
      for (int c = 0; c < v4::kNumCtrlClasses; ++c) {
        rep["f1"][v4::ctrl_action_name(c)] = vm.f1[c];
        rep["recall"][v4::ctrl_action_name(c)] = vm.rec[c];
        rep["precision"][v4::ctrl_action_name(c)] = vm.prec[c];
      }
      std::ofstream jf(fs::path(out_dir) / "ctrl_gate_best.json");
      jf << rep.toStyledString();
      std::printf("[PROMOTED] New best checkpoint saved (score=%.4f)\n", score);
    }
  }

  if (miss_trainer && is_nora) {
    miss_trainer->print_adapter_health("final");
  }
  gpu_check(cudaStreamSynchronize(stream), "final sync");
  std::printf("[train_ctrl] Finished! any_gate_passed=%s best_score=%.4f\n",
              any_gate_passed ? "true" : "false", best_score);
  return any_gate_passed ? 0 : 3;
}
