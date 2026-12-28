#!/usr/bin/env python3
"""Local GPU Unit Test Suite for Stage 0 Bilingual `RwkvCausalEar` (`rwkv7_causal_ear_v1`).

Run with `.venv-export/bin/python -m all_rwkv.ear.test_ear_local` (or directly as a script).
Strictly respects `< 1.5 GiB` peak GPU VRAM so co-resident processes are completely undisturbed.

Verifies:
  1) 12-layer warm-start from `models/rwkv7-g1d-0.1b-20260129-ctx8192.pth` + Kaldi LFR(7, 6) frontend parity
  2) JIT CUDA WKV-7 forward & backward parity vs reference PyTorch (`< 1e-5` in FP32, `< 1e-3` in BF16)
  3) Streaming chunked forward (`hop=6` frames) vs full-sequence forward (`T=36`) equivalence + strict zero future leakage
  4) `SenseVoiceTeacher` BF16 GPU forward on a real `.wav` (+ `<|auto|>` prefix override & online distillation backward step)
  5) `export_ear_safetensors.py` schema validation & round-trip `RwkvCausalEar.from_safetensors` equivalence
"""
from __future__ import annotations

import gc
from pathlib import Path
import sys
import tempfile

import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from all_rwkv.ear.bilingual_audio_dataset import (
    augment_waveform_16k,
    collate_lfr_batch,
    discover_bilingual_shards,
)
from all_rwkv.ear.export_ear_safetensors import (
    export_ear_to_safetensors,
    validate_ear_safetensors,
)
from all_rwkv.ear.frontend import KaldiLfrFrontend, StreamLfrState
from all_rwkv.ear.model import EarConfig, RwkvCausalEar
from all_rwkv.ear.sensevoice_teacher import SenseVoiceTeacher
from all_rwkv.ear.train_stage0_ear_ddp import compute_ear_distillation_loss
from all_rwkv.ear.wkv7_cuda import (
    get_wkv7_cuda_error,
    has_wkv7_cuda,
    wkv7_cuda,
    wkv7_torch_ref,
)

RWKV7_PTH = REPO_ROOT / "models" / "rwkv7-g1d-0.1b-20260129-ctx8192.pth"
SV_SAFETENSORS = REPO_ROOT / "models" / "sensevoice_enc_12p5hz" / "sensevoice_encoder_512.safetensors"
MAX_VRAM_BYTES = int(1.5 * (1024 ** 3))  # Hard < 1.5 GiB ceiling


def _find_sample_wav() -> Path:
    preferred = REPO_ROOT / "demos" / "anime8_samples" / "best_ep2_zhongli.wav"
    if preferred.is_file():
        return preferred
    candidates = sorted((REPO_ROOT / "demos" / "anime8_samples").glob("*.wav"))
    if not candidates:
        candidates = sorted((REPO_ROOT / "demos").glob("*.wav"))
    if not candidates:
        raise FileNotFoundError("No sample .wav found under demos/")
    return candidates[0]


def test_1_warm_start_and_frontend() -> None:
    print("[Test 1/5] Verifying RWKV-7 0.1B 12-layer warm-start & Kaldi LFR(7, 6) frontend...", flush=True)
    assert RWKV7_PTH.is_file(), f"Missing {RWKV7_PTH}"
    assert SV_SAFETENSORS.is_file(), f"Missing {SV_SAFETENSORS}"

    ear = RwkvCausalEar(EarConfig(with_ctc_head=True))
    stats = ear.warm_start_from_rwkv7_pth(RWKV7_PTH, sensevoice_safetensors_path=SV_SAFETENSORS)
    assert stats["copied_backbone_tensors"] == stats["total_backbone_tensors"] == 397, f"Unexpected stats: {stats}"

    # Verify exact 1-to-1 match against raw .pth weights
    sd = torch.load(str(RWKV7_PTH), map_location="cpu", weights_only=True)
    own = dict(ear.named_parameters())
    for k, v in sd.items():
        if k in {"emb.weight", "head.weight", "blocks.0.att.v0", "blocks.0.att.v1", "blocks.0.att.v2"}:
            continue
        diff = (own[k].float() - v.reshape(own[k].shape).float()).abs().max().item()
        assert diff == 0.0, f"Warm-start diff {diff} on {k}"
    del sd

    # Verify batch Kaldi LFR(7, 6) matches incremental streaming `push_pcm_incremental`
    torch.manual_seed(123)
    pcm = torch.randn(16000 * 2 + 350, dtype=torch.float32) * 0.2
    lfr_batch = ear.frontend.extract_lfr(pcm)
    st = StreamLfrState()
    chunks = []
    for off in range(0, pcm.numel(), 960):  # 60 ms streaming chunks
        c = ear.frontend.push_pcm_incremental(st, pcm[off : off + 960])
        if c.shape[0] > 0:
            chunks.append(c)
    lfr_stream = torch.cat(chunks, dim=0)
    assert lfr_batch.shape == lfr_stream.shape, f"{lfr_batch.shape} != {lfr_stream.shape}"
    fe_diff = (lfr_batch - lfr_stream).abs().max().item()
    assert fe_diff < 1e-5, f"Frontend batch vs stream diff too high: {fe_diff}"
    print(f"  PASS: Warm-started {stats['copied_backbone_tensors']}/397 RWKV-7 tensors (diff=0.0); LFR stream diff={fe_diff:.2e}", flush=True)


def test_2_wkv7_cuda_forward_backward_parity(device: torch.device) -> None:
    print("[Test 2/5] Verifying JIT CUDA WKV-7 forward & backward parity vs reference PyTorch...", flush=True)
    assert device.type == "cuda", "CUDA GPU required for Test 2"
    assert has_wkv7_cuda(), f"WKV-7 CUDA extension failed to compile: {get_wkv7_cuda_error()}"

    B, T, H, N = 2, 37, 12, 64  # T=37 tests non-multiple-of-4 checkpoint boundary too!
    scale = 0.125  # 1 / sqrt(HEAD_SIZE=64) exact RWKV-7 per-head scale

    for dt, tol in ((torch.float32, 1e-5), (torch.bfloat16, 1e-3)):
        torch.manual_seed(2026)
        r = (torch.randn(B, T, H, N, device=device) * scale).to(dt)
        w_log = (-F.softplus(-torch.randn(B, T, H, N, device=device)) - 0.5).to(dt)
        k = (torch.randn(B, T, H, N, device=device) * scale).to(dt)
        v = (torch.randn(B, T, H, N, device=device) * scale).to(dt)
        kk = F.normalize(torch.randn(B, T, H, N, device=device), dim=-1)
        a_vec = (-kk).to(dt)
        b_vec = (kk * torch.sigmoid(torch.randn(B, T, H, N, device=device))).to(dt)
        s0 = torch.randn(B, H, N, N, device=device, dtype=torch.float32) * (scale * scale)

        in_cuda = [t.detach().clone().requires_grad_(True) for t in (r, w_log, k, v, a_vec, b_vec, s0)]
        in_ref = [t.detach().clone().requires_grad_(True) for t in (r, w_log, k, v, a_vec, b_vec, s0)]

        y_c, s_c = wkv7_cuda(*in_cuda, use_cuda=True)
        y_r, s_r = wkv7_torch_ref(*in_ref)

        dy = (torch.randn_like(y_c.float()) * scale).to(dt)
        dsT = torch.randn_like(s_c) * (scale * scale)

        ((y_c.float() * dy.float()).sum() + (s_c * dsT).sum()).backward()
        ((y_r.float() * dy.float()).sum() + (s_r * dsT).sum()).backward()

        max_y = (y_c.float() - y_r.float()).abs().max().item()
        max_s = (s_c - s_r).abs().max().item()
        grad_names = ("dr", "dw", "dk", "dv", "da", "db", "ds0")
        grad_diffs = {
            nm: (c.grad.float() - rf.grad.float()).abs().max().item()
            for nm, c, rf in zip(grad_names, in_cuda, in_ref)
        }
        max_g = max(grad_diffs.values())

        assert max_y < tol, f"{dt} forward y diff {max_y} >= {tol}"
        assert max_s < tol, f"{dt} forward sT diff {max_s} >= {tol}"
        assert max_g < tol, f"{dt} backward grad diff {max_g} >= {tol}: {grad_diffs}"
        print(f"  PASS ({dt}): max_y_diff={max_y:.2e}, max_sT_diff={max_s:.2e}, max_grad_diff={max_g:.2e} (< {tol:.0e})", flush=True)


def test_3_streaming_chunked_vs_full_and_causality(device: torch.device) -> None:
    print("[Test 3/5] Verifying streaming chunked forward (hop=6) vs full-sequence (T=36) & zero future leakage...", flush=True)
    ear_cpu = RwkvCausalEar.from_pretrained_warm_start(
        RWKV7_PTH, sensevoice_safetensors_path=SV_SAFETENSORS, with_ctc_head=False, dtype=torch.float32
    )
    ear_cpu.eval()

    torch.manual_seed(77)
    B, T, hop = 2, 36, 6
    lfr_cpu = torch.randn(B, T, 560, dtype=torch.float32) * 0.5

    # 3a. CPU bit-exact check (no cuBLAS M-dependent split-K tiling): must be literally 0.0!
    with torch.no_grad():
        ac_f_cpu, pref_f_cpu, st_f_cpu = ear_cpu(lfr_cpu, state=None, return_state=True)
        st_cpu = ear_cpu.init_state(batch_size=B, device=torch.device("cpu"), dtype=torch.float32)
        ac_c_list, pref_c_list = [], []
        for t0 in range(0, T, hop):
            ac_c, pref_c, st_cpu = ear_cpu(lfr_cpu[:, t0 : t0 + hop, :], state=st_cpu, return_state=True)
            ac_c_list.append(ac_c)
            pref_c_list.append(pref_c)
        cpu_ac_diff = (ac_f_cpu - torch.cat(ac_c_list, dim=1)).abs().max().item()
        cpu_pref_diff = (pref_f_cpu - torch.cat(pref_c_list, dim=1)).abs().max().item()
        cpu_wkv_diff = (st_f_cpu.wkv_state - st_cpu.wkv_state).abs().max().item()
        assert cpu_ac_diff == 0.0 and cpu_pref_diff == 0.0 and cpu_wkv_diff == 0.0, (
            f"CPU streaming not bit-exact: ac={cpu_ac_diff}, pref={cpu_pref_diff}, wkv={cpu_wkv_diff}"
        )

    # 3b. CUDA GPU check with JIT WKV-7 kernel + strict causality check
    ear = ear_cpu.to(device)
    lfr_full = lfr_cpu.to(device)
    prev_tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        with torch.no_grad():
            ac_full, pref_full, st_full = ear(lfr_full, state=None, return_state=True, use_cuda_wkv=True)

            st = ear.init_state(batch_size=B, device=device, dtype=torch.float32)
            ac_chunks, pref_chunks = [], []
            for t0 in range(0, T, hop):
                ac_c, pref_c, st = ear(lfr_full[:, t0 : t0 + hop, :], state=st, return_state=True, use_cuda_wkv=True)
                ac_chunks.append(ac_c)
                pref_chunks.append(pref_c)
            ac_stream = torch.cat(ac_chunks, dim=1)
            pref_stream = torch.cat(pref_chunks, dim=1)

            ac_diff_gpu = (ac_full - ac_stream).abs().max().item()
            pref_diff_gpu = (pref_full - pref_stream).abs().max().item()
            wkv_diff_gpu = (st_full.wkv_state - st.wkv_state).abs().max().item()
            ac_cos_gpu = F.cosine_similarity(ac_full.reshape(-1, 512), ac_stream.reshape(-1, 512), dim=-1).min().item()
            assert ac_diff_gpu < 1e-4 and ac_cos_gpu > 0.999999, f"GPU streaming acoustic diff {ac_diff_gpu}"
            assert pref_diff_gpu < 1e-4, f"GPU streaming prefix diff {pref_diff_gpu}"
            assert wkv_diff_gpu < 1e-4, f"GPU streaming wkv_state diff {wkv_diff_gpu}"

            # Strict causality check: corrupt frames [18..36) with huge noise -> frames [0..18) must have 0.0 diff!
            lfr_perturbed = lfr_full.clone()
            lfr_perturbed[:, 18:, :] = torch.randn_like(lfr_perturbed[:, 18:, :]) * 50.0
            ac_pert, pref_pert = ear(lfr_perturbed, use_cuda_wkv=True)
            causal_leak_ac = (ac_full[:, :18, :] - ac_pert[:, :18, :]).abs().max().item()
            causal_leak_pref = (pref_full[:, :18, :] - pref_pert[:, :18, :]).abs().max().item()
            assert causal_leak_ac == 0.0 and causal_leak_pref == 0.0, (
                f"Future leakage detected! ac={causal_leak_ac}, pref={causal_leak_pref}"
            )
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_tf32

    del ear, ear_cpu
    gc.collect()
    torch.cuda.empty_cache()
    print(
        f"  PASS: CPU bit-exact diff=0.0; GPU hop=6 vs T=36 ac_diff={ac_diff_gpu:.2e} (min_cos={ac_cos_gpu:.7f}), "
        f"pref_diff={pref_diff_gpu:.2e}, future_leak=0.0",
        flush=True,
    )


def test_4_sensevoice_teacher_real_wav_and_distill(device: torch.device) -> None:
    print("[Test 4/5] Verifying SenseVoiceTeacher BF16 forward on real WAV & online distillation step...", flush=True)
    wav_path = _find_sample_wav()
    teacher = SenseVoiceTeacher(
        safetensors_path=SV_SAFETENSORS,
        device=device,
        dtype=torch.bfloat16,
    )
    lfr, sv_ac, sv_pref, sv_ctc = teacher.encode_wav(wav_path)
    T_lfr = lfr.shape[1]
    assert T_lfr > 10, f"Expected real speech frames, got T={T_lfr}"
    assert sv_ac.shape == (1, T_lfr, 512), f"Bad sv_ac shape {tuple(sv_ac.shape)}"
    assert sv_pref.shape == (1, 1024), f"Bad sv_pref shape {tuple(sv_pref.shape)}"
    assert sv_ctc.shape == (1, T_lfr, 25055), f"Bad sv_ctc shape {tuple(sv_ctc.shape)}"
    assert torch.isfinite(sv_ac).all() and torch.isfinite(sv_pref).all() and torch.isfinite(sv_ctc).all()

    collapsed = teacher.collapse_ctc_ids(sv_ctc)[0]
    assert len(collapsed) >= 2, f"Expected non-empty CTC decoded tokens on real speech WAV {wav_path.name}, got {collapsed}"

    # Verify <|auto|> embed.weight[0] * xscale override mechanism
    with tempfile.TemporaryDirectory() as tmpd:
        mock_pt = Path(tmpd) / "model.pt"
        fake_emb = torch.randn(16, 560, dtype=torch.float32) * 0.3
        torch.save({"embed.weight": fake_emb}, mock_pt)
        teacher.override_auto_language_prefix(mock_pt)
        assert teacher.used_auto_lang_prefix is True
        ov_diff = (teacher.query_prefix[0].cpu() - fake_emb[0] * teacher.xscale).abs().max().item()
        assert ov_diff < 1e-5, f"query_prefix[0] override diff {ov_diff}"

    # Run 1 online teacher -> student distillation forward + backward step
    ear = RwkvCausalEar.from_pretrained_warm_start(
        RWKV7_PTH, sensevoice_safetensors_path=SV_SAFETENSORS, with_ctc_head=True, dtype=torch.float32
    ).to(device)
    ear.aux_ctc_head.requires_grad_(False)
    ear.train()

    lfr_clip = lfr[:, : min(T_lfr, 64), :].contiguous()
    T_c = lfr_clip.shape[1]
    lens = torch.tensor([T_c], dtype=torch.long, device=device)
    with torch.no_grad():
        t_ac, t_pref, t_ctc = teacher(lfr_clip, lfr_lengths=lens)

    with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
        s_ac, s_pref = ear(lfr_clip, return_ctc=False, use_cuda_wkv=True)
        loss, metrics = compute_ear_distillation_loss(
            ear, s_ac, s_pref, t_ac, t_pref, t_ctc, lengths=lens
        )
    loss.backward()
    assert torch.isfinite(loss), f"Non-finite distillation loss: {loss}"
    assert ear.stem.fc1.weight.grad is not None and torch.isfinite(ear.stem.fc1.weight.grad).all()
    assert ear.blocks[0].att.receptance.weight.grad is not None and torch.isfinite(ear.blocks[0].att.receptance.weight.grad).all()

    del ear, teacher
    gc.collect()
    torch.cuda.empty_cache()
    print(
        f"  PASS: WAV={wav_path.name} (T_lfr={T_lfr}, decoded_ctc_tokens={len(collapsed)}), "
        f"distill_loss={metrics['loss_total']:.4f}",
        flush=True,
    )


def test_5_export_safetensors_roundtrip_and_dataset(device: torch.device) -> None:
    print("[Test 5/5] Verifying export_ear_safetensors.py round-trip & dataset augmentation pipeline...", flush=True)
    ear = RwkvCausalEar.from_pretrained_warm_start(
        RWKV7_PTH, sensevoice_safetensors_path=SV_SAFETENSORS, with_ctc_head=True, dtype=torch.bfloat16
    ).to(device)
    ear.eval()

    with tempfile.TemporaryDirectory() as tmpd:
        st_with_ctc = Path(tmpd) / "rwkv7_ear_bilingual.safetensors"
        st_no_ctc = Path(tmpd) / "rwkv7_ear_no_ctc.safetensors"

        export_ear_to_safetensors(ear, st_with_ctc, include_ctc=True)
        stats_ctc = validate_ear_safetensors(st_with_ctc, expect_ctc=True)
        assert stats_ctc["total_tensors"] == 412

        export_ear_to_safetensors(ear, st_no_ctc, include_ctc=False)
        stats_no_ctc = validate_ear_safetensors(st_no_ctc, expect_ctc=False)
        assert stats_no_ctc["total_tensors"] == 410

        reloaded = RwkvCausalEar.from_safetensors(st_with_ctc, device=device)
        reloaded.eval()

        torch.manual_seed(999)
        lfr = torch.randn(2, 24, 560, device=device, dtype=torch.bfloat16) * 0.4
        with torch.no_grad():
            ac1, pref1, ctc1 = ear(lfr, return_ctc=True, use_cuda_wkv=True)
            ac2, pref2, ctc2 = reloaded(lfr, return_ctc=True, use_cuda_wkv=True)

        diff_ac = (ac1.float() - ac2.float()).abs().max().item()
        diff_pref = (pref1.float() - pref2.float()).abs().max().item()
        diff_ctc = (ctc1.float() - ctc2.float()).abs().max().item()
        assert diff_ac == 0.0 and diff_pref == 0.0 and diff_ctc == 0.0, (
            f"Round-trip mismatch: ac={diff_ac}, pref={diff_pref}, ctc={diff_ctc}"
        )

    # Also smoke-test dataset augmentation + batch collation on local demo WAV folder
    import random
    rng = random.Random(42)
    raw_pcm = torch.randn(24000, dtype=torch.float32) * 0.25
    bg_pcm = torch.randn(32000, dtype=torch.float32) * 0.15
    aug_pcm = augment_waveform_16k(raw_pcm, [bg_pcm], rng)
    assert aug_pcm.shape == raw_pcm.shape and aug_pcm.abs().max().item() <= 1.0 + 1e-6
    tr_shards, _ = discover_bilingual_shards(REPO_ROOT / "demos")
    assert len(tr_shards) > 0
    lfr_a = reloaded.frontend.cpu().extract_lfr(aug_pcm)
    batch = collate_lfr_batch([
        {"lfr_560": lfr_a, "length": lfr_a.shape[0], "lang": "en"},
        {"lfr_560": lfr_a[:10], "length": 10, "lang": "cs"},
    ])
    assert batch["lfr_560"].shape == (2, lfr_a.shape[0], 560) and batch["lengths"].tolist() == [lfr_a.shape[0], 10]

    del ear, reloaded
    gc.collect()
    torch.cuda.empty_cache()
    print(
        f"  PASS: Safetensors validated ({stats_ctc['total_tensors']} tensors w/ CTC, "
        f"{stats_no_ctc['total_tensors']} core), round-trip diff=0.0",
        flush=True,
    )


def main() -> int:
    assert torch.cuda.is_available(), "Local CUDA GPU is required to run test_ear_local.py"
    torch.cuda.init()
    device = torch.device("cuda", 0)
    torch.cuda.reset_peak_memory_stats(device)

    test_1_warm_start_and_frontend()
    test_2_wkv7_cuda_forward_backward_parity(device)
    test_3_streaming_chunked_vs_full_and_causality(device)
    test_4_sensevoice_teacher_real_wav_and_distill(device)
    test_5_export_safetensors_roundtrip_and_dataset(device)

    peak_bytes = torch.cuda.max_memory_allocated(device)
    peak_mib = peak_bytes / (1024 ** 2)
    assert peak_bytes < MAX_VRAM_BYTES, f"Peak GPU memory {peak_mib:.1f} MiB exceeded 1.5 GiB ceiling!"
    print(f"\n[ALL 5 EAR UNIT TESTS PASSED] Peak CUDA VRAM = {peak_mib:.1f} MiB (< 1536.0 MiB budget)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
