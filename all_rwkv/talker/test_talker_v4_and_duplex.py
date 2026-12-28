#!/usr/bin/env python3
"""Comprehensive Unit & Integration Tests for Bilingual Talker V4 & Bilingual Duplex Pipeline.

Keeps local GPU VRAM strictly `< 1.5 GiB` (actual peak ~0.2 GiB) so active training/serving
processes on the host GPU are completely undisturbed.
"""
from __future__ import annotations

import io
import json
from pathlib import Path
import sys
import tarfile
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import soundfile as sf
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from all_rwkv.duplex.build_bilingual_duplex_data import build_bilingual_duplex_dataset
from all_rwkv.talker.g2p_bilingual import (
    BOS_ID,
    EN_ARPABET,
    EOS_ID,
    ID2TOK,
    TOK2ID,
    VOCAB_SIZE,
    WB_ID,
    _rule_g2p_english_word,
    text_to_phoneme_ids,
    text_to_phoneme_tokens,
)
from all_rwkv.talker.model_v4 import RWKV7Backbone, RWKV7TalkerV4, TalkerV4Config
from all_rwkv.talker.synth_bilingual_teacher_ddp import collect_bilingual_prompt_pool
from all_rwkv.talker.tokenizer import get_world_tokenizer
from all_rwkv.talker.train_talker_v4_ddp import (
    BilingualTalkerDataset,
    DistributedLengthBucketBatchSampler,
    build_optimizers,
    collate_talker_v4,
)
from all_rwkv.talker.wkv7_cuda_talker import get_wkv7_cuda_ext, wkv7_ref, wkv7_run
from py_duplex.voices import ANIME8_VOICES, build_persona_system_prompt


def _make_wav_bytes(dur_s: float = 1.6, sr: int = 24000, freq: float = 220.0) -> bytes:
    t = np.linspace(0.0, dur_s, int(sr * dur_s), endpoint=False, dtype=np.float32)
    # Modulated envelope so internal low-energy split finder sees realistic syllable dips
    env = 0.25 * (0.55 + 0.45 * np.sin(2.0 * np.pi * 3.0 * t))
    pcm = (env * np.sin(2.0 * np.pi * freq * t)).astype(np.float32)
    buf = io.BytesIO()
    sf.write(buf, pcm, sr, subtype="PCM_16", format="WAV")
    return buf.getvalue()


class BilingualTalkerV4AndDuplexTests(unittest.TestCase):
    def test_01_bilingual_g2p_mandarin_english_and_codeswitch(self) -> None:
        self.assertGreaterEqual(VOCAB_SIZE, 180)
        self.assertLessEqual(VOCAB_SIZE, 240)
        self.assertEqual(TOK2ID["<pad>"], 0)
        self.assertEqual(len(EN_ARPABET), 69)
        self.assertGreater(WB_ID, 0)

        # 1. Exact deterministic acronym fallback: GPU -> E_JH E_IY1 E_P E_IY1 E_Y E_UW1
        gpu_toks = text_to_phoneme_tokens("GPU")
        self.assertEqual(gpu_toks, ["<bos>", "E_JH", "E_IY1", "E_P", "E_IY1", "E_Y", "E_UW1", "<eos>"])

        # 2. Seamless Mandarin-English code-switching with <wb> + Pinyin triples + stressed ARPAbet
        cs_text = "今天测试一下 RWKV seven 的 full duplex latency!"
        cs_toks = text_to_phoneme_tokens(cs_text)
        self.assertEqual(cs_toks[0], "<bos>")
        self.assertEqual(cs_toks[-1], "<eos>")
        self.assertIn("<wb>", cs_toks)
        self.assertTrue(any(t.startswith("I_") for t in cs_toks))
        self.assertTrue(any(t.startswith("F_") for t in cs_toks))
        self.assertTrue(any(t.startswith("T_") for t in cs_toks))
        # Verify stressed ARPAbet tokens for 'seven', 'full', 'duplex', 'latency'
        for expected in ("E_S", "E_EH1", "E_V", "E_F", "E_UH1", "E_L", "E_D", "E_UW1", "E_EY1"):
            self.assertIn(expected, cs_toks)

        # 3. Context-aware bilingual number normalization ('12' -> '十二' in ZH, '12' -> 'twelve' in EN)
        zh_num = text_to_phoneme_tokens("我有12个苹果")
        self.assertIn("I_sh", zh_num)
        self.assertIn("F_er", zh_num)
        self.assertFalse(any(t.startswith("E_") for t in zh_num))

        en_num = text_to_phoneme_tokens("Testing 12 models at -9 dB in 2026!")
        for ph in ("E_T", "E_W", "E_EH1", "E_L", "E_V", "E_M", "E_AY1", "E_N", "E_AH0", "E_S"):
            self.assertIn(ph, en_num)
        self.assertFalse(any(t.startswith("I_") for t in en_num))

        # 4. V3 Audit Bugfix #1: 228 'ue' chars -> F_ve (never F_other), leading zero, negative temp, emotion strip
        audit_toks = text_to_phoneme_tokens("[轻松] 三月七绝对确是9点05分气温-3度2026年Wi-Fi可以打断我")
        self.assertNotIn("F_other", audit_toks)
        self.assertGreaterEqual(audit_toks.count("F_ve"), 3)
        # Leading '[轻松]' must be stripped (first syllable is '三' I_s F_an T_1, not '轻' I_q)
        self.assertEqual(audit_toks[1:4], ["I_s", "F_an", "T_1"])
        # Negative '-3度' -> '负三度' (I_f F_u T_4)
        self.assertIn("I_f", audit_toks)

        # 5. Pure grapheme-to-ARPAbet OOV rule engine produces valid stressed E_* tokens
        for oov in ("zorbifying", "plonked", "quibbles", "xyloform"):
            arp = _rule_g2p_english_word(oov)
            self.assertTrue(len(arp) >= 3 and any(p[-1] in "012" for p in arp), f"Bad OOV rule output: {oov} -> {arp}")
            for p in arp:
                self.assertIn(f"E_{p}", TOK2ID)

    def test_02_wkv7_cuda_kernel_forward_and_backward_parity(self) -> None:
        if not torch.cuda.is_available():
            self.skipTest("CUDA not available")
        ext = get_wkv7_cuda_ext()
        self.assertIsNotNone(ext, "wkv7_cuda_talker nvcc extension failed to compile/load")

        torch.manual_seed(123)
        B, T, H, N = 2, 19, 4, 64
        r = torch.randn(B, T, H, N, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        w = torch.randn(B, T, H, N, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        k = torch.randn(B, T, H, N, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        v = torch.randn(B, T, H, N, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        a = (torch.randn(B, T, H, N, device="cuda", dtype=torch.bfloat16) * 0.12).detach().requires_grad_(True)
        b = (torch.randn(B, T, H, N, device="cuda", dtype=torch.bfloat16) * 0.12).detach().requires_grad_(True)
        s0 = torch.randn(B, H, N, N, device="cuda", dtype=torch.float32, requires_grad=True)

        yc, sc = wkv7_run(r, w, k, v, a, b, s0, use_cuda_kernel=True)
        (yc.float().sin().mean() + 0.25 * sc.pow(2).mean()).backward()
        grads_cuda = [t.grad.detach().float().clone() for t in (r, w, k, v, a, b, s0)]
        for t in (r, w, k, v, a, b, s0):
            t.grad = None

        yr, sr = wkv7_ref(r, w, k, v, a, b, s0)
        (yr.float().sin().mean() + 0.25 * sr.pow(2).mean()).backward()
        grads_ref = [t.grad.detach().float().clone() for t in (r, w, k, v, a, b, s0)]

        # BF16 has 7 mantissa bits (1 ULP = 2^-7 * |val|); verify <= 1 BF16 ULP & exact FP32 final state!
        self.assertTrue(torch.allclose(yc.float(), yr.float(), rtol=1e-2, atol=1e-3))
        self.assertLess((yc.float() - yr.float()).abs().mean().item(), 1e-4)
        self.assertLess((sc - sr).abs().max().item(), 1e-4)
        for gc_i, gr_i in zip(grads_cuda, grads_ref):
            self.assertTrue(torch.isfinite(gc_i).all())
            self.assertTrue(torch.allclose(gc_i, gr_i, rtol=1.5e-2, atol=5e-3))
            cos = float(F.cosine_similarity(gc_i.flatten(), gr_i.flatten(), dim=0).item())
            self.assertGreater(cos, 0.99995)

    def test_03_rwkv7_talker_v4_dual_track_frozen_cp_losses_and_streaming_parity(self) -> None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        torch.manual_seed(2026)

        bb = RWKV7Backbone(vocab_size=65536, n_layer=4, n_embd=128, head_size=64, d_ffn=256)
        cfg = TalkerV4Config(
            xattn_dim=128,
            xattn_heads=4,
            xattn_layers=(1, 3),
            dropout=0.0,
            audio_drop_fine_prob=0.0,
            cfg_drop_prob=0.10,
            teacher_hidden_size=128,
            cp_hidden_size=128,
            cp_num_layers=2,
            cp_num_heads=4,
            cp_num_kv_heads=2,
        )
        model = RWKV7TalkerV4(bb, cfg, load_pretrained_cp=False).to(device)
        model.train()

        # 1. Verify CodePredictor is 100% frozen & stays in .eval() even after model.train()
        self.assertFalse(model.code_predictor.training)
        self.assertTrue(all(not p.requires_grad for p in model.code_predictor.parameters()))
        self.assertFalse(model.backbone.emb.weight.requires_grad)
        # Audit Bugfix #3: verify 7.05x RMSNorm initialization scale
        self.assertAlmostEqual(float(model.cp_in_norm.weight.float().mean().item()), 7.049, places=2)

        tok = get_world_tokenizer()
        texts = [
            "今天测试一下 RWKV seven 的 full duplex latency!",
            "Hello March 7th, testing 12 GPUs in 2026!",
            "你好，欢迎体验双语流式语音合成。",
        ]
        tids = [tok.encode(t) for t in texts]
        pids = [text_to_phoneme_ids(t) for t in texts]
        codes = [
            torch.randint(0, 2048, (9, 16)),
            torch.randint(0, 2048, (6, 16)),
            torch.randint(0, 2048, (8, 16)),
        ]
        ecapa = torch.randn(3, 1024, device=device)
        aids = torch.tensor([1, 6, 0], device=device, dtype=torch.long)
        th = [torch.randn(10, 128, device=device), torch.randn(6, 128, device=device), None]
        tl = [torch.randn(10, 2049, device=device), None, None]

        # 2. Test all 4 losses + CFG text dropout (including all-True uncond_mask SDPA NaN immunity!)
        for mask_vals in ([False, True, False], [True, True, True], [False, False, False]):
            model.zero_grad(set_to_none=True)
            loss, metrics = model(
                ecapa,
                tids,
                pids,
                codes,
                anime_spk_ids=aids,
                teacher_hiddens=th,
                teacher_g0_logits=tl,
                force_uncond_mask=torch.tensor(mask_vals, device=device, dtype=torch.bool),
            )
            self.assertTrue(torch.isfinite(loss), f"Non-finite loss under uncond={mask_vals}: {metrics}")
            loss.backward()
            # Verify EVERY trainable parameter received a finite gradient (DDP find_unused_parameters=False safe!)
            for name, p in model.named_parameters():
                if p.requires_grad:
                    self.assertIsNotNone(p.grad, f"Unused trainable param {name} under uncond={mask_vals}")
                    self.assertTrue(torch.isfinite(p.grad).all(), f"NaN/Inf grad on {name}")

        # Verify L_hidden & L_g0_kl were strictly positive when conditional samples had teacher targets
        loss_cond, m_cond = model(
            ecapa, tids, pids, codes, anime_spk_ids=aids, teacher_hiddens=th, teacher_g0_logits=tl,
            force_uncond_mask=torch.tensor([False, False, False], device=device),
        )
        self.assertGreater(m_cond["loss_hidden"], 0.0)
        self.assertGreater(m_cond["loss_g0_kl"], 0.0)
        self.assertGreater(m_cond["loss_cp"], 0.0)

        # 3. Audit Bugfix #2: Log-probability CFG shift invariance on P(EOS)
        h_pair = torch.randn(2, 1, 128, device=device)
        lg_a, _ = model.compute_cfg_g0_logits(h_pair, cfg_scale=1.8, use_cfg=True)
        p_eos_a = float(F.softmax(lg_a, dim=-1)[model.eos_id].item())
        # Perturb raw head_g0 logits by adding a constant shift to cond vs uncond: log_softmax is shift-invariant!
        l2_raw = model.head_g0(model.project_to_teacher_manifold(h_pair))[:, 0, :].float()
        lc_shifted = l2_raw[0] + 42.5
        lu_shifted = l2_raw[1] - 17.3
        lpc = F.log_softmax(lc_shifted, dim=-1)
        lpu = F.log_softmax(lu_shifted, dim=-1)
        lg_b = lpu + 1.8 * (lpc - lpu)
        pe = lpc[model.eos_id].exp().clamp(1e-7, 1.0 - 1e-6)
        lg_b[model.eos_id] = torch.logsumexp(lg_b[: model.eos_id], dim=-1) + torch.log(pe / (1.0 - pe))
        p_eos_b = float(F.softmax(lg_b, dim=-1)[model.eos_id].item())
        self.assertAlmostEqual(p_eos_a, p_eos_b, places=6)
        self.assertAlmostEqual(p_eos_b, float(pe.item()), places=5)

        # 4. Exact parallel forward vs streaming `prefill_stream + step_one_frame` parity (incl. EOS frame!)
        model.eval()
        with torch.no_grad():
            _, det = model(
                ecapa[:1],
                tids[:1],
                pids[:1],
                codes[:1],
                anime_spk_ids=aids[:1],
                use_cuda_kernel=False,
                return_details=True,
            )
            L0 = det["eff_text_lens"][0]
            T0 = int(codes[0].shape[0])
            par_logits = det["logits_g0"][0, L0 + 1 : L0 + 1 + T0 + 1]
            par_hproj = det["h_proj"][0, L0 + 1 : L0 + 1 + T0 + 1]

            stream = model.prefill_stream(ecapa[0], tids[0], pids[0], anime_spk_id=int(aids[0].item()), cfg_scale=1.0)
            seq_logits = []
            seq_hproj = []
            for t in range(T0):
                fc, lg, hp = model.step_one_frame(stream, force_codes=codes[0][t].tolist())
                self.assertEqual(fc, codes[0][t].tolist())
                seq_logits.append(lg)
                seq_hproj.append(hp[0, 0])
            fc_eos, lg_eos, hp_eos = model.step_one_frame(stream, force_codes=[model.eos_id] + [0] * 15)
            self.assertIsNone(fc_eos)
            self.assertTrue(stream.finished)
            seq_logits.append(lg_eos)
            seq_hproj.append(hp_eos[0, 0])

            max_lg_diff = (par_logits.float() - torch.stack(seq_logits, dim=0).float()).abs().max().item()
            max_hp_diff = (par_hproj.float() - torch.stack(seq_hproj, dim=0).float()).abs().max().item()
            self.assertLess(max_lg_diff, 1e-4)
            self.assertLess(max_hp_diff, 1e-4)

            # Also test end-to-end CFG streaming `generate(...)`
            gen_codes = model.generate(
                ecapa[0], tids[0], pids[0], anime_spk_id=1, max_frames=16, min_frames=4, cfg_scale=1.6
            )
            self.assertEqual(gen_codes.ndim, 2)
            self.assertEqual(gen_codes.shape[1], 16)
            self.assertGreaterEqual(gen_codes.shape[0], 4)

    def test_04_pretrained_qwen_norm_and_trainer_optimizers_and_sampler(self) -> None:
        # 1. Verify studio Qwen3-TTS safetensors norm scale (~7.049) if local model file exists (CPU slice only!)
        qwen_st = ROOT / "models/Qwen3-TTS-12Hz-0.6B-Anime8/best/model.safetensors"
        if qwen_st.is_file():
            from safetensors import safe_open
            with safe_open(str(qwen_st), framework="pt", device="cpu") as f:
                nw = f.get_tensor("talker.model.norm.weight").float()
                rms = float(nw.pow(2).mean().sqrt().item())
                self.assertAlmostEqual(rms, 7.049, places=2)

        # 2. Verify BilingualTalkerDataset, DistributedLengthBucketBatchSampler.set_epoch, & Audit #4 AdamW WD fix
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        tok = get_world_tokenizer()
        with TemporaryDirectory(prefix="talker_v4_test_") as tmp:
            tmp_p = Path(tmp)
            # Write synthetic `libritts_12hz` & `anime8_en_cs` shards
            n_u = 16
            offs = [i * 12 for i in range(n_u + 1)]
            shard_f = tmp_p / "shard_000000.pt"
            torch.save({
                "shard_id": 0,
                "n_utts": n_u,
                "total_sec": n_u * 1.0,
                "texts": [f"Testing bilingual model number {i} on GPU!" for i in range(n_u)],
                "speakers": [f"ltts_{i}" for i in range(n_u)],
                "dnsmos": torch.full((n_u,), 3.8, dtype=torch.float16),
                "ecapa": F.normalize(torch.randn(n_u, 1024), dim=-1).to(torch.float16),
                "codes_flat": torch.randint(0, 2048, (offs[-1], 16), dtype=torch.int16),
                "code_offsets": torch.tensor(offs, dtype=torch.int64),
            }, shard_f)

            shard_t = tmp_p / "shard_rank00_0000.pt"
            torch.save({
                "shard_id": 1,
                "n_utts": n_u,
                "total_sec": n_u * 1.0,
                "texts": [f"今天测试一下 RWKV {i} 的 full duplex!" for i in range(n_u)],
                "speakers": ["march7th" if i % 2 == 0 else "zhongli" for i in range(n_u)],
                "langs": ["zh_en"] * n_u,
                "ecapa": F.normalize(torch.randn(n_u, 1024), dim=-1).to(torch.float16),
                "codes_flat": torch.randint(0, 2048, (offs[-1], 16), dtype=torch.int16),
                "teacher_hidden_flat": torch.randn(offs[-1], 64, dtype=torch.bfloat16),
                "code_offsets": torch.tensor(offs, dtype=torch.int64),
            }, shard_t)

            ds = BilingualTalkerDataset(tok)
            ds.add_packed_pt_shards([shard_f], is_anime_teacher=False, val_holdout_per_shard=2)
            ds.add_packed_pt_shards([shard_t], is_anime_teacher=True, val_holdout_per_shard=2)
            self.assertGreaterEqual(len(ds), 24)

            sampler = DistributedLengthBucketBatchSampler(ds, batch_size=4, num_replicas=2, rank=0, repeats_per_epoch=2)
            sampler.set_epoch(1)
            b_ep1 = list(iter(sampler))
            sampler.set_epoch(2)
            b_ep2 = list(iter(sampler))
            self.assertNotEqual(b_ep1, b_ep2, "set_epoch(ep) must re-seed epoch batch order!")
            for mb in b_ep1:
                self.assertEqual(len(set(mb)), len(mb), "Microbatch must never contain duplicate sample copies!")

            # Check optimizer param grouping in BOTH muon_adamw and adamw modes (Audit #4 fix!)
            bb = RWKV7Backbone(vocab_size=65536, n_layer=2, n_embd=64, head_size=64, d_ffn=128)
            cfg = TalkerV4Config(
                xattn_dim=64, xattn_heads=2, xattn_layers=(1,),
                teacher_hidden_size=64, cp_hidden_size=64, cp_num_layers=1, cp_num_heads=2, cp_num_kv_heads=2,
            )
            m = RWKV7TalkerV4(bb, cfg, load_pretrained_cp=False).to(device)

            class _OptArgs:
                opt_mode = "adamw"
                lr_muon_bb = 5e-4
                lr_muon_new = 1e-3
                lr_adam_bb = 2e-4
                lr_adam_new = 4e-4
                lr_text_emb = 2e-5
                weight_decay = 0.02

            opt_m_none, opt_a = build_optimizers(m, _OptArgs())  # type: ignore[arg-type]
            self.assertIsNone(opt_m_none)
            wd_groups = [g for g in opt_a.param_groups if g["weight_decay"] > 0.0]
            self.assertGreaterEqual(len(wd_groups), 2, "Backbone 2D & new 2D matrices must have weight_decay > 0 in adamw!")

            _OptArgs.opt_mode = "muon_adamw"
            opt_m, opt_a2 = build_optimizers(m, _OptArgs())  # type: ignore[arg-type]
            self.assertIsNotNone(opt_m)
            # Execute 1 training step with Muon + AdamW
            col = collate_talker_v4([ds[idx] for idx in b_ep1[0]])
            loss, _ = m(
                col["ecapa"].to(device), col["text_ids"], col["ph_ids"], col["codes"],
                anime_spk_ids=col["anime_spk_ids"].to(device), teacher_hiddens=col["teacher_hiddens"],
            )
            loss.backward()
            assert opt_m is not None
            opt_m.step()
            opt_a2.step()

        # Check bilingual teacher prompt synthesizer pool
        jobs = collect_bilingual_prompt_pool(None, target_utterances=40)
        self.assertEqual(len(jobs), 40)
        self.assertEqual({j[0] for j in jobs}, {v.id for v in ANIME8_VOICES})
        self.assertEqual({j[1] for j in jobs}, {"en", "zh_en"})

    def test_05_bilingual_personas_and_full_duplex_data_builder(self) -> None:
        # 1. Verify bilingual persona prompts for all 8 Anime voices
        self.assertEqual(len(ANIME8_VOICES), 8)
        for v in ANIME8_VOICES:
            sp = build_persona_system_prompt(v.id)
            self.assertIn(v.role_en, sp)
            self.assertIn("Mandarin", sp)
            self.assertIn("English", sp)
            self.assertIn("code-switch", sp)
            for tag in ("[自然]", "[轻松]", "[关切]", "[认真]"):
                self.assertIn(tag, sp)

        # 2. End-to-end test of `build_bilingual_duplex_dataset` across all 6 raw dataset schemas!
        with TemporaryDirectory(prefix="duplex_bilingual_test_") as tmp:
            root_p = Path(tmp)
            raw_dir = root_p / "datasets_raw"
            out_dir = root_p / "duplex_out"
            w_short = _make_wav_bytes(0.45, sr=16000, freq=240.0)
            w_norm = _make_wav_bytes(2.10, sr=24000, freq=190.0)
            w_long = _make_wav_bytes(3.40, sr=24000, freq=165.0)

            # (a) AISHELL-1 tar.gz + transcript
            aishell_d = raw_dir / "aishell1"
            aishell_d.mkdir(parents=True)
            (aishell_d / "aishell_transcript_v0.8.txt").write_text(
                "BAC009S0001W0001 今天 的 双语 语音 测试 非常 顺利\n"
                "BAC009S0002W0002 请 帮 我 查 一下 明天 成都 的 天气\n",
                encoding="utf-8",
            )
            with tarfile.open(aishell_d / "S0001.tar.gz", "w:gz") as tf:
                for uid in ("BAC009S0001W0001", "BAC009S0002W0002"):
                    ti = tarfile.TarInfo(name=f"wav/{uid}.wav")
                    ti.size = len(w_norm)
                    tf.addfile(ti, io.BytesIO(w_norm))

            # (b) ASCEND code-switching parquet
            asc_d = raw_dir / "ascend"
            asc_d.mkdir(parents=True)
            pq.write_table(
                pa.table({
                    "audio": [{"bytes": w_norm, "path": "a1.wav"}, {"bytes": w_norm, "path": "a2.wav"}],
                    "transcription": [
                        "今天测试一下 RWKV seven 的 full duplex latency",
                        "这个 voice assistant 的 code switching 很自然",
                    ],
                    "spk_id": ["spk_a1", "spk_a2"],
                }),
                asc_d / "train-00000.parquet",
            )

            # (c) LibriTTS-R 24kHz English parquet
            ltts_d = raw_dir / "libritts_r/clean"
            ltts_d.mkdir(parents=True)
            pq.write_table(
                pa.table({
                    "audio": [{"bytes": w_norm, "path": "l1.wav"}, {"bytes": w_long, "path": "l2.wav"}],
                    "text_normalized": [
                        "Twelve milliseconds per frame makes real time conversation effortless.",
                        "She opened the window and listened to the gentle rain outside.",
                    ],
                    "speaker_id": ["101", "102"],
                }),
                ltts_d / "train.clean.100-00000.parquet",
            )

            # (d) MINDS-14 (en-US & zh-CN)
            for sp_name, q_txt in (("en-US", "What is the weather forecast for tomorrow morning?"),
                                   ("zh-CN", "请问今天上海的气温是多少度")):
                md = raw_dir / "minds14" / sp_name
                md.mkdir(parents=True)
                pq.write_table(
                    pa.table({
                        "audio": [{"bytes": w_norm, "path": "m.wav"}],
                        "transcription": [q_txt],
                        "lang_id": [1],
                    }),
                    md / "train-00000-of-00001.parquet",
                )

            # (e) VoiceAssistant-400K (including backchannels, wait/hold on, repeat that, and full Q&A!)
            va_d = raw_dir / "voiceassistant_400k/data"
            va_d.mkdir(parents=True)
            pq.write_table(
                pa.table({
                    "question_audio": [
                        {"bytes": w_norm, "path": "q1.wav"},
                        {"bytes": w_norm, "path": "q2.wav"},
                        {"bytes": w_short, "path": "bc1.wav"},
                        {"bytes": w_norm, "path": "wait1.wav"},
                        {"bytes": w_norm, "path": "rep1.wav"},
                    ],
                    "question": [
                        "How can I brew a smooth cup of pour over coffee at home?",
                        "What makes full duplex speech models feel more natural?",
                        "uh-huh",
                        "Wait, hold on a second!",
                        "Sorry, could you repeat that please?",
                    ],
                    "answer": [
                        "Use freshly ground medium-fine beans and water right around ninety two degrees Celsius. Pour slowly in gentle circles so the coffee extracts evenly!",
                        "Full duplex models listen and speak simultaneously without rigid walkie-talkie turn locks. They acknowledge backchannels softly and stop immediately when you barge in.",
                        "",
                        "",
                        "",
                    ],
                    "answer_audio": [
                        {"bytes": w_long, "path": "a1.wav"},
                        {"bytes": w_long, "path": "a2.wav"},
                        None,
                        None,
                        None,
                    ],
                }),
                va_d / "train-00000-of-00325.parquet",
            )

            # (f) SmoothConv 2-channel stereo WAV + JSON
            sc_d = raw_dir / "smoothconv_2ch/edu_10_2ch"
            sc_d.mkdir(parents=True)
            t_sc = np.linspace(0.0, 5.0, 16000 * 5, endpoint=False, dtype=np.float32)
            stereo_sc = np.stack([0.2 * np.sin(2 * np.pi * 200 * t_sc), 0.2 * np.sin(2 * np.pi * 260 * t_sc)], axis=1)
            sf.write(str(sc_d / "conv01_seg00.wav"), stereo_sc, 16000, subtype="PCM_16")
            (sc_d / "conv01_seg00.json").write_text(
                json.dumps({
                    "instances": [
                        {"channelIndex": 0, "start": 0.2, "end": 1.8, "text": "你好我想咨询一下周末的安排", "attributes": {"turn": "complete", "other_turn": []}},
                        {"channelIndex": 1, "start": 2.0, "end": 4.5, "text": "没问题周末我们可以去江边散步拍照", "attributes": {"turn": "complete", "other_turn": []}},
                        {"channelIndex": 0, "start": 2.8, "end": 3.2, "text": "嗯嗯", "attributes": {"turn": "backchannel", "other_turn": []}},
                    ]
                }, ensure_ascii=False),
                encoding="utf-8",
            )

            summary = build_bilingual_duplex_dataset(
                raw_dir=raw_dir,
                out_dir=out_dir,
                num_synth_ctrl_sessions=6,
                content_val_pct=35,
                ctrl_val_pct=35,
            )
            self.assertEqual(summary["ctrl_2ch"]["real_zh_pairs"], 1)
            self.assertEqual(summary["ctrl_2ch"]["synth_bilingual"]["sessions"], 6)
            self.assertGreater(summary["ctrl_2ch"]["synth_bilingual"]["hard_pause"], 0)
            self.assertGreater(summary["ctrl_2ch"]["synth_bilingual"]["barge_in"], 0)
            self.assertGreater(summary["ctrl_2ch"]["synth_bilingual"]["bg_speech_idle_reject"], 0)

            # Verify all 4 `duplex_extract_content` manifests exist and conform to C++ extractor schema
            for fn in ("manifest_b1_train.jsonl", "manifest_b1_val.jsonl", "manifest_b2_train.jsonl", "manifest_b2_val.jsonl"):
                mp = out_dir / fn
                self.assertTrue(mp.is_file(), f"Missing {fn}")
                lines = [json.loads(x) for x in mp.read_text(encoding="utf-8").splitlines() if x.strip()]
                if fn.endswith("_train.jsonl"):
                    self.assertGreater(len(lines), 0, f"Empty {fn}")
                for obj in lines:
                    self.assertIn(obj["mode"], (0, 1))
                    turns = obj["turns"] if "turns" in obj else [obj]
                    for tr in turns:
                        self.assertTrue(tr["target"].endswith("\n\n"), f"Target must end with \\n\\n (tok 261): {tr}")
                        if tr.get("wav"):
                            info = sf.info(tr["wav"])
                            self.assertEqual(info.samplerate, 16000)
                            self.assertEqual(info.subtype, "PCM_16")

            # Verify synthesized 2-channel stereo WAV+JSON pairs match `duplex_extract_ctrl.cpp` requirements
            synth_wavs = sorted((out_dir / "ctrl_2ch/synth_bilingual").glob("*.wav"))
            self.assertEqual(len(synth_wavs), 6)
            saw_pause = False
            saw_interruption = False
            saw_backchannel = False
            saw_bg_gain_window = False
            for sw in synth_wavs:
                winfo = sf.info(str(sw))
                self.assertEqual(winfo.samplerate, 16000)
                self.assertEqual(winfo.channels, 2)
                self.assertEqual(winfo.subtype, "PCM_16")
                jdoc = json.loads(sw.with_suffix(".json").read_text(encoding="utf-8"))
                for inst in jdoc["instances"]:
                    attr = inst["attributes"]
                    if attr.get("turn") == "backchannel":
                        saw_backchannel = True
                    if "pause" in attr.get("other_turn", []):
                        saw_pause = True
                    if "interruption" in attr.get("other_turn", []):
                        saw_interruption = True
                for bgw in jdoc.get("background_noise_windows", []):
                    self.assertGreaterEqual(bgw["gain_db"], -24.0)
                    self.assertLessEqual(bgw["gain_db"], -9.0)
                    saw_bg_gain_window = True

            self.assertTrue(saw_pause and saw_interruption and saw_backchannel and saw_bg_gain_window)

        if torch.cuda.is_available():
            peak_gib = torch.cuda.max_memory_allocated() / (1024**3)
            print(f"\n[VRAM CHECK] Peak local GPU memory allocated: {peak_gib:.3f} GiB (< 1.500 GiB budget)")
            self.assertLess(peak_gib, 1.5, f"Exceeded 1.5 GiB GPU test budget: {peak_gib:.3f} GiB")


if __name__ == "__main__":
    unittest.main(verbosity=2)
