"""Unit tests for bilingual Mandarin & English lexical/prosodic stress, neutral tone (`轻声`),
foot-aware third-tone sandhi, polyphones, and Pure RWKV-7 MelFlow/Vocos stress-crest guards."""
from __future__ import annotations

import importlib.util
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def _load_g2p():
    spec = importlib.util.spec_from_file_location(
        "g2p_bilingual_direct",
        ROOT / "all_rwkv/talker/g2p_bilingual.py",
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


G2P = _load_g2p()


def _zh_tones(text: str) -> list[str]:
    toks = G2P.text_to_phoneme_tokens(text)
    return [t for t in toks if t.startswith("T_")]


def _zh_triples(text: str) -> list[tuple[str, str, str]]:
    toks = [t for t in G2P.text_to_phoneme_tokens(text) if t.startswith(("I_", "F_", "T_"))]
    return [(toks[i], toks[i + 1], toks[i + 2]) for i in range(0, len(toks) - 2, 3)]


class TestBilingualProsodicStress(unittest.TestCase):
    def test_vocab_size_invariant(self) -> None:
        self.assertEqual(G2P.VOCAB_SIZE, 208)

    def test_english_function_word_destressing_and_prepausal_retention(self) -> None:
        # "You can call me Furina, or just Furi if you want to be casual."
        toks = G2P.text_to_phoneme_tokens(
            "You can call me Furina, or just Furi if you want to be casual."
        )
        joined = " ".join(toks)
        # Function words in connected position MUST use unstressed `0` weak forms
        self.assertIn("E_Y E_UW0 <wb> E_K E_AH0 E_N <wb> E_K E_AO1 E_L <wb> E_M E_IY0", joined)
        self.assertIn("E_F E_UH1 E_R E_IY0", joined)  # Furi -> FOO-ree (not FUH-rih)
        self.assertIn("E_IH0 E_F <wb> E_Y E_UW0 <wb> E_W E_AA1 E_N E_T <wb> E_T E_AH0 <wb> E_B E_IY0", joined)

        # Prevocalic "the opera" -> DH IY0, preconsonantal "the star" -> DH AH0
        t_prev = " ".join(G2P.text_to_phoneme_tokens("the star of the opera stage"))
        self.assertIn("E_DH E_AH0 <wb> E_S T".replace("S T", "S E_T"), t_prev)
        self.assertIn("E_AH0 E_V <wb> E_DH E_IY0 <wb> E_AA1 E_P", t_prev)

        # Prepausal function word keeps strong stress `1`: "someone to chat with."
        t_prep = " ".join(G2P.text_to_phoneme_tokens("someone to chat with."))
        self.assertIn("E_T E_AH0 <wb> E_CH E_AE1 E_T <wb> E_W E_IH1 E_DH .", t_prep)

    def test_english_glottal_syllabic_nasal_and_acronym_nuclear_stress(self) -> None:
        # "all written in the script" -> written = R IH1 T AH0 N (not 1-syllable R IH1 N!)
        t_wr = " ".join(G2P.text_to_phoneme_tokens("Zero attention layers, all written in the script."))
        self.assertIn("E_R E_IH1 E_T E_AH0 E_N", t_wr)
        self.assertIn("E_AH0 E_T E_EH1 E_N E_SH E_AH0 E_N", t_wr)

        # "pure RWKV recurrence" -> RWKV has nuclear stress `2-2-2-1` on final letter V, 0 internal <wb>
        t_ac = G2P.text_to_phoneme_tokens("pure RWKV recurrence.")
        # Extract RWKV tokens between pure (`E_P E_Y UH1 E_R <wb>`) and `<wb> E_R E_IH0`
        s_ac = " ".join(t_ac)
        self.assertIn("E_AA2 E_R E_D E_AH2 E_B E_AH0 E_L E_Y E_UW0 E_K E_EY2 E_V E_IY1", s_ac)

        # Single-vowel content verb "make" must have primary stress `1` (`E_M E_EY1 E_K`), not `2`, while non-initial relative `who` is `0`
        t_mk = " ".join(G2P.text_to_phoneme_tokens("the one who loves to make a splash."))
        self.assertIn("E_HH E_UW0 <wb> E_L E_AH1 E_V E_Z <wb> E_T E_AH0 <wb> E_M E_EY1 E_K", t_mk)

        # Prenominal "compact stack" avoids AE2+AE1 stress clash
        t_cp = " ".join(G2P.text_to_phoneme_tokens("in one compact stack."))
        self.assertIn("E_K E_AA1 E_M E_P E_AE0 E_K E_T <wb> E_S E_T E_AE1 E_K", t_cp)

    def test_mandarin_obligatory_neutral_tone_and_verb_reduplication(self) -> None:
        # 漂亮 -> 4-5, 晚上 -> 3-5, 味道 -> 4-5, 衣服 -> 1-5, 打听 -> 3-5, 明白 -> 2-5, 舒服 -> 1-5
        self.assertEqual(_zh_tones("最漂亮"), ["T_4", "T_4", "T_5"])
        self.assertEqual(_zh_tones("很有味道"), ["T_2", "T_3", "T_4", "T_5"])
        self.assertEqual(_zh_tones("浅色衣服"), ["T_3", "T_4", "T_1", "T_5"])
        self.assertEqual(_zh_tones("打听一下"), ["T_3", "T_5", "T_2", "T_4"])
        self.assertEqual(_zh_tones("嗯嗯，明白"), ["T_2", "T_5", "T_2", "T_5"])
        self.assertEqual(_zh_tones("挺舒服的"), ["T_3", "T_1", "T_5", "T_5"])

        # Locative -上 & classifier -个
        self.assertEqual(_zh_tones("散步路上"), ["T_4", "T_4", "T_4", "T_5"])
        self.assertEqual(_zh_tones("南京路上的"), ["T_2", "T_1", "T_4", "T_5", "T_5"])
        self.assertEqual(_zh_tones("一个人"), ["T_2", "T_5", "T_2"])
        self.assertEqual(_zh_tones("整个人"), ["T_3", "T_5", "T_2"])

        # Verb reduplication AA -> T_x + T_5 (`走走 -> 2-5`, `看看 -> 4-5`), adverbial `慢慢` stays `4-4`
        self.assertEqual(_zh_tones("西湖边走走"), ["T_1", "T_2", "T_1", "T_2", "T_5"])
        self.assertEqual(_zh_tones("去看看"), ["T_4", "T_4", "T_5"])
        self.assertEqual(_zh_tones("慢慢走"), ["T_4", "T_4", "T_3"])
        # Kinship `姐姐` -> `3-5` (half-third without rising T_2 sandhi!)
        self.assertEqual(_zh_tones("姐姐"), ["T_3", "T_5"])

    def test_mandarin_foot_aware_third_tone_sandhi(self) -> None:
        # Block false cross-foot sandhi on completed >=2-char Non-T3+T3 words:
        # `[上海 4-3] | [晚上 3-5]` -> `4-3-3-5` (NEVER `上孩 4-2`!)
        self.assertEqual(_zh_tones("上海晚上"), ["T_4", "T_3", "T_3", "T_5"])
        # `[流水 2-3] | [比 3]` -> `2-3-3` (NEVER `流谁 2-2`!)
        self.assertEqual(_zh_tones("小桥流水比西湖"), ["T_3", "T_2", "T_2", "T_3", "T_3", "T_1", "T_2"])
        # `[向你 4-3] | [打听 3-5]` -> `4-3-3-5` (NEVER `向泥 4-2`!)
        self.assertEqual(_zh_tones("我想向你打听"), ["T_2", "T_3", "T_4", "T_3", "T_3", "T_5"])
        # `[还有 2-3] | [哪些 3-1]` -> `2-3-3-1` (NEVER `孩油 2-2`!)
        self.assertEqual(_zh_tones("还有哪些"), ["T_2", "T_3", "T_3", "T_1"])

        # Within-word & monosyllabic proclitic sandhi MUST still apply (`你好 -> 2-3`, `我很好 -> 3-2-3`, `也很有 -> 3-2-3`)
        self.assertEqual(_zh_tones("你好"), ["T_2", "T_3"])
        self.assertEqual(_zh_tones("我很好"), ["T_3", "T_2", "T_3"])
        self.assertEqual(_zh_tones("也很有味道"), ["T_3", "T_2", "T_3", "T_4", "T_5"])

    def test_mandarin_polyphones_de_dei_pian_hang(self) -> None:
        # Adverbial `地 -> de5` (`I_d F_e T_5`, NOT `di4`!)
        self.assertEqual(_zh_triples("慢悠悠地感受")[3], ("I_d", "F_e", "T_5"))
        self.assertEqual(_zh_triples("坚定地前进")[2], ("I_d", "F_e", "T_5"))
        # Noun `地方` keeps `I_d F_i T_4` + `T_5`
        self.assertEqual(_zh_triples("地方"), [("I_d", "F_i", "T_4"), ("I_f", "F_ang", "T_5")])
        # Modal `得 -> děi` (`I_d F_ei T_3`) vs compound `觉得 -> de5`
        self.assertEqual(_zh_triples("不仅得听懂")[2], ("I_d", "F_ei", "T_3"))
        self.assertEqual(_zh_triples("觉得")[1], ("I_d", "F_e", "T_5"))
        # `照片` -> `pian4` (`T_4`), `一行代码` -> `hang2` (`I_h F_ang T_2`)
        self.assertEqual(_zh_triples("拍几张照片")[4], ("I_p", "F_ian", "T_4"))
        self.assertEqual(_zh_triples("一行代码")[1], ("I_h", "F_ang", "T_2"))

    def test_v7_segmental_preserves_mandarin_lexical_word_boundaries(self) -> None:
        # `[上海] [晚上]` -> `上` has wb=2 (phrase onset), `海` has wb=0 (intra-word), `晚` (`I_w`) has wb=1 (word onset), `上` has wb=0!
        seg_ids, tone_mods, wb_flags = G2P.text_to_segmental_phonemes("上海晚上。")
        toks = [G2P.ID2TOK[i] for i in seg_ids]
        init_wbs = [(tk, wb) for tk, wb in zip(toks, wb_flags) if tk.startswith("I_")]
        self.assertEqual(init_wbs, [("I_sh", 2), ("I_h", 0), ("I_w", 1), ("I_sh", 0)])

    def test_closemic_soft_knee_crest_limiter_and_short_clip_loudness_parity(self) -> None:
        from py_duplex.tts_synth import AssistantSynth

        sr = 24000
        t_long = np.arange(sr * 3, dtype=np.float32) / sr
        wav_long = 0.08 * np.sin(2.0 * np.pi * 220.0 * t_long)
        # Inject an artificial +14 dB (5x amplitude) syllable stress burst at 2.6s-2.85s ("啦！")
        wav_long[int(2.6 * sr) : int(2.85 * sr)] *= 5.0
        cond_long = AssistantSynth._closemic_hp_and_norm(wav_long, target_rms=0.088)

        fr_l = np.sqrt(np.mean(cond_long.reshape(-1, 240) ** 2, axis=1) + 1e-12)
        med_l = float(np.median(fr_l))
        max_l = float(np.max(fr_l))
        crest_db = 20.0 * np.log10(max_l / max(1e-6, med_l))
        self.assertLessEqual(crest_db, 6.4, f"Expected <= 6.4 dB syllable crest after soft-knee guard, got {crest_db:.2f} dB")

        # Short 0.45s interjection ("Hello!") must match the median voiced loudness of the 3s sentence within 1.2 dB
        t_short = np.arange(int(sr * 0.45), dtype=np.float32) / sr
        wav_short = 0.08 * np.sin(2.0 * np.pi * 260.0 * t_short)
        cond_short = AssistantSynth._closemic_hp_and_norm(wav_short, target_rms=0.088)
        med_s = float(np.median(np.sqrt(np.mean(cond_short.reshape(-1, 240) ** 2, axis=1) + 1e-12)))
        diff_db = abs(20.0 * np.log10(med_s / max(1e-6, med_l)))
        self.assertLessEqual(diff_db, 1.2, f"Short vs long clip loudness mismatch: {diff_db:.2f} dB")

    def test_melflow_and_vocos_v31_stress_guards_forward(self) -> None:
        import torch
        from all_rwkv.talker.pure_rwkv_melflow import PureMelFlowConfig, Rwkv7MelFlowTTS
        from all_rwkv.talker.pure_rwkv_vocos import PureVocosConfig, Rwkv7VocosVocoder

        torch.manual_seed(42)
        for use_v7 in (False, True):
            cfg_m = PureMelFlowConfig(
                version=(7 if use_v7 else 6),
                enc_dim=64,
                enc_layers=1,
                dur_dim=64,
                dur_layers=1,
                pe_dim=64,
                pe_layers=1,
                prior_ref_dim=64,
                prior_ref_layers=1,
                flow_dim=64,
                flow_layers=2,
                head_size=64,
                use_segmental_g2p=use_v7,
                use_pitch_energy=use_v7,
                use_frame_prior_refiner=use_v7,
                use_2d_freq_conv=use_v7,
                gaussian_source_cfg=False,
            )
            m = Rwkv7MelFlowTTS(cfg_m).eval()
            ec = torch.randn(1024)
            with torch.no_grad():
                mel = m.synthesize_mel(
                    "嗨！我是三月七，陪你出发啦！ Welcome to the grand stage!",
                    ec,
                    n_steps=2,
                )
            self.assertEqual(mel.shape[0], 1)
            self.assertEqual(mel.shape[1], 100)
            self.assertGreater(mel.shape[2], 30)
            self.assertTrue(torch.isfinite(mel).all())

        cfg_v = PureVocosConfig(dim=64, n_layers=1, head_size=64, f0_dim=64, f0_layers=1, phase_mode="hift_nsf_v31")
        v = Rwkv7VocosVocoder(cfg_v).eval()
        with torch.no_grad():
            f0_hz, _, _ = v.predict_f0_uv(mel[:, :, :40], use_cuda_kernel=False)
            wav = v(mel[:, :, :40], use_cuda_kernel=False)
        self.assertEqual(f0_hz.shape, (1, 40))
        self.assertTrue(torch.isfinite(wav).all())


if __name__ == "__main__":
    unittest.main()
