"""Local unit tests for Phase 2 L2 training pipeline (zero Colab CU spent on bugs)."""

from __future__ import annotations

import random

import numpy as np

from rwkv_duplex.protocol.timeslice import CONTROL_TOKEN_TO_ID, ControlToken, ControlTokenId
from rwkv_duplex.training.prepare_smoothconv import (
    SimpleByteTrieTokenizer,
    build_timeslice_windows_from_dialogue,
    parse_smoothconv_json,
)
from rwkv_duplex.training.rwkv7_convert import blinkdl_key_to_fla, fla_key_to_blinkdl


def test_control_token_ids_inside_native_65536_vocab() -> None:
    ids = list(CONTROL_TOKEN_TO_ID.values())
    assert len(set(ids)) == 7
    assert ControlTokenId.EOT == 0
    for cid in ids:
        assert 0 <= cid < 65536
    # 65530..65535 are strictly outside rwkv_vocab_v20230424 (1..65529)
    for tok in (
        ControlToken.AUDIO_START,
        ControlToken.AUDIO_END,
        ControlToken.INCOMPLETE,
        ControlToken.IGNORE,
        ControlToken.RESPONSE,
        ControlToken.INTERRUPTED,
    ):
        assert 65530 <= CONTROL_TOKEN_TO_ID[tok] <= 65535


def test_blinkdl_fla_key_mapping_bijective() -> None:
    sample_keys = [
        "emb.weight",
        "ln_out.weight",
        "ln_out.bias",
        "head.weight",
        "blocks.0.ln0.weight",
        "blocks.0.ln0.bias",
        "blocks.0.ln1.weight",
        "blocks.0.ln2.bias",
        "blocks.0.att.x_r",
        "blocks.0.att.w0",
        "blocks.0.att.w1",
        "blocks.0.att.w2",
        "blocks.1.att.v0",
        "blocks.1.att.v1",
        "blocks.1.att.v2",
        "blocks.1.att.a0",
        "blocks.1.att.a1",
        "blocks.1.att.g1",
        "blocks.1.att.g2",
        "blocks.1.att.k_k",
        "blocks.1.att.k_a",
        "blocks.1.att.r_k",
        "blocks.1.att.receptance.weight",
        "blocks.1.att.key.weight",
        "blocks.1.att.value.weight",
        "blocks.1.att.output.weight",
        "blocks.1.att.ln_x.weight",
        "blocks.1.ffn.x_k",
        "blocks.1.ffn.key.weight",
        "blocks.1.ffn.value.weight",
    ]
    for k in sample_keys:
        fla_k, t1 = blinkdl_key_to_fla(k)
        assert fla_k != ""
        back_k, t2 = fla_key_to_blinkdl(fla_k)
        assert back_k == k
        assert t1 == t2


def test_smoothconv_json_to_360ms_timeslice_windows() -> None:
    sample_json = {
        "instances": [
            {
                "channelIndex": 0,
                "start": 0.4,
                "end": 1.8,
                "attributes": {"turn": "complete"},
                "text": "好上一课我们讲到了电压",
            },
            {
                "channelIndex": 1,
                "start": 1.9,
                "end": 3.6,
                "attributes": {"turn": "complete"},
                "text": "对的老师我记得这部分内容",
            },
            {
                "channelIndex": 0,
                "start": 2.4,
                "end": 2.7,
                "attributes": {"turn": "backchannel"},
                "text": "嗯",
            },
            {
                "channelIndex": 0,
                "start": 2.9,
                "end": 4.2,
                "attributes": {"turn": "complete"},
                "text": "等一下这里有个问题",
            },
        ]
    }
    spans = parse_smoothconv_json(sample_json)
    assert len(spans) == 4

    # 6.48 seconds @ 16.67Hz = 108 raw frames = 18 slices of 360ms
    fake_feats = np.random.randn(108, 512).astype(np.float16)
    encode_fn = lambda s: [100 + (ord(c) % 500) for c in s]

    wins = build_timeslice_windows_from_dialogue(
        fake_feats,
        spans,
        user_channel=0,
        assistant_channel=1,
        encode_fn=encode_fn,
        source_id="test_clip",
        max_seq_len=512,
        rng=random.Random(1),
    )
    assert len(wins) >= 1
    w = wins[0]
    # Audio placeholder slots (-1) must equal N_slices * 3 exactly!
    assert int((w.token_ids == -1).sum()) == w.audio_feats.shape[0] * 3
    assert w.audio_feats.shape[1:] == (6, 512)
    # Must contain RESPONSE, IGNORE (backchannel/silence), and INTERRUPTED!
    tok_set = set(w.token_ids.tolist())
    assert int(ControlTokenId.RESPONSE) in tok_set
    assert int(ControlTokenId.IGNORE) in tok_set
    assert int(ControlTokenId.INTERRUPTED) in tok_set
    assert int(ControlTokenId.AUDIO_START) in tok_set
    assert int(ControlTokenId.AUDIO_END) in tok_set


def test_pure_python_byte_trie_tokenizer_matches_rwkv_vocab() -> None:
    from rwkv_duplex.config import resolve_vocab_path

    vocab_path = resolve_vocab_path()
    tok = SimpleByteTrieTokenizer(str(vocab_path))
    text = "你好，测试全双工RWKV-7语音模型！"
    ids = tok.encode(text)
    assert len(ids) > 0
    assert tok.decode(ids) == text
