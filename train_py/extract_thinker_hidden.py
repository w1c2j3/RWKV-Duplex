"""4x RTX 4090 Strict Zero-Trust Stage-2 Thinker `post-ln_out` Hidden-State Annotator (`RWKVDPE2`-Only).

Streams `RWKVDPE2` `.duplex.enc` conversations through the frozen Stage-2 `RWKV7DuplexThinker` in RAM,
attaches morphed-gauge `thinker_hidden_fp16 [T, 2560]` (`FLAG_HAS_THINKER_HIDDEN`), and writes `RWKVDPE2`
shards verified with live SPKI public-key pinning (`0` master shard keys in server RAM, `0` pickle usage).
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import numpy as np
import torch

from train_py.crypto.rwkvdpe2_vault import (
    DirectEncryptedShardWriterV2,
    EphemeralOracleClient,
    RandomAccessShardReaderV2,
)
from train_py.data.vault_io import (
    FLAG_HAS_THINKER_HIDDEN,
    harden_process_memory,
    load_encrypted_safe_checkpoint,
    pubkey_spki_sha256,
)
from train_py.data.zero_disk_dataset import resolve_shard_paths
from train_py.models.rwkv7_fla import RWKV7Backbone
from train_py.models.thinker_duplex import RWKV7DuplexThinker


def main() -> None:
    parser = argparse.ArgumentParser(description="Attach real Stage-2 Thinker post-ln_out hidden states in RAM")
    parser.add_argument("--base-pth", required=True, help="RWKVPWE2-encrypted morphed RWKV-7 2.9B .pth.enc")
    parser.add_argument("--thinker-enc", required=True, help="Trained Stage-2 thinker_s2_best.pth.enc (RWKVPWE2)")
    parser.add_argument("--in-shards", required=True, help="Input RWKVDPE2 .duplex.enc shards with Mimi codes")
    parser.add_argument("--out-dir", required=True, help="Output directory for annotated RWKVDPE2 shards")
    parser.add_argument("--pubkey", required=True, help="RSA-4096 public.pem")
    parser.add_argument("--oracle-fd", type=int, required=True)
    parser.add_argument("--chunk-win", type=int, default=512)
    args = parser.parse_args()

    harden_process_memory()
    rank = int(os.environ.get("LOCAL_RANK", os.environ.get("RANK", "0")))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    device = torch.device(f"cuda:{rank}" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.set_device(device)

    oracle_client = EphemeralOracleClient(args.oracle_fd)
    pinned_fp = oracle_client.get_pinned_pubkey_sha256()
    actual_fp = pubkey_spki_sha256(args.pubkey)
    if actual_fp.lower() != pinned_fp.lower():
        raise RuntimeError(
            f"SECURITY ALERT: Server public.pem SPKI SHA-256 ({actual_fp}) != LocalKeyOracle pin ({pinned_fp})!"
        )

    ckpt_tensors, ckpt_meta = load_encrypted_safe_checkpoint(
        args.thinker_enc,
        expected_role_tag="thinker:s2",
        oracle_client=oracle_client,
    )

    backbone = RWKV7Backbone.from_blinkdl_pth(
        args.base_pth,
        peft_mode=str(ckpt_meta.get("peft_mode", "lora")),
        peft_rank=int(ckpt_meta.get("peft_rank", 64)),
        peft_alpha=float(ckpt_meta.get("peft_alpha", 128.0)),
        train_control_tokens_only=True,
        gradient_checkpointing=False,
        dtype=torch.bfloat16,
        map_location="cpu",
        oracle_client=oracle_client,
        expected_role_tag="base_model:thinker",
        allow_local_plain_pth=False,
    )
    thinker = RWKV7DuplexThinker(
        backbone=backbone,
        audio_feat_dim=int(ckpt_meta.get("audio_feat_dim", 512)),
        adapter_hidden_dim=int(ckpt_meta.get("adapter_hidden_dim", 2048)),
    )
    thinker.load_state_dict(ckpt_tensors, strict=False)
    thinker.to(device).eval()

    shard_paths = resolve_shard_paths(args.in_shards)[rank::world_size]
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    os.chmod(out_dir, 0o700)

    with torch.no_grad():
        for sp in shard_paths:
            reader = RandomAccessShardReaderV2(sp, oracle_client=oracle_client)
            n_rec = len(reader)
            for chunk_s in range(0, n_rec, 32):
                reqs = [
                    (reader.key_digest, reader.shard_uuid, i)
                    for i in range(chunk_s, min(n_rec, chunk_s + 32))
                ]
                for idx_i, (rk, rn) in zip(
                    range(chunk_s, min(n_rec, chunk_s + 32)),
                    oracle_client.fetch_record_keys(reqs),
                ):
                    reader.store_prefetched_key(idx_i, rk, rn)

            out_path = out_dir / sp.name.replace(".duplex.enc", ".th_hid.duplex.enc")
            with DirectEncryptedShardWriterV2(
                out_path,
                pubkey_pem=args.pubkey,
                audio_feat_dim=reader.audio_feat_dim,
                mimi_num_codebooks=reader.mimi_num_codebooks,
                oracle_client=oracle_client,
                expected_pubkey_sha256=pinned_fp,
            ) as writer:
                for idx in range(n_rec):
                    rec = reader.read_record(idx)
                    assert rec.audio_feat_fp16 is not None
                    T = rec.num_frames
                    state = None
                    hid_chunks = []
                    for start in range(0, T, args.chunk_win):
                        end = min(T, start + args.chunk_win)
                        a_t = (
                            torch.from_numpy(rec.audio_feat_fp16[start:end])
                            .unsqueeze(0)
                            .to(device=device, dtype=torch.bfloat16)
                        )
                        p_t = (
                            torch.from_numpy(rec.prev_text_tokens[start:end])
                            .unsqueeze(0)
                            .to(device=device, dtype=torch.long)
                        )
                        _, post_ln, state, _ = thinker(a_t, p_t, state=state, apply_text_dropout=False)
                        hid_chunks.append(post_ln[0].to(torch.float16).cpu().numpy())

                    rec.thinker_hidden_fp16 = np.concatenate(hid_chunks, axis=0)
                    rec.flags |= FLAG_HAS_THINKER_HIDDEN
                    writer.write_record(rec)
            reader.close()
            print(f"[extract_thinker_hidden rank={rank}] Annotated {sp.name} -> {out_path.name}", flush=True)

    oracle_client.close()


if __name__ == "__main__":
    main()
