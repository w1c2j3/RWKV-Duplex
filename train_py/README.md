# All-RWKV7 Full-Duplex Server Training Suite (`4× RTX 4090` + `/dev/shm` Zero-Disk Vault)

This directory (`train_py/`) replaces the single-GPU `B=1` C++ trainer with a **4× RTX 4090 Distributed PyTorch + FLA (`chunk_rwkv7`) Stateful TBPTT Training Stack** that achieves true **All-RWKV7 Speech-to-Speech Full-Duplex** while writing **0 bytes of plaintext data or model checkpoints to server disks**.

```
User Mic (16kHz, 80ms)
   │
   ▼
[SenseVoice-Small Causal 12.5Hz Encoder (~200M, Frozen)]  ──► 512-dim noise/code-switch robust semantic features
   │
   ▼
[AudioAdapter MLP + Unfolded blocks.0.ln0 (1:1 RMS)]      ──► Fused with prev_text_token (15% anti-deafening dropout)
   │
   ▼
[RWKV-7 2.9B Duplex Thinker (chunk_rwkv7 + LoRA/MiSS)]    ──► Autonomous <|agent_bos|> / punctuated text / <|agent_eos|>
   │                                                          + real post-ln_out 2560-dim hidden state
   ▼
[RWKV-7 0.4B Native Talker + 4L SwiGLU Depth Head]        ──► 8×2048 Mimi 12.5Hz RVQ codes -> Mimi 24kHz PCM
```

---

## 1. Server Environment Setup (`4× RTX 4090`, Ubuntu / CUDA 12.x)

```bash
python3 -m venv .venv_train && source .venv_train/bin/activate
pip install -U pip setuptools wheel
pip install -e ./train_py

# 5-second numerical parity & C++ .pth contract self-test (run once before training):
python3 -m train_py.export.verify_parity_and_gates
```

---

## 2. Local RSA-4096 Key Generation (Run Locally Once)

Keep `private.pem` **strictly on your local workstation** (`chmod 600`). Copy **only** `public.pem` to the `4× RTX 4090` server:

```bash
python3 scripts/duplex_vault.py keygen --out-dir ~/.rwkv_vault
scp ~/.rwkv_vault/public.pem user@4x4090-server:/data/rwkv_vault/public.pem
```

---

## 3. 4-GPU `/dev/shm` Zero-Disk Feature Packing (`SenseVoice-Small 12.5Hz` + `Mimi 8-RVQ`)

Unpack raw audio temporarily inside `/dev/shm/raw_audio` (`chmod 0700`), extract features across all 4×4090 GPUs directly into AES-256-GCM + RSA-4096-OAEP `.duplex.enc` (`RWKVDPE1`) shards, and wipe `/dev/shm/raw_audio`:

```bash
# On 4x4090 server (uses ONLY public.pem; 0 plaintext shards ever hit SSD):
torchrun --nproc_per_node=4 -m train_py.data.pack_sensevoice_mimi_shm \
    --manifest /dev/shm/raw_audio/s1_asr.jsonl \
    --out-dir /data/rwkv_vault/shards_s1 \
    --pubkey /data/rwkv_vault/public.pem \
    --mode s1_asr

torchrun --nproc_per_node=4 -m train_py.data.pack_sensevoice_mimi_shm \
    --manifest /dev/shm/raw_audio/s1_5_speechqa.jsonl \
    --out-dir /data/rwkv_vault/shards_s1_5 \
    --pubkey /data/rwkv_vault/public.pem \
    --mode s1_5_qa

torchrun --nproc_per_node=4 -m train_py.data.pack_sensevoice_mimi_shm \
    --manifest /dev/shm/raw_audio/s2_multiturn_duplex.jsonl \
    --out-dir /data/rwkv_vault/shards_s2 \
    --pubkey /data/rwkv_vault/public.pem \
    --mode s2_duplex \
    --mimi-model /data/models/kyutai-mimi
```

Also export the causal SenseVoice-Small 512-dim Safetensors weights once so local C++ `duplex_s2s_cli` (`SenseVoicePerceptionEncoder` in CUDA/cuBLAS) runs pure C++/CUDA 12.5 Hz perception with zero Python/ONNX dependency:

```bash
python3 -c "from train_py.models.sensevoice_encoder import export_sensevoice_encoder_safetensors; export_sensevoice_encoder_safetensors('/data/models/sensevoice_enc_12p5hz')"
```

---

## 4. Launch 4×4090 Zero-Disk Curriculum Over SSH (Keys Stay in Kernel `memfd`)

From your **local workstation**, `scripts/duplex_vault.py run-ssh` unwraps shard/checkpoint headers locally with `private.pem` and streams the `DKR1` keyring into `train_py.launch_4x4090_vault`, which locks it into an anonymous Linux kernel `memfd` (`PR_SET_DUMPABLE=0`) shared across all 4 GPUs:

### Stage 1 — SenseVoice -> RWKV-7 2.9B Streaming ASR Alignment (Gate: `speech_loss <= 0.90`, `delta_zero >= 1.20 nats`)
```bash
python3 scripts/duplex_vault.py run-ssh \
    --privkey ~/.rwkv_vault/private.pem \
    --host user@4x4090-server \
    --remote-shards "/data/rwkv_vault/shards_s1/*.duplex.enc" \
    -- python3 -m train_py.launch_4x4090_vault \
        --nproc 4 \
        --stage-src "/data/rwkv_vault/shards_s1/*.duplex.enc" \
        --stage-to-shm /dev/shm/rwkv_s1 --ephemeral-shm \
        --module train_py.train_thinker -- \
        --stage s1 \
        --base-pth /data/models/rwkv7-g1m-2.9b-20261130-ctx65536.pth \
        --train-shards "/dev/shm/rwkv_s1/*.duplex.enc" \
        --pubkey /data/rwkv_vault/public.pem \
        --out-dir /data/rwkv_vault/ckpts_s1 \
        --epochs 4 --batch-size 8 --tbptt-win 256
```

### Stage 1.5 — Spoken QA & Anti-Deafening Alignment (Gate: `delta_zero >= 1.50 nats`, `delta_shuffle >= 1.20 nats`)
```bash
python3 scripts/duplex_vault.py run-ssh \
    --privkey ~/.rwkv_vault/private.pem \
    --host user@4x4090-server \
    --remote-shards "/data/rwkv_vault/shards_s1_5/*.duplex.enc,/data/rwkv_vault/ckpts_s1/thinker_s1_best.pth.enc" \
    -- python3 -m train_py.launch_4x4090_vault \
        --nproc 4 \
        --stage-src "/data/rwkv_vault/shards_s1_5/*.duplex.enc" \
        --stage-to-shm /dev/shm/rwkv_s1_5 --ephemeral-shm \
        --module train_py.train_thinker -- \
        --stage s1_5 \
        --base-pth /data/models/rwkv7-g1m-2.9b-20261130-ctx65536.pth \
        --resume-enc /data/rwkv_vault/ckpts_s1/thinker_s1_best.pth.enc \
        --train-shards "/dev/shm/rwkv_s1_5/*.duplex.enc" \
        --pubkey /data/rwkv_vault/public.pem \
        --out-dir /data/rwkv_vault/ckpts_s1_5 \
        --epochs 5 --batch-size 8 --tbptt-win 256
```

### Stage 2 — Stateful Multi-Turn Full-Duplex (Hesitation + Backchannel + Barge-In, Gate: `BOS/EOS >= 88%`, `false_speak <= 2.5%`)
```bash
python3 scripts/duplex_vault.py run-ssh \
    --privkey ~/.rwkv_vault/private.pem \
    --host user@4x4090-server \
    --remote-shards "/data/rwkv_vault/shards_s2/*.duplex.enc,/data/rwkv_vault/ckpts_s1_5/thinker_s1_5_best.pth.enc" \
    -- python3 -m train_py.launch_4x4090_vault \
        --nproc 4 \
        --stage-src "/data/rwkv_vault/shards_s2/*.duplex.enc" \
        --stage-to-shm /dev/shm/rwkv_s2 --ephemeral-shm \
        --module train_py.train_thinker -- \
        --stage s2 \
        --base-pth /data/models/rwkv7-g1m-2.9b-20261130-ctx65536.pth \
        --resume-enc /data/rwkv_vault/ckpts_s1_5/thinker_s1_5_best.pth.enc \
        --train-shards "/dev/shm/rwkv_s2/*.duplex.enc" \
        --pubkey /data/rwkv_vault/public.pem \
        --out-dir /data/rwkv_vault/ckpts_s2 \
        --epochs 6 --batch-size 8 --tbptt-win 256
```

### Stage 3A & 3B — Extract Real Thinker Hidden States + Full-Param RWKV-7 0.4B Talker & 4L SwiGLU Depth Head
```bash
# 3.1 Annotate encrypted Stage-2 shards with real Stage-2 Thinker post-ln_out [T, 2560] hidden states in RAM:
python3 scripts/duplex_vault.py run-ssh \
    --privkey ~/.rwkv_vault/private.pem \
    --host user@4x4090-server \
    --remote-shards "/data/rwkv_vault/shards_s2/*.duplex.enc,/data/rwkv_vault/ckpts_s2/thinker_s2_best.pth.enc" \
    -- python3 -m train_py.launch_4x4090_vault \
        --nproc 4 \
        --module train_py.extract_thinker_hidden -- \
        --base-pth /data/models/rwkv7-g1m-2.9b-20261130-ctx65536.pth \
        --thinker-enc /data/rwkv_vault/ckpts_s2/thinker_s2_best.pth.enc \
        --in-shards "/data/rwkv_vault/shards_s2/*.duplex.enc" \
        --out-dir /data/rwkv_vault/shards_s3_hid \
        --pubkey /data/rwkv_vault/public.pem

# 3.2 Stage 3A (Acoustic Pre-Alignment) -> Stage 3B (Thinker-Conditioned + 15% Scheduled Sampling):
python3 scripts/duplex_vault.py run-ssh \
    --privkey ~/.rwkv_vault/private.pem \
    --host user@4x4090-server \
    --remote-shards "/data/rwkv_vault/shards_s3_hid/*.duplex.enc" \
    -- python3 -m train_py.launch_4x4090_vault \
        --nproc 4 \
        --stage-src "/data/rwkv_vault/shards_s3_hid/*.duplex.enc" \
        --stage-to-shm /dev/shm/rwkv_s3 --ephemeral-shm \
        --module train_py.train_talker -- \
        --stage s3b \
        --talker-base-pth /data/models/rwkv7-g1d-0.4b-20260210-ctx8192.pth \
        --train-shards "/dev/shm/rwkv_s3/*.duplex.enc" \
        --pubkey /data/rwkv_vault/public.pem \
        --out-dir /data/rwkv_vault/ckpts_s3b \
        --epochs 10 --batch-size 8 --tbptt-win 256
```

---

## 5. Local Decryption, Offline LoRA Merge & C++ `duplex_s2s_cli` Deployment

Download `thinker_s2_best.pth.enc`, `talker_s3b_best.pth.enc`, and `sensevoice_enc_12p5hz/` back to your local machine, decrypt & merge into standard C++ `.pth` files, and launch pure All-RWKV7 full-duplex:

```bash
python3 -m train_py.export.export_to_cpp_pth \
    --mode thinker \
    --enc-ckpt models/checkpoints_enc/thinker_s2_best.pth.enc \
    --privkey ~/.rwkv_vault/private.pem \
    --base-pth models/rwkv7-g1m-2.9b-20261130-ctx65536.pth \
    --out-base-pth models/rwkv7-2.9b-duplex-s2-merged.pth \
    --out-companion-pth models/checkpoints/thinker_s2_sensevoice_overlay.pth

python3 -m train_py.export.export_to_cpp_pth \
    --mode talker \
    --enc-ckpt models/checkpoints_enc/talker_s3b_best.pth.enc \
    --privkey ~/.rwkv_vault/private.pem \
    --base-pth models/rwkv7-g1d-0.4b-20260210-ctx8192.pth \
    --out-base-pth models/rwkv7-0.4b-talker-s3b-merged.pth \
    --out-companion-pth models/checkpoints/talker_s3b_depth.pth

# Pure All-RWKV7 C++ Full-Duplex Inference (SenseVoice-Encoder 12.5Hz -> 2.9B Thinker -> 0.4B Talker -> Mimi 24kHz):
./build/duplex_s2s_cli \
    --sensevoice-enc models/sensevoice_enc_12p5hz \
    --mimi models/mimi/kyutai-mimi \
    --thinker models/rwkv7-2.9b-duplex-s2-merged.pth \
    --thinker-ckpt models/checkpoints/thinker_s2_sensevoice_overlay.pth \
    --talker models/rwkv7-0.4b-talker-s3b-merged.pth \
    --talker-ckpt models/checkpoints/talker_s3b_depth.pth \
    --stream-stdio
```
