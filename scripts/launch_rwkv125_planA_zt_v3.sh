#!/usr/bin/env bash
set -euo pipefail

cd /home/chase/GitHub/RWKV-SpeechChat

echo "[Plan-A ZT_V3] Launching Strict Zero-Trust Vault v3 4x RTX 4090 Training on rwkv-125..."
echo "  - Zero code on server disk (F_SEAL_WRITE sealed-memfd Zygote)"
echo "  - Pre/Post-Zygote SFTP + st_ctime_ns sandwich attestation"
echo "  - PR_SET_DUMPABLE=0 + RLIMIT_CORE=0 (root-owned /proc/<pid>)"
echo "  - 4-space Zero-Trust morphed RWKV-7 2.9B (147,456 Dirichlet vocab, GL(512) audio)"
echo "  - Local Ephemeral Key Oracle (0 master DEKs on server)"

PYTHONPATH=. .venv-export/bin/python -m train_py.crypto.pack_local_zerotrust run-ssh-oracle \
  --host rwkv-125 \
  --privkey /home/chase/.duplex_keys/private.pem \
  --env-lock /home/chase/.duplex_keys/remote_env_lock.json \
  --remote-python /home/rwkv/.venv-vc/bin/python \
  --remote-enc-paths "/dev/shm/rwkv_zt_vault,/home/rwkv/.zt_vault/bases,/home/rwkv/.zt_vault/ckpts" \
  --entry-module train_py.run_4stage_curriculum_vault \
  --nproc 4 \
  -- \
  --start-stage s1 \
  --end-stage s2 \
  --nproc 4 \
  --vault-dir /dev/shm/rwkv_zt_vault \
  --ckpt-dir /home/rwkv/.zt_vault/ckpts \
  --pubkey /home/rwkv/.zt_vault/public.pem \
  --thinker-base /home/rwkv/.zt_vault/bases/thinker_2.9b_zt.pth.enc \
  --batch-size-thinker 6 \
  --tbptt-win 256 \
  --s1-epochs 6 \
  --s15-epochs 8 \
  --s2-epochs 10
