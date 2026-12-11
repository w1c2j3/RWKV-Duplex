#!/usr/bin/env bash
set -euo pipefail

cd /home/chase/GitHub/RWKV-SpeechChat

echo "[Stage-A] Packing 12,146 real Mandarin timelines (9,000 S1 + 2,025 S1.5 + 866 S2 + val) into ZT_V3 RWKVDPE2 shards..."
PYTHONPATH=. .venv-export/bin/python scripts/pack_max_real_zt_v3.py \
  --extra-ramc 3000 \
  --extra-aishell 3000 \
  --out-dir models/zt_morphed_v3/real_shards

echo "[Stage-B] Uploading all verified ZT_V3 RWKVDPE2 shards to rwkv-125:/dev/shm/rwkv_zt_vault (RAM tmpfs, 0700) via mi250-1..."
PYTHONPATH=. python3 scripts/upload_zt_shards.py \
  --local-dir models/zt_morphed_v3/real_shards \
  --host rwkv-125 \
  --remote-dir /dev/shm/rwkv_zt_vault \
  --jump mi250-1 \
  --workers 4 \
  --chunk-mb 8

echo "[Stage-B DONE] All ZT_V3 RWKVDPE2 shards verified in rwkv-125:/dev/shm/rwkv_zt_vault!"
