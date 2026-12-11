"""DEPRECATED SERVER-SIDE MIGRATOR (DISABLED UNDER STRICT ZERO-TRUST POLICY).

Sending `zero_trust_morph.key` or `DKR1` master DEK bundles to a remote GPU server violates the
Strict Zero-Trust invariant ("private.pem and zero_trust_morph.key NEVER leave the local workstation").

Use `python3 -m train_py.crypto.pack_local_zerotrust` EXCLUSIVELY on your local workstation:
  1. `pack_local_zerotrust.py pack-local`       -> produces `RWKVDPE2` `.dpe2.duplex.enc` shards locally.
  2. `pack_local_zerotrust.py morph-model-local` -> produces `RWKVPWE2` `.pth.enc` morphed base models locally.
  3. `pack_local_zerotrust.py run-ssh-oracle`   -> streams 44B per-record HKDF subkeys live over SSH stdio.
"""

from __future__ import annotations

import sys


def main() -> None:
    raise RuntimeError(
        "SECURITY POLICY BLOCK: Remote in-server morphing (`upgrade_shm_to_zerotrust.py`) is permanently disabled "
        "because piping `zero_trust_morph.key` into remote server RAM exposes the algebraic morph secret to host root. "
        "Run `python3 -m train_py.crypto.pack_local_zerotrust {pack-local, morph-model-local}` on your LOCAL workstation."
    )


if __name__ == "__main__":
    try:
        main()
    except RuntimeError as exc:
        print(str(exc), file=sys.stderr)
        sys.exit(1)
