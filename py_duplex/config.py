"""Unified configuration and profile resolver for RWKV-Duplex v4.2 (1.5B W8A16 & 2.9B FP16)."""
from __future__ import annotations

import shlex
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

ROOT = Path(__file__).resolve().parents[1]
WEB_DIR = ROOT / "web"
BUNDLE_DIR = ROOT / "models/mobile_bundle"
DEFAULT_MODELS_DIR = ROOT / "models"


def _is_disabled_flag(val: Optional[str]) -> bool:
    return isinstance(val, str) and val.strip().lower() in {"", "none", "null", "off"}


@dataclass
class DuplexConfig:
    """Single canonical configuration object driving Web Server, Mobile API, and Offline Demo."""

    profile: str = "auto"  # "auto" | "1.5b-w8a16" | "2.9b-fp16"
    gpu_id: int = 0
    ssh_host: Optional[str] = None
    models_dir: Path = field(default_factory=lambda: DEFAULT_MODELS_DIR)

    # Native C++/HIP/CUDA engine overrides (None -> resolved automatically by profile)
    cli_bin: Optional[str] = None
    model: Optional[str] = None
    vocab: Optional[str] = None
    sensevoice: Optional[str] = None
    ctrl_adapter: Optional[str] = None
    ctrl_miss: Optional[str] = None
    content_proj: Optional[str] = None
    content_miss: Optional[str] = None
    sys_prompt_file: Optional[str] = None

    # Engine runtime flags
    sv_left_ctx: int = 24
    lookahead_lfr: int = 0
    cmix_sparse: str = "off"
    wkv16: bool = False
    gpu_embedding: bool = False
    no_sv_tp: bool = False

    # TTS & Voice settings
    voice: str = "march7th"
    tts_backend: str = "qwen"  # "qwen" | "zipvoice"
    tts_size: str = "0.6B"
    tts_model: Optional[str] = None
    tts_max_seq_len: int = 256
    tts_chunk_size: int = 4  # 4 codec frames (~333ms)

    # Server & Networking
    host: str = "127.0.0.1"
    port: int = 8765
    token: str = ""
    search: bool = False

    def resolved_profile(self) -> str:
        p = (self.profile or "auto").strip().lower()
        if p in {"1.5b", "1.5b-w8a16", "puff", "puff-1.5b"}:
            return "1.5b-w8a16"
        if p in {"2.9b", "2.9b-fp16", "baseline"}:
            return "2.9b-fp16"
        # Auto-detect: prefer 1.5B W8A16 when explicitly targeted, on mi250-1, or when local puff_1p5b exists
        if self.model and ("1.5b" in self.model.lower() or self.model.lower().endswith(".rwkvq")):
            return "1.5b-w8a16"
        if (self.models_dir / "puff_1p5b/rwkv7-g1n-1.5b-puff-v2-audio-w8a16.rwkvq").is_file():
            return "1.5b-w8a16"
        if self.ssh_host and not self.model:
            return "1.5b-w8a16"
        return "2.9b-fp16"


def _profile_defaults(cfg: DuplexConfig) -> Dict[str, str]:
    prof = cfg.resolved_profile()
    if cfg.ssh_host:
        root = "~/rwkv-duplex-v4"
        if prof == "1.5b-w8a16":
            repo = f"{root}/repo_v2"
            return {
                "cli_bin": f"{repo}/build_hip/duplex_v4_cli",
                "model": f"{root}/models/rwkv7-g1n-1.5b-puff-v2-audio-w8a16.rwkvq",
                "vocab": f"{repo}/src/rwkv/rwkv_vocab_v20230424.txt",
                "sensevoice": f"{root}/models/sensevoice_encoder_512.safetensors",
                "ctrl_adapter": f"{root}/runs/puff_1p5b/stage3_ctrl_frozen_qcompat/ctrl_adapter_best.pth",
                "ctrl_miss": "",
                "content_proj": f"{root}/runs/puff_1p5b/stage2_b2_h3072_ortho16/content_proj_best.pth",
            }
        repo = f"{root}/repo"
        return {
            "cli_bin": f"{repo}/build_hip/duplex_v4_cli",
            "model": f"{root}/models/rwkv7-g1m-2.9b-dsh-zh-v3-merged.pth",
            "vocab": f"{repo}/src/rwkv/rwkv_vocab_v20230424.txt",
            "sensevoice": f"{root}/models/sensevoice_encoder_512.safetensors",
            "ctrl_adapter": f"{root}/runs/exp_v42_la0_clean_miss8/ctrl_adapter_best.pth",
            "ctrl_miss": f"{root}/runs/exp_v42_la0_clean_miss8/ctrl_miss_best.pth",
            "content_proj": f"{root}/runs/exp_stageb_b2_clean_v2_512/content_proj_best.pth",
        }

    m = Path(cfg.models_dir)
    if prof == "1.5b-w8a16":
        return {
            "cli_bin": str(ROOT / "build/duplex_v4_cli"),
            "model": str(m / "puff_1p5b/rwkv7-g1n-1.5b-puff-v2-audio-w8a16.rwkvq"),
            "vocab": str(ROOT / "src/rwkv/rwkv_vocab_v20230424.txt"),
            "sensevoice": str(m / "sensevoice_enc_12p5hz/sensevoice_encoder_512.safetensors"),
            "ctrl_adapter": str(m / "puff_1p5b/ctrl_adapter_best.pth"),
            "ctrl_miss": "",
            "content_proj": str(m / "puff_1p5b/content_proj_best.pth"),
        }
    return {
        "cli_bin": str(ROOT / "build/duplex_v4_cli"),
        "model": str(m / "rwkv7-g1m-2.9b-dsh-zh-v3-merged.pth"),
        "vocab": str(ROOT / "src/rwkv/rwkv_vocab_v20230424.txt"),
        "sensevoice": str(m / "sensevoice_enc_12p5hz/sensevoice_encoder_512.safetensors"),
        "ctrl_adapter": str(m / "v42_ctrl_360ms_miss8/ctrl_adapter_best.pth"),
        "ctrl_miss": str(m / "v42_ctrl_360ms_miss8/ctrl_miss_best.pth"),
        "content_proj": str(m / "v4_stage_b_content_frozen/content_proj_best.pth"),
    }


def resolve_engine_command(cfg: DuplexConfig) -> List[str]:
    """Builds the exact `duplex_v4_cli --mode serve-stdio` argv (local or over SSH)."""
    defaults = _profile_defaults(cfg)
    keys = ("cli_bin", "model", "vocab", "sensevoice", "ctrl_adapter", "ctrl_miss", "content_proj")
    resolved: Dict[str, str] = {}
    for k in keys:
        cur = getattr(cfg, k, None)
        if cur is None:
            resolved[k] = defaults[k]
        elif _is_disabled_flag(cur):
            resolved[k] = ""
        else:
            resolved[k] = str(cur)
    c_miss = getattr(cfg, "content_miss", None)
    resolved["content_miss"] = "" if (c_miss is None or _is_disabled_flag(c_miss)) else str(c_miss)

    if not resolved["content_proj"]:
        raise ValueError("--content-proj is required (Pure Zero-ASR mode)")

    if not cfg.ssh_host:
        missing = [resolved[k] for k in (*keys, "content_miss") if resolved[k] and not Path(resolved[k]).is_file()]
        if missing:
            raise FileNotFoundError("Missing local engine files:\n" + "\n".join(missing))

    cmd: List[str] = [resolved["cli_bin"], "--mode", "serve-stdio"]
    for k in (*keys[1:], "content_miss"):
        if resolved[k]:
            cmd.extend(["--" + k.replace("_", "-"), resolved[k]])

    prof = cfg.resolved_profile()
    tc_fast = "0.48" if prof == "1.5b-w8a16" else "0.54"
    tc_confirm = "0.26" if prof == "1.5b-w8a16" else "0.42"
    min_tc_sil = "0.20" if prof == "1.5b-w8a16" else "0.24"
    max_pause = "1.25" if prof == "1.5b-w8a16" else "2.0"

    cmd.extend([
        "--arbiter-v2",
        "--sv-left-ctx", str(cfg.sv_left_ctx),
        "--lookahead-lfr", str(cfg.lookahead_lfr),
        "--cmix-sparse", cfg.cmix_sparse,
        "--soft-duck-gain", "0.35",
        "--tc-fast", tc_fast,
        "--tc-confirm", tc_confirm,
        "--min-tc-sil", min_tc_sil,
        "--max-pause-timeout", max_pause,
        "--bc-s1", "3.5",
        "--bc-s2", "2.5",
        "--bc-s3", "1.0",
    ])
    if cfg.wkv16:
        cmd.append("--wkv16")
    if cfg.gpu_embedding:
        cmd.append("--gpu-embedding")
    if cfg.no_sv_tp:
        cmd.append("--no-sv-tp")
    if cfg.sys_prompt_file:
        cmd.extend(["--sys-prompt-file", cfg.sys_prompt_file])

    if cfg.ssh_host:
        def _quote_remote(value: str) -> str:
            for prefix in ("~/", "$HOME/"):
                if value.startswith(prefix):
                    return '"$HOME"/' + shlex.quote(value[len(prefix):])
            return shlex.quote(value)

        remote = (
            'LD_LIBRARY_PATH="/opt/rocm/lib:${LD_LIBRARY_PATH:-}" '
            f"HIP_VISIBLE_DEVICES={cfg.gpu_id} HSA_XNACK=0 RWKV_HIP_ADAPTER_OPT=1 "
            + " ".join(map(_quote_remote, cmd))
        )
        return ["ssh", "-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=no", cfg.ssh_host, remote]
    return cmd
