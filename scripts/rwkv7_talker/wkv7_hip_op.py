"""MI250 (ROCm HIP) exact BF16/FP32-state WKV7 PyTorch autograd op + pure PyTorch reference."""
from __future__ import annotations

import math
import os
from pathlib import Path
from typing import Optional, Tuple

import torch
from torch.autograd import Function

_WKV_SCALE = -math.exp(-0.5)  # -0.6065306597126334
_EXT = None

_STANDALONE_HPP = r"""
#pragma once
#include <hip/hip_runtime.h>
#include <cstddef>
#include <cstdint>

namespace rwkv7_state_tuning {
enum class IoType : std::uint8_t { F16, BF16 };

struct WkvShape {
  int batch = 0;
  int time = 0;
  int heads = 0;
  int head_size = 64;
  const int *offsets = nullptr;
  const std::uint8_t *doc_start = nullptr;
  const float *doc_initial_state = nullptr;
};

constexpr int kWkvCheckpointInterval = 4;

struct WkvTapeView {
  float *data = nullptr;
  std::size_t elements = 0;
};

std::size_t wkv_checkpoint_elements(const WkvShape &shape);
std::size_t wkv_tape_elements(const WkvShape &shape);

void wkv_forward(hipStream_t stream, IoType io_type, const WkvShape &shape,
                 const float *initial_state, const void *r, const void *w,
                 const void *k, const void *v, const void *a, const void *b,
                 void *y, float *final_state, WkvTapeView tape);

void wkv_backward_input(hipStream_t stream, IoType io_type,
                        const WkvShape &shape, const void *r, const void *w,
                        const void *k, const void *v, const void *a,
                        const void *b, const void *dy, const float *ds_final,
                        WkvTapeView tape, float *ds_initial, void *dr, void *dw,
                        void *dk, void *dv, void *da, void *db,
                        float *ds_doc_accum = nullptr);
} // namespace rwkv7_state_tuning
"""

_WRAPPER_CPP = r"""
#include <torch/extension.h>
#include <c10/core/DeviceGuard.h>
#include <c10/hip/HIPStream.h>
#include "wkv7_standalone.hpp"

using namespace rwkv7_state_tuning;

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> wkv7_hip_fwd(
    torch::Tensor r,
    torch::Tensor w,
    torch::Tensor k,
    torch::Tensor v,
    torch::Tensor a,
    torch::Tensor b,
    torch::Tensor s0,
    bool save_tape) {
  TORCH_CHECK(r.is_cuda() && r.is_contiguous(), "r must be contiguous GPU tensor");
  TORCH_CHECK(r.scalar_type() == torch::kBFloat16 || r.scalar_type() == torch::kFloat16,
              "r/w/k/v/a/b must be bf16 or fp16");
  TORCH_CHECK(s0.is_cuda() && s0.is_contiguous() && s0.scalar_type() == torch::kFloat32,
              "s0 must be contiguous fp32 GPU tensor");
  const int B = static_cast<int>(r.size(0));
  const int T = static_cast<int>(r.size(1));
  const int H = static_cast<int>(r.size(2));
  const int N = static_cast<int>(r.size(3));
  TORCH_CHECK(N == 64, "head_size must be 64");

  c10::DeviceGuard guard(r.device());
  auto stream = c10::hip::getCurrentHIPStream(r.device().index()).stream();

  WkvShape shape;
  shape.batch = B;
  shape.time = T;
  shape.heads = H;
  shape.head_size = N;

  auto y = torch::empty_like(r);
  auto sT = torch::empty_like(s0);
  torch::Tensor tape;
  WkvTapeView tv;
  if (save_tape) {
    const std::size_t elems = wkv_tape_elements(shape);
    tape = torch::empty({static_cast<int64_t>(elems)},
                        torch::TensorOptions().dtype(torch::kFloat32).device(r.device()));
    tv.data = tape.data_ptr<float>();
    tv.elements = elems;
  } else {
    tape = torch::empty({0}, torch::TensorOptions().dtype(torch::kFloat32).device(r.device()));
  }

  IoType io = (r.scalar_type() == torch::kFloat16) ? IoType::F16 : IoType::BF16;
  wkv_forward(stream, io, shape,
              s0.data_ptr<float>(),
              r.data_ptr(), w.data_ptr(), k.data_ptr(), v.data_ptr(),
              a.data_ptr(), b.data_ptr(),
              y.data_ptr(), sT.data_ptr<float>(), tv);
  return {y, sT, tape};
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor,
           torch::Tensor, torch::Tensor, torch::Tensor> wkv7_hip_bwd(
    torch::Tensor r,
    torch::Tensor w,
    torch::Tensor k,
    torch::Tensor v,
    torch::Tensor a,
    torch::Tensor b,
    torch::Tensor dy,
    torch::Tensor dsT,
    torch::Tensor tape) {
  TORCH_CHECK(r.is_cuda() && dy.is_contiguous() && tape.is_contiguous(), "contiguous GPU tensors required");
  const int B = static_cast<int>(r.size(0));
  const int T = static_cast<int>(r.size(1));
  const int H = static_cast<int>(r.size(2));
  const int N = static_cast<int>(r.size(3));

  c10::DeviceGuard guard(r.device());
  auto stream = c10::hip::getCurrentHIPStream(r.device().index()).stream();

  WkvShape shape;
  shape.batch = B;
  shape.time = T;
  shape.heads = H;
  shape.head_size = N;

  auto dr = torch::empty_like(r);
  auto dw = torch::empty_like(w);
  auto dk = torch::empty_like(k);
  auto dv = torch::empty_like(v);
  auto da = torch::empty_like(a);
  auto db = torch::empty_like(b);
  auto ds0 = torch::empty({B, H, N, N}, torch::TensorOptions().dtype(torch::kFloat32).device(r.device()));

  WkvTapeView tv;
  tv.data = tape.data_ptr<float>();
  tv.elements = static_cast<std::size_t>(tape.numel());

  const float* dsT_ptr = (dsT.numel() > 0) ? dsT.data_ptr<float>() : nullptr;
  IoType io = (r.scalar_type() == torch::kFloat16) ? IoType::F16 : IoType::BF16;
  wkv_backward_input(stream, io, shape,
                     r.data_ptr(), w.data_ptr(), k.data_ptr(), v.data_ptr(),
                     a.data_ptr(), b.data_ptr(), dy.data_ptr(), dsT_ptr, tv,
                     ds0.data_ptr<float>(),
                     dr.data_ptr(), dw.data_ptr(), dk.data_ptr(), dv.data_ptr(),
                     da.data_ptr(), db.data_ptr(), nullptr);
  return {dr, dw, dk, dv, da, db, ds0};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("forward", &wkv7_hip_fwd, "MI250 exact WKV7 forward");
  m.def("backward", &wkv7_hip_bwd, "MI250 exact WKV7 backward");
}
"""


ROOT = Path(__file__).resolve().parents[2]


def _find_lightning_root() -> Optional[Path]:
    env = os.environ.get("RWKV_LIGHTNING_ROOT")
    candidates = [
        Path(env) if env else None,
        ROOT / "rwkv-lightning-v1.8.20",
        ROOT.parent / "rwkv-lightning-v1.8.20",
        Path.home() / "rwkv-duplex-v4/repo_v2/rwkv-lightning-v1.8.20",
    ]
    for c in candidates:
        if c and (c / "hip/bf16/rwkv7_statepassing_clampw.hip").is_file():
            return c
    return None


def _detect_rocm_arch() -> str:
    try:
        dev_idx = torch.cuda.current_device() if torch.cuda.is_available() else 0
        raw_arch = getattr(torch.cuda.get_device_properties(dev_idx), "gcnArchName", "") or ""
        arch = raw_arch.split(":")[0].strip()
        if arch:
            return arch
    except Exception:
        pass
    return "gfx90a"


def get_wkv7_hip_ext():
    global _EXT
    if _EXT is not None:
        return _EXT
    if not (torch.cuda.is_available() and getattr(torch.version, "hip", None)):
        return None
    root = _find_lightning_root()
    if root is None:
        return None

    from torch.utils.cpp_extension import load

    offload_arch = _detect_rocm_arch()
    build_dir = Path(os.environ.get("WKV7_EXT_BUILD_DIR", str(ROOT / ".cache" / f"wkv7_ext_build_{offload_arch}")))
    build_dir.mkdir(parents=True, exist_ok=True)

    hdr_path = build_dir / "wkv7_standalone.hpp"
    if not hdr_path.is_file() or hdr_path.read_text() != _STANDALONE_HPP:
        hdr_path.write_text(_STANDALONE_HPP)

    wrap_cpp = build_dir / "wkv7_mi250_torch.cpp"
    if not wrap_cpp.is_file() or wrap_cpp.read_text() != _WRAPPER_CPP:
        wrap_cpp.write_text(_WRAPPER_CPP)

    # Patch the single #include line so PyTorch's auto-hipify never touches repo headers
    old_inc = '#include "rwkv/runtime/rwkv_training_wkv.hpp"'
    new_inc = '#include "wkv7_standalone.hpp"'

    hip_copy = build_dir / "rwkv7_statepassing_clampw.cu"
    hip_txt = (root / "hip/bf16/rwkv7_statepassing_clampw.hip").read_text().replace(old_inc, new_inc)
    if not hip_copy.is_file() or hip_copy.read_text() != hip_txt:
        hip_copy.write_text(hip_txt)

    cpp_copy = build_dir / "rwkv7_statepassing_clampw_helper.cpp"
    cpp_txt = (root / "hip/model_train/bf16/rwkv7_statepassing_clampw.cpp").read_text().replace(old_inc, new_inc)
    if not cpp_copy.is_file() or cpp_copy.read_text() != cpp_txt:
        cpp_copy.write_text(cpp_txt)

    _EXT = load(
        name=f"wkv7_hip_{offload_arch}_ext",
        sources=[str(wrap_cpp), str(cpp_copy), str(hip_copy)],
        extra_include_paths=[str(build_dir)],
        extra_cflags=["-O3", "-DRWKV_USE_HIP"],
        extra_cuda_cflags=["-O3", "-DRWKV_USE_HIP", f"--offload-arch={offload_arch}"],
        build_directory=str(build_dir),
        verbose=False,
    )
    return _EXT


class _WKV7HipFn(Function):
    @staticmethod
    def forward(ctx, r, w, k, v, a, b, s0):
        ext = get_wkv7_hip_ext()
        r_c = r.contiguous()
        w_c = w.contiguous()
        k_c = k.contiguous()
        v_c = v.contiguous()
        a_c = a.contiguous()
        b_c = b.contiguous()
        s0_c = s0.contiguous().float()
        need_grad = ctx.needs_input_grad[0] or any(ctx.needs_input_grad)
        y, sT, tape = ext.forward(r_c, w_c, k_c, v_c, a_c, b_c, s0_c, need_grad)
        if need_grad:
            ctx.save_for_backward(r_c, w_c, k_c, v_c, a_c, b_c, tape)
        return y, sT

    @staticmethod
    def backward(ctx, dy, dsT):
        ext = get_wkv7_hip_ext()
        r_c, w_c, k_c, v_c, a_c, b_c, tape = ctx.saved_tensors
        dy_c = dy.contiguous().to(r_c.dtype)
        if dsT is None:
            dsT_c = torch.empty(0, dtype=torch.float32, device=r_c.device)
        else:
            dsT_c = dsT.contiguous().float()
        dr, dw, dk, dv, da, db, ds0 = ext.backward(r_c, w_c, k_c, v_c, a_c, b_c, dy_c, dsT_c, tape)
        return dr, dw, dk, dv, da, db, ds0


def wkv7_ref(
    r: torch.Tensor,
    w_raw: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    s0: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Exact FP32 reference WKV7 recurrence. Shapes: [B, T, H, N], s0: [B, H, N, N] (K, V)."""
    B, T, H, N = r.shape
    dtype = r.dtype
    state = torch.zeros(B, H, N, N, dtype=torch.float32, device=r.device) if s0 is None else s0.float().clone()
    w = torch.exp(_WKV_SCALE * torch.sigmoid(w_raw.float()))
    rf, kf, vf, af, bf = r.float(), k.float(), v.float(), a.float(), b.float()
    ys = []
    for t in range(T):
        rt = rf[:, t]  # [B, H, K]
        wt = w[:, t]   # [B, H, K]
        kt = kf[:, t]  # [B, H, K]
        vt = vf[:, t]  # [B, H, V]
        at = af[:, t]  # [B, H, K]
        bt = bf[:, t]  # [B, H, K]
        # state is [B, H, K, V]
        sa = torch.einsum("bhkv,bhk->bhv", state, at)
        state = (
            state * wt.unsqueeze(-1)
            + bt.unsqueeze(-1) * sa.unsqueeze(-2)
            + kt.unsqueeze(-1) * vt.unsqueeze(-2)
        )
        yt = torch.einsum("bhkv,bhk->bhv", state, rt)
        ys.append(yt)
    y = torch.stack(ys, dim=1).to(dtype)
    return y, state


def wkv7_run(
    r: torch.Tensor,
    w_raw: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    s0: Optional[torch.Tensor] = None,
    use_hip: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Fast MI250 HIP WKV7 when available and T > 1; exact FP32 reference otherwise."""
    B, T, H, N = r.shape
    if s0 is None:
        s0 = torch.zeros(B, H, N, N, dtype=torch.float32, device=r.device)
    if use_hip and T > 1 and N == 64 and r.dtype in (torch.bfloat16, torch.float16) and get_wkv7_hip_ext() is not None:
        return _WKV7HipFn.apply(r, w_raw, k, v, a, b, s0)
    return wkv7_ref(r, w_raw, k, v, a, b, s0)
