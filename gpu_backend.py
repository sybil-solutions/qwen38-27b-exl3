"""
gpu_backend.py - Unified GPU backend selector (native CUDA Driver API vs tinygrad USB+NV).

- backend="auto": uses native NVIDIA CUDA Driver API (libcuda.so.1 / nvcuda.dll) whenever
  an NVIDIA GPU is present on Linux/Windows; falls back to tinygrad USB+NV (Chestnut ASM2464
  USB4 dock) on macOS or driverless USB4 setups.
- Automatically resolves precompiled sm_120 cubins or compiles arch-specific cubins via nvcc
  on non-sm_120 NVIDIA GPUs (e.g. DGX Spark sm_121, B200/B300 sm_100, Hopper sm_90, Ada sm_89,
  Ampere sm_86).
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
CUBIN_DIR = ROOT / "cubins"
KERNEL_DIR = ROOT / "kernels"

KERNEL_BASENAMES = (
  "qwen38_ops",
  "qwen38_kv256_tc",
  "qwen38_dense_m64",
  "exl3_splitk",
  "exl3_gemv_fp32",
)


def create_backend(backend: str = "auto", device_id: int = 0):
  """Returns (ctx, ModuleCls, cc_tuple, backend_name)."""
  backend = (backend or "auto").lower()
  if backend not in ("auto", "cuda", "usb"):
    raise ValueError(f"Unsupported backend={backend!r}; expected 'auto', 'cuda', or 'usb'")

  if backend == "auto":
    if sys.platform == "darwin":
      backend = "usb"
    else:
      import cuda_ctx
      backend = "cuda" if cuda_ctx.cuda_available() else "usb"

  if backend == "cuda":
    import cuda_ctx
    ctx = cuda_ctx.Context(device_id=device_id)
    print(
      f"[Qwen3.8-27B] Backend: native CUDA driver | GPU {device_id}: {ctx.gpu_name} "
      f"(sm_{ctx.cc[0]}{ctx.cc[1]}, {ctx.sm_count} SMs, "
      f"{ctx.vram_free / 1073741824:.2f}/{ctx.vram_total / 1073741824:.2f} GiB free)",
      flush=True,
    )
    return ctx, cuda_ctx.Module, ctx.cc, "cuda"

  # Bare-metal tinygrad USB+NV (macOS or Linux Chestnut ASM2464 USB4)
  os.environ.setdefault("DEV", "USB+NV")
  os.environ.setdefault("TGCU_CODE_MIB", "24")
  os.environ.setdefault("TGCU_MAPPED_MIB", "4")
  os.environ.setdefault("TGCU_POKE1", "15")
  os.environ.setdefault("TGCU_TS_G", "64")
  os.environ.setdefault("TGCU_TS_C", "64")
  usb_dir = str(ROOT / "usb")
  if usb_dir not in sys.path:
    sys.path.insert(0, usb_dir)
  tg_dir = ROOT / "tinygrad"
  if tg_dir.exists() and str(tg_dir) not in sys.path:
    sys.path.insert(0, str(tg_dir))
  import tgcu
  ctx = tgcu.Context()
  print(f"[Qwen3.8-27B] Backend: tinygrad USB+NV (bare-metal Chestnut USB4, sm_120)", flush=True)
  return ctx, tgcu.Module, (12, 0), "usb"


def d2d_batch(ctx, pairs: list[tuple[int, int, int]]):
  """Pure GPU VRAM->VRAM DMA batch on either native CUDA streams or tinygrad NVC6B5 copy engine."""
  if hasattr(ctx, "copy_d2d_batch"):
    ctx.copy_d2d_batch(pairs)
    return
  import tinygrad.runtime.ops_nv as onv
  ace = ctx.ace
  nvg, nvm = onv.nv_gpu, onv.nvm
  ctx.synchronize()
  cmds = []
  CHUNK = 16 * 1024 * 1024
  for dst, src, n in pairs:
    off = 0
    while off < n:
      m = min(CHUNK, n - off)
      s, d = src + off, dst + off
      cmds += nvm(4, nvg.NVC6B5_OFFSET_IN_UPPER, s >> 32, s & 0xffffffff, d >> 32, d & 0xffffffff)
      cmds += nvm(4, nvg.NVC6B5_LINE_LENGTH_IN, m)
      cmds += nvm(4, nvg.NVC6B5_LAUNCH_DMA, onv.nv_flags(
        "NVC6B5_LAUNCH_DMA", data_transfer_type="non_pipelined",
        src_memory_layout="pitch", dst_memory_layout="pitch",
      ))
      off += m
  ace.sem_value += 1
  sem = ace.va + ace.sem_off
  cmds += nvm(4, nvg.NVC6B5_SET_SEMAPHORE_A, sem >> 32, sem & 0xffffffff, ace.sem_value & 0xffffffff)
  cmds += nvm(4, nvg.NVC6B5_LAUNCH_DMA, onv.nv_flags(
    "NVC6B5_LAUNCH_DMA", flush_enable="true", semaphore_type="release_one_word_semaphore",
  ))
  ace._submit(cmds)
  ace._wait_sem(ace.sem_value)


def resolve_cubin_dir(cc: tuple[int, int]) -> Path:
  """Return the directory containing cubins for compute capability `cc`, building via nvcc if needed."""
  arch = f"sm_{cc[0]}{cc[1]}"
  if arch == "sm_120":
    return CUBIN_DIR

  out_dir = CUBIN_DIR / arch
  missing = [b for b in KERNEL_BASENAMES if not (out_dir / f"{b}_sm120.cubin").exists()]
  if not missing:
    return out_dir

  nvcc = shutil.which("nvcc") or next(
    (str(p) for p in (Path("/usr/local/cuda/bin/nvcc"),) if p.exists()),
    None,
  )
  if nvcc is None:
    raise RuntimeError(
      f"GPU compute capability is {arch} (shipped cubins target sm_120) and `nvcc` was not found.\n"
      f"Install the CUDA Toolkit and run: ./scripts/build_kernels.sh {arch}"
    )

  out_dir.mkdir(parents=True, exist_ok=True)
  print(f"[Qwen3.8-27B] Building {len(missing)} CUDA kernels for {arch} via {nvcc} (cached in {out_dir})...", flush=True)
  inc_exl3 = KERNEL_DIR / "include"
  for base in missing:
    src = KERNEL_DIR / f"{base}_sm120.cu"
    dst = out_dir / f"{base}_sm120.cubin"
    cmd = [
      nvcc, f"-arch={arch}", "-cubin", "-O3", "--use_fast_math",
      f"-I{inc_exl3}", f"-I{KERNEL_DIR}",
      "-o", str(dst), str(src),
    ]
    print(f"  nvcc {arch}: {src.name} -> {dst.name}", flush=True)
    subprocess.run(cmd, check=True)
  return out_dir
