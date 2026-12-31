#!/usr/bin/env python3
"""
run_qwen38.py - Standalone High-Speed Dual-Backend Engine for Qwen/Qwen3.8-27B
(turboderp/Qwen3.8-27B-exl3 @ SCP_3.00bpw) + Official incoai/Qwen3.8-27B-DFlash2 (BLK=8, non-causal SWA-2048)
+ 262,144-token (256K) Paged Hadamard-32 Tensor-Core KV Cache (K4V3 / Q4 / K3V2 / Q8 / FP16).

Works out of the box on BOTH:
  - Native Linux / Windows-WSL2 PCIe NVIDIA GPUs via libcuda.so.1 (zero PyTorch / zero tinygrad!)
  - Apple Silicon macOS + RTX 5060 Ti 16GB over Chestnut ASM2464 USB4 (zero NVIDIA macOS drivers!)
"""
from __future__ import annotations

import argparse
import ctypes
import json
import math
import os
import re
import struct
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
  sys.path.insert(0, str(ROOT))

import gpu_backend


def align256(n: int) -> int:
  return (int(n) + 255) & ~255


def exl3_smem_bytes(tn: int, bits: int, half_k: bool, kstep: int = 4, sh_stages: int = 3) -> int:
  tile_u16 = 16 * bits + (8 if half_k else 0)
  return 2 * 16 * 128 * 2 + sh_stages * kstep * (tn // 16) * tile_u16 * 2


def exl3_prehad_m16_smem_bytes(tn: int, bits: int, half_k: bool) -> int:
  tile_u16 = 16 * bits + (8 if half_k else 0)
  return max(3 * 16 * 64 * 2 + 3 * 4 * (tn // 16) * tile_u16 * 2, 16 * tn * 4)


def exl3_prehad_m64_smem_bytes(bits: int, half_k: bool) -> int:
  tile_u16 = 16 * bits + (8 if half_k else 0)
  return 3 * 64 * 64 * 2 + 3 * 4 * 8 * tile_u16 * 2


def exl3_prehad_m192_smem_bytes(bits: int, half_k: bool) -> int:
  tile_u16 = 16 * bits + (8 if half_k else 0)
  return 3 * 192 * 64 * 2 + 3 * 4 * 8 * tile_u16 * 2


def exl3_prehad_m128_smem_bytes(bits: int, half_k: bool) -> int:
  tile_u16 = 16 * bits + (8 if half_k else 0)
  return 3 * 128 * 64 * 2 + 3 * 4 * 8 * tile_u16 * 2


def exl3_m64_smem_bytes(bits: int, half_k: bool) -> int:
  tile_u16 = 16 * bits + (8 if half_k else 0)
  return 64 * 128 * 2 + 2 * 4 * 8 * tile_u16 * 2


def kv256_page_bytes(bits: int) -> int:
  if bits == 16:
    return 32 * 256 * 2
  return 32 * 8 * bits * 4 + 32 * 8 * 2


def default_model_dir() -> Path:
  env = os.environ.get("QWEN38_MODEL_DIR")
  if env:
    return Path(env).expanduser()
  for p in (
    Path.home() / "models/qwen38-27b-exl3-scp3.0bpw",
    Path("/mnt/llm_models/qwen38-27b-exl3-scp3.0bpw"),
    ROOT / "models/qwen38-27b-exl3-scp3.0bpw",
  ):
    if p.exists():
      return p
  return Path.home() / "models/qwen38-27b-exl3-scp3.0bpw"


def default_dflash_dir() -> Path:
  env = os.environ.get("QWEN38_DFLASH_DIR")
  if env:
    return Path(env).expanduser()
  for p in (
    Path.home() / "models/qwen38-27b-dflash2",
    Path("/mnt/llm_models/qwen38-27b-dflash2"),
    ROOT / "models/qwen38-27b-dflash2",
  ):
    if p.exists():
      return p
  return Path.home() / "models/qwen38-27b-dflash2"


# ---------------------------------------------------------------------------
# Safetensors Reader (multi-shard or single-file, zero-copy pread)
# ---------------------------------------------------------------------------
class SafetensorsDir:
  def __init__(self, path: Path):
    self.root = Path(path)
    self.fds: dict[str, int] = {}
    self.bases: dict[str, int] = {}
    self.meta: dict[str, tuple[str, str, list[int], int, int]] = {}  # key -> (shard, dtype, shape, start, end)

    idx_p = self.root / "model.safetensors.index.json"
    if idx_p.exists():
      wmap = json.loads(idx_p.read_text())["weight_map"]
      shards = sorted(set(wmap.values()))
    else:
      shards = ["model.safetensors"]

    for sf in shards:
      fp = self.root / sf
      fd = os.open(str(fp), os.O_RDONLY)
      if sys.platform == "darwin":
        import fcntl
        try:
          fcntl.fcntl(fd, 48, 1)  # F_NOCACHE
        except OSError:
          pass
      self.fds[sf] = fd
      hl = struct.unpack("<Q", os.pread(fd, 8, 0))[0]
      hdr = json.loads(os.pread(fd, hl, 8))
      base = 8 + hl
      self.bases[sf] = base
      for k, v in hdr.items():
        if k == "__metadata__":
          continue
        s0, s1 = v["data_offsets"]
        self.meta[k] = (sf, v["dtype"], v["shape"], s0, s1)

  def has(self, key: str) -> bool:
    return key in self.meta

  def shard_path(self, key: str) -> Path:
    return self.root / self.meta[key][0]

  def info(self, key: str):
    return self.meta[key]

  def read_bytes(self, key: str) -> tuple[bytes, str, list[int]]:
    sf, dt, sh, s0, s1 = self.meta[key]
    fd = self.fds[sf]
    off = self.bases[sf] + s0
    n = s1 - s0
    buf = bytearray(n)
    mv = memoryview(buf)
    done = 0
    while done < n:
      chunk = os.pread(fd, min(64 << 20, n - done), off + done)
      if not chunk:
        raise EOFError(f"Short read on {key}")
      mv[done:done + len(chunk)] = chunk
      done += len(chunk)
    return bytes(buf), dt, sh

  def read_f32_array(self, key: str) -> np.ndarray:
    raw, dt, sh = self.read_bytes(key)
    if dt == "F32":
      return np.frombuffer(raw, dtype=np.float32).copy()
    if dt == "BF16":
      u32 = np.frombuffer(raw, dtype=np.uint16).astype(np.uint32) << 16
      return u32.view(np.float32)
    if dt == "F16":
      return np.frombuffer(raw, dtype=np.float16).astype(np.float32)
    raise ValueError(f"Unsupported dtype {dt} for {key}")

  def read_f32_bytes(self, key: str) -> bytes:
    return self.read_f32_array(key).tobytes()

  def read_f16_bytes(self, key: str) -> bytes:
    raw, dt, _ = self.read_bytes(key)
    if dt == "F16":
      return raw
    return self.read_f32_array(key).astype(np.float16).tobytes()

  def close(self):
    for fd in self.fds.values():
      try:
        os.close(fd)
      except OSError:
        pass
    self.fds.clear()


# ---------------------------------------------------------------------------
# Cross-Platform C++ SIMD Host Library Wrapper (libqwen38_host.dylib / .so)
# ---------------------------------------------------------------------------
class Qwen38HostLib:
  def __init__(self, embed_shard: Path, dflash_dir: Path | None):
    ext = ".dylib" if sys.platform == "darwin" else ".so"
    lib_path = ROOT / "host" / f"libqwen38_host{ext}"
    src_path = ROOT / "host" / "qwen38_host.cpp"
    if not lib_path.exists() or src_path.stat().st_mtime > lib_path.stat().st_mtime:
      self._compile(src_path, lib_path)

    lib = ctypes.CDLL(str(lib_path))
    c_vp, c_cp, c_i32, c_u8p, c_u16p, c_u32p, c_u64p, c_i8p, c_i32p, c_fp = (
      ctypes.c_void_p, ctypes.c_char_p, ctypes.c_int,
      ctypes.POINTER(ctypes.c_uint8), ctypes.POINTER(ctypes.c_uint16),
      ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.c_uint64),
      ctypes.POINTER(ctypes.c_int8), ctypes.POINTER(ctypes.c_int32),
      ctypes.POINTER(ctypes.c_float),
    )
    lib.q38_create.argtypes = [c_cp, c_cp]
    lib.q38_create.restype = c_vp
    lib.q38_destroy.argtypes = [c_vp]
    lib.q38_embed_gather_bf16.argtypes = [c_vp, c_i32p, c_i32, c_u16p]
    lib.q38_embed_gather_f32.argtypes = [c_vp, c_i32p, c_i32, c_fp]
    lib.q38_df2_select_walk.argtypes = [c_vp, c_fp, c_i32p, c_u16p, c_i32, c_i32, c_i32p, c_fp]
    lib.q38_quant_bf16_to_w4g128.argtypes = [c_u16p, c_u32p, c_u16p, c_i32, c_i32]
    lib.q38_quant_bf16_to_w4g128_coal.argtypes = [c_u16p, c_u32p, c_u16p, c_i32, c_i32]
    lib.q38_quant_bf16_to_w8pc.argtypes = [c_u16p, c_i8p, c_fp, c_i32, c_i32]
    lib.q38_pread_gather.argtypes = [c_i32p, c_u8p, c_u64p, c_u64p, c_u64p, c_i32]
    self.lib = lib

    df_b = str(dflash_dir).encode() if dflash_dir is not None else b""
    self.h = lib.q38_create(str(embed_shard).encode(), df_b)
    if not self.h:
      raise RuntimeError(f"q38_create failed for {embed_shard}")

  @staticmethod
  def _compile(src: Path, dst: Path):
    if sys.platform == "darwin":
      cmd = ["clang++", "-O3", "-std=c++17", "-shared", "-fPIC", str(src), "-o", str(dst)]
      rc = subprocess.run(cmd, capture_output=True, text=True)
      if rc.returncode != 0:
        # macOS 27 beta SDK fallback
        sdk = Path("/Library/Developer/CommandLineTools/SDKs/MacOSX26.5.sdk")
        if sdk.exists():
          cmd = ["clang++", "-O3", "-std=c++17", "-shared", "-fPIC", "-isysroot", str(sdk), str(src), "-o", str(dst)]
          subprocess.run(cmd, check=True)
        else:
          raise RuntimeError(f"clang++ failed: {rc.stderr}")
    else:
      import platform
      arch_flags = ["-mavx2", "-mf16c", "-mfma"] if platform.machine() in ("x86_64", "AMD64") else []
      cmd = ["g++", "-O3", "-std=c++17", "-shared", "-fPIC", "-pthread", *arch_flags, str(src), "-o", str(dst)]
      subprocess.run(cmd, check=True)

  def embed_gather_bf16(self, toks: np.ndarray, out_u16: np.ndarray):
    self.lib.q38_embed_gather_bf16(
      self.h,
      toks.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
      int(toks.size),
      out_u16.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
    )

  def embed_gather_f32(self, toks: np.ndarray, out_f32: np.ndarray):
    self.lib.q38_embed_gather_f32(
      self.h,
      toks.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
      int(toks.size),
      out_f32.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
    )

  def df2_select(self, top_v: np.ndarray, top_i: np.ndarray, gate_u16: np.ndarray,
                 anchor_tok: int, k_draft: int, out_ids: np.ndarray, out_probs: np.ndarray):
    self.lib.q38_df2_select_walk(
      self.h,
      top_v.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
      top_i.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
      gate_u16.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
      int(anchor_tok),
      int(k_draft),
      out_ids.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
      out_probs.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
    )

  def quant_w4g128(self, bf16_u16: np.ndarray, N: int, K: int) -> tuple[np.ndarray, np.ndarray]:
    dst_q = np.empty((N, K // 8), dtype=np.uint32)
    dst_sc = np.empty((N, K // 128), dtype=np.uint16)
    self.lib.q38_quant_bf16_to_w4g128(
      bf16_u16.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
      dst_q.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
      dst_sc.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
      int(N), int(K),
    )
    return dst_q, dst_sc

  def quant_w4g128_coal(self, bf16_u16: np.ndarray, N: int, K: int) -> tuple[np.ndarray, np.ndarray]:
    dst_q = np.empty((N // 32, K // 128, 4, 8, 8, 2), dtype=np.uint32)
    dst_sc = np.empty((N // 32, K // 128, 32), dtype=np.uint16)
    self.lib.q38_quant_bf16_to_w4g128_coal(
      bf16_u16.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
      dst_q.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
      dst_sc.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
      int(N), int(K),
    )
    return dst_q, dst_sc

  def quant_w8pc(self, bf16_u16: np.ndarray, N: int, K: int) -> tuple[np.ndarray, np.ndarray]:
    dst_q = np.empty((N, K), dtype=np.int8)
    dst_sc = np.empty(N, dtype=np.float32)
    self.lib.q38_quant_bf16_to_w8pc(
      bf16_u16.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
      dst_q.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
      dst_sc.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
      int(N), int(K),
    )
    return dst_q, dst_sc

  def pread_gather(self, fds: list[int], dst_buf: np.ndarray, foffs: list[int], lens: list[int], doffs: list[int]):
    n = len(fds)
    a_fds = np.asarray(fds, dtype=np.int32)
    a_fo  = np.asarray(foffs, dtype=np.uint64)
    a_ln  = np.asarray(lens, dtype=np.uint64)
    a_do  = np.asarray(doffs, dtype=np.uint64)
    self.lib.q38_pread_gather(
      a_fds.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
      dst_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
      a_fo.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
      a_ln.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
      a_do.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
      int(n),
    )


# ---------------------------------------------------------------------------
# Qwen3.8-27B Runner (64L Dense Hybrid + Non-Causal SWA-2048 DFlash-2)
# ---------------------------------------------------------------------------
class Qwen38Runner:
  H          = 5120
  NL         = 64
  I          = 17408
  VOCAB      = 248320
  RMS_EPS    = 1e-6
  ROPE_THETA = 1e7

  # 48 Gated DeltaNet layers (l % 4 != 3)
  GDN_NK     = 16
  GDN_NV     = 48
  GDN_HD     = 128
  GDN_QKV    = 10240
  GDN_V      = 6144
  GDN_CONVK  = 4

  # 16 Full GQA Attention layers (l % 4 == 3)
  NQ         = 24
  NKV        = 4
  HD         = 256
  SM_SCALE   = 1.0 / math.sqrt(256.0)

  # Official incoai/Qwen3.8-27B-DFlash2 (5L, non-causal BLK=8, SWA-2048)
  DF2_NL         = 5
  DF2_NQ         = 32
  DF2_NKV        = 8
  DF2_HD         = 128
  DF2_SM_SCALE   = 1.0 / math.sqrt(128.0)
  DF2_I          = 17408
  DF2_SWA        = 2048
  DF2_BLK        = 8
  DF2_CONV_GROUP = 16
  DF2_DYN_STRIDE = 1280  # 4 * (5120 / 16)
  DF2_SEL_RANK   = 256
  DF2_MASK_ID    = 248070
  DF2_EPS        = 1e-6
  DF2_ROPE_THETA = 1e7

  STOP_IDS = {248046, 248044}  # <|im_end|>, <|endoftext|>

  KV_MODES = {
    "fp16": (16, 16, 0.0),
    "q8":   (8,  8,  0.0),
    "q4":   (4,  4,  0.15),
    "k4v3": (4,  3,  0.15),
    "k3v2": (3,  2,  0.15),
    "k2v2": (2,  2,  0.15),
  }

  def __init__(self, model_dir: Path, dflash_dir: Path | None = None,
               kv_mode: str = "k4v3", max_ctx: int = 262144, prefill_chunk: int = 384,
               use_dflash: bool = True, df2_quant: str = "int4", tap_shift: int = 0,
               dyn_tau: float = 0.0, use_gemv: bool = True, embed_cache_n: int = -1,
               backend: str = "auto", device_id: int = 0):
    t_init = time.perf_counter()
    self.model_dir = Path(model_dir)
    self.dflash_dir = Path(dflash_dir) if (use_dflash and dflash_dir is not None and (Path(dflash_dir) / "model.safetensors").exists()) else None
    self.has_df2 = self.dflash_dir is not None
    self.df2_quant = df2_quant.lower()
    assert self.df2_quant in ("int4", "int8"), f"Unsupported df2_quant={df2_quant}"
    self.kv_mode = kv_mode.lower()
    self.kb, self.vb, self.comp_a = self.KV_MODES[self.kv_mode]
    self.max_ctx = int(max_ctx)
    self.max_pages = (self.max_ctx + 31) // 32
    self.n_sinks = 4
    self.prefill_chunk = int(prefill_chunk)
    self.pf_mode = "m128"
    self.kv_pf_mode = "m128"
    self.dyn_tau = float(dyn_tau)
    self.use_gemv = bool(use_gemv)
    self.tap_shift = int(tap_shift)

    # Layer layout
    self.n_gdn = sum(1 for l in range(self.NL) if l % 4 != 3)   # 48
    self.n_attn = sum(1 for l in range(self.NL) if l % 4 == 3)  # 16

    # DFlash-2 tap map (config target_layer_ids = [5, 19, 33, 47, 61])
    raw_taps = [5, 19, 33, 47, 61]
    if self.has_df2 and (self.dflash_dir / "config.json").exists():
      dc = json.loads((self.dflash_dir / "config.json").read_text())
      raw_taps = dc.get("dflash_config", {}).get("target_layer_ids", raw_taps)
      self.DF2_MASK_ID = int(dc.get("dflash_config", {}).get("mask_token_id", self.DF2_MASK_ID))
    self.DF2_TAPS = {int(lid) + self.tap_shift: idx for idx, lid in enumerate(raw_taps)}

    # Tokenizer
    _tok = Tokenizer.from_file(str(self.model_dir / "tokenizer.json"))
    self.tok = _tok.compile() if hasattr(_tok, "compile") else _tok

    # GPU context + cubins
    self.ctx, ModCls, cc, self.backend_name = gpu_backend.create_backend(backend, device_id)
    cubin_dir = gpu_backend.resolve_cubin_dir(cc)

    self.st = SafetensorsDir(self.model_dir)
    embed_key = "model.language_model.embed_tokens.weight"
    embed_shard = self.st.shard_path(embed_key)

    # Load host RAM embeddings (2.37 GiB) + DFlash-2 selector codebooks (242.5 MiB)
    t_h0 = time.perf_counter()
    self.host = Qwen38HostLib(embed_shard, self.dflash_dir)
    print(f"[Qwen3.8-27B] Host RAM embeddings (2.37 GiB) + DF2 codebooks loaded in {time.perf_counter()-t_h0:.2f}s", flush=True)

    # Load CUDA modules & bind kernels
    self._load_kernels(ModCls, cubin_dir)

    # Load target weights (9.15 GiB VRAM)
    self._load_target_weights()

    # Load & quantize DFlash-2 weights on-the-fly (0.90 GiB INT4 / 1.71 GiB INT8)
    self._load_df2_weights()

    # Allocate 48x GDN states + 16x 256K Paged KV cache
    self._alloc_kv_and_state()

    # Allocate scratch + mapped zero-copy I/O
    self._alloc_scratch()

    # GPU-resident BF16 token embedding cache (enables 1-roundtrip fused verify+commit+draft with zero H2D!)
    if embed_cache_n < 0:
      vram_total_gib = getattr(self.ctx, "total_mem", 16 * 1073741824) / 1073741824
      if self.backend_name == "cuda" and vram_total_gib >= 20.0:
        self.embed_cache_n = self.VOCAB  # 2.37 GiB = 100% GPU embeddings on >=24GB cards!
      elif self.df2_quant == "int4":
        self.embed_cache_n = 49152       # 480 MiB = ~95% Prose / 99%+ Code & Math hits + 340 MiB VRAM headroom on 16GB!
      else:
        self.embed_cache_n = 0
    else:
      self.embed_cache_n = max(0, min(self.VOCAB, int(embed_cache_n)))
    self._alloc_embed_cache()

    # Pre-upload DFlash-2 mask token embedding [5120] FP32
    if self.has_df2:
      mask_f32 = np.empty(self.H, dtype=np.float32)
      self.host.embed_gather_f32(np.array([self.DF2_MASK_ID], dtype=np.int32), mask_f32)
      self.ctx.write_vram(self.s["df2_mask_row"], mask_f32.tobytes())

    self.graphs: dict = {}
    self.pos = 0
    self.df2_ctx_len = 0
    self._h_draft_ids = np.empty(7, dtype=np.int32)
    self._h_draft_probs = np.empty(7, dtype=np.float32)
    self._h_emb_bf16 = np.empty((max(self.prefill_chunk, 128), self.H), dtype=np.uint16)
    self._h_tok_buf = np.empty(max(self.prefill_chunk, 128), dtype=np.int32)
    self.reset_state()

    tot_gib = (self.target_w_bytes + self.df2_w_bytes + self.kv_state_bytes + self.scratch_bytes + self.embed_cache_bytes) / 1073741824
    print(
      f"[Qwen3.8-27B] Ready in {time.perf_counter()-t_init:.1f}s | VRAM={tot_gib:.2f} GiB "
      f"(target={self.target_w_bytes/1073741824:.2f}, df2={self.df2_w_bytes/1073741824:.2f} [{self.df2_quant}], "
      f"kv+gdn={self.kv_state_bytes/1073741824:.2f} [{self.kv_mode}@{self.max_ctx//1024}K], "
      f"emb_cache={self.embed_cache_bytes/1073741824:.2f} [{self.embed_cache_n}], "
      f"scratch={self.scratch_bytes/1073741824:.2f}) | taps={sorted(self.DF2_TAPS.keys())}",
      flush=True,
    )

  # --------------------------------------------------------------------------
  # Kernel Loading
  # --------------------------------------------------------------------------
  def _load_kernels(self, ModCls, cubin_dir: Path):
    m_ops  = ModCls(self.ctx, (cubin_dir / "qwen38_ops_sm120.cubin").read_bytes())
    m_kv   = ModCls(self.ctx, (cubin_dir / "qwen38_kv256_tc_sm120.cubin").read_bytes())
    m_m64  = ModCls(self.ctx, (cubin_dir / "qwen38_dense_m64_sm120.cubin").read_bytes())
    m_sk   = ModCls(self.ctx, (cubin_dir / "exl3_splitk_sm120.cubin").read_bytes())
    m_gemv = ModCls(self.ctx, (cubin_dir / "exl3_gemv_fp32_sm120.cubin").read_bytes())
    self._mods = (m_ops, m_kv, m_m64, m_sk, m_gemv)

    ko = m_ops.kernels
    self.k_ingress        = ko["q38_ingress_bf16_to_f32"]
    self.k_ingress_cached = ko["q38_ingress_cached_bf16_to_f32"]
    self.k_vcd_match      = ko["q38_vcd_match_and_df2_ingress"]
    self.k_rms1p          = ko["q38_rmsnorm_1p_f32_to_f16"]
    self.k_add_rms1p     = ko["q38_add_rmsnorm_1p_f32_to_f16"]
    self.k_rmsplain      = ko["q38_rmsnorm_plain_f32_to_f16"]
    self.k_rmsplain_f16  = ko["q38_rmsnorm_plain_f16_to_f16"]
    self.k_add_f32       = ko["q38_add_f32"]
    self.k_swiglu        = ko["q38_swiglu_f16"]
    self.k_zero_u32      = ko["q38_zero_u32"]
    self.k_argmax        = ko["q38_argmax_f32"]

    self.k_gdn_ab        = ko["q38_gdn_ab_f16"]
    self.k_gdn_conv      = ko["q38_gdn_conv_silu_f32"]
    self.k_gdn_delta     = ko["q38_gdn_delta_scan_f32"]
    self.k_gdn_conv_c48  = ko["q38_gdn_conv_commit_all48"]
    self.k_gdn_delta_c48 = ko["q38_gdn_delta_commit_all48"]
    self.k_gdn_gate      = ko["q38_gdn_rmsnorm_silu_gate"]
    self.k_qk_rope       = ko["q38_qk_deinterleave_norm_rope_h32_ind"]

    self.k_w4_f16 = ko["_Z27q38_w4_gemm_coal_f16_kernelILb0EEvPK6__halfPK5uint2S2_Pviii"]
    self.k_w4_f32 = ko["_Z27q38_w4_gemm_coal_f16_kernelILb1EEvPK6__halfPK5uint2S2_Pviii"]
    self.k_w8_f16 = ko["_Z22q38_w8_gemm_f16_kernelILb0EEvPK6__halfPKaPKfPviii"]
    self.k_w8_f32 = ko["_Z22q38_w8_gemm_f16_kernelILb1EEvPK6__halfPKaPKfPviii"]

    self.k_df2_tap       = ko["q38_df2_capture_tap_f32_to_f16"]
    self.k_df2_fill_mask = ko["q38_df2_fill_mask_rows_f32"]
    self.k_df2_cprep     = ko["q38_df2_dynconv_prep_f16"]
    self.k_df2_cfin      = ko["q38_df2_dynconv_fin_add_f32"]
    self.k_df2_rope_ind  = ko["q38_df2_head_rmsnorm_rope_ind_f16"]
    self.k_df2_kv_wr_ind = ko["q38_df2_kv_ring_write_ind_f16"]
    self.k_df2_attn_sp   = ko["q38_df2_attn_noncausal_split_ind_f16"]
    self.k_df2_attn_tc   = ko["q38_df2_attn_tc_split_ind_f16"]
    self.k_df2_attn_rd   = ko["q38_df2_attn_reduce_f16"]
    self.k_df2_lin16     = ko["q38_df2_linear_f16"]
    self.k_df2_topk_s1   = ko["q38_df2_topk16_stage1_f32"]
    self.k_df2_topk_s2   = ko["q38_df2_topk16_stage2_f32"]
    self.k_df2_packbar1  = ko["q38_df2_pack_bar1"]
    self.k_had128        = m_m64.kernels["q38_had128_suh_f16"]

    kk = m_kv.kernels
    self.k_kv_store = kk[f"_Z23q38_kv256_store_h32_indILi{self.kb}ELi{self.vb}EEvPK6__halfS2_PhS3_PS0_S4_PKiiif"]
    self.k_kv_attn  = kk[f"_Z21q38_kv256_attn_w8_indILi{self.kb}ELi{self.vb}EEvPK6__halfPKhS4_S2_S2_PfS5_PKiiiiiif"]
    self.k_kv_pf128 = kk[f"_Z26q38_kv256_prefill_m128_indILi{self.kb}ELi{self.vb}EEvPK6__halfPKhS4_S2_S2_PfS5_PKiiiiiif"]
    self.k_kv_red   = kk["q38_kv256_reduce_gate_f16"]

    # EXL3 split-K (M <= 16), M16 multi-tile, M64 prefill (ALL bits including half-K!), and FP32 GEMV (M=1..4)
    self.exl3_sk: dict = {}
    pat_sk = re.compile(r"exl3_gemm_splitk_kernelILi(\d+)ELb(\d+)ELb(\d+)ELi(\d+)ELi(\d+)ELi(\d+)ELi(\d+)ELi(\d+)ELi(\d+)E")
    for nm, k in m_sk.kernels.items():
      m = pat_sk.search(nm)
      if m:
        bits, hk, f32, cb, tn, ks, st, thr, mb = map(int, m.groups())
        self.exl3_sk[(bits, bool(hk), bool(f32), tn, thr)] = k

    self.exl3_m64: dict = {}
    self.exl3_m16: dict = {}
    self.exl3_pm192: dict = {}
    self.exl3_pm128: dict = {}
    self.exl3_pm64: dict = {}
    self.exl3_pm16: dict = {}
    pat_m64   = re.compile(r"qwen4_dense_m64_kernelILi(\d+)ELb(\d+)ELb(\d+)E")
    pat_m16   = re.compile(r"qwen4_dense_mtile_splitk_kernelILi(\d+)ELb(\d+)ELb(\d+)E")
    pat_pm192 = re.compile(r"q38_dense_prehad_m192_kernelILi(\d+)ELb(\d+)ELb(\d+)E")
    pat_pm128 = re.compile(r"q38_dense_prehad_m128_kernelILi(\d+)ELb(\d+)ELb(\d+)E")
    pat_pm64  = re.compile(r"q38_dense_prehad_m64_2cta_kernelILi(\d+)ELb(\d+)ELb(\d+)E")
    pat_pm16  = re.compile(r"q38_dense_prehad_m16_splitk_kernelILi(\d+)ELb(\d+)ELb(\d+)ELi2ELi(\d+)E")
    for nm, k in m_m64.kernels.items():
      m = pat_m64.search(nm)
      if m:
        bits, hk, f32 = map(int, m.groups())
        self.exl3_m64[(bits, bool(hk), bool(f32))] = k
      m = pat_m16.search(nm)
      if m:
        bits, hk, f32 = map(int, m.groups())
        self.exl3_m16[(bits, bool(hk), bool(f32))] = k
      m = pat_pm192.search(nm)
      if m:
        bits, hk, f32 = map(int, m.groups())
        self.exl3_pm192[(bits, bool(hk), bool(f32))] = k
      m = pat_pm128.search(nm)
      if m:
        bits, hk, f32 = map(int, m.groups())
        self.exl3_pm128[(bits, bool(hk), bool(f32))] = k
      m = pat_pm64.search(nm)
      if m:
        bits, hk, f32 = map(int, m.groups())
        self.exl3_pm64[(bits, bool(hk), bool(f32))] = k
      m = pat_pm16.search(nm)
      if m:
        bits, hk, f32, tn = map(int, m.groups())
        self.exl3_pm16[(bits, bool(hk), bool(f32), tn)] = k

    self.exl3_gemv: dict = {}
    pat_g1 = re.compile(r"exl3_gemv_fp32_kernelILi(\d+)ELb(\d+)E")
    pat_gm = re.compile(r"exl3_gemv_fp32_kernel_mILi(\d+)ELi(\d+)ELb(\d+)E")
    for nm, k in m_gemv.kernels.items():
      m = pat_g1.search(nm)
      if m:
        bits, f32 = map(int, m.groups())
        self.exl3_gemv[(bits, 1, bool(f32))] = k
      m = pat_gm.search(nm)
      if m:
        bits, mv, f32 = map(int, m.groups())
        self.exl3_gemv[(bits, mv, bool(f32))] = k

  # --------------------------------------------------------------------------
  # Target Weights Loader (9.15 GiB VRAM in ~2.5s via parallel NVMe pread)
  # --------------------------------------------------------------------------
  def _exl3_meta(self, st: SafetensorsDir, key: str):
    _, _, tr_sh, s0, s1 = st.info(key + ".trellis")
    _, _, su_sh, u0, u1 = st.info(key + ".suh")
    _, _, sv_sh, v0, v1 = st.info(key + ".svh")
    K = su_sh[0]
    N = sv_sh[0]
    tile_u16 = tr_sh[2]
    bits = tile_u16 // 16
    hk = (tile_u16 % 16) == 8
    return K, N, bits, hk, (s1 - s0, u1 - u0, v1 - v0)

  def _load_target_weights(self):
    t0 = time.perf_counter()
    st = self.st
    total, lay = 0, {}
    raw_jobs: list[tuple[str, str]] = []  # (tag, safetensors_key) for direct binary pread
    conv_jobs: list[tuple[str, bytes]] = []  # (tag, bytes) for small FP32/FP16 norms & biases

    def res(tag: str, nb: int) -> int:
      nonlocal total
      o = total
      total += align256(nb)
      lay[tag] = (o, nb)
      return o

    def res_exl3(tag: str, key: str):
      K, N, bits, hk, (nb_tr, nb_su, nb_sv) = self._exl3_meta(st, key)
      res(tag + ".tr", nb_tr)
      res(tag + ".su", nb_su)
      res(tag + ".sv", nb_sv)
      raw_jobs.append((tag + ".tr", key + ".trellis"))
      raw_jobs.append((tag + ".su", key + ".suh"))
      raw_jobs.append((tag + ".sv", key + ".svh"))
      return (K, N, bits, hk)

    specs: dict = {}
    self.layers: list[dict] = []
    g_idx, a_idx = 0, 0
    for l in range(self.NL):
      lp = f"model.language_model.layers.{l}"
      is_attn = (l % 4 == 3)
      res(f"L{l}.in_ln", self.H * 4)
      res(f"L{l}.pa_ln", self.H * 4)
      conv_jobs.append((f"L{l}.in_ln", st.read_f32_bytes(f"{lp}.input_layernorm.weight")))
      conv_jobs.append((f"L{l}.pa_ln", st.read_f32_bytes(f"{lp}.post_attention_layernorm.weight")))

      if not is_attn:
        specs[(l, "qkv")] = res_exl3(f"L{l}.qkv", f"{lp}.linear_attn.in_proj_qkv")
        specs[(l, "z")]   = res_exl3(f"L{l}.z",   f"{lp}.linear_attn.in_proj_z")
        specs[(l, "out")] = res_exl3(f"L{l}.out", f"{lp}.linear_attn.out_proj")
        res(f"L{l}.wa",     self.GDN_NV * self.H * 2)
        res(f"L{l}.wb",     self.GDN_NV * self.H * 2)
        res(f"L{l}.convw",  self.GDN_QKV * 4 * 2)
        res(f"L{l}.dtb",    self.GDN_NV * 4)
        res(f"L{l}.expa",   self.GDN_NV * 4)
        res(f"L{l}.gnorm",  self.GDN_HD * 4)
        raw_jobs.append((f"L{l}.wa", f"{lp}.linear_attn.in_proj_a.weight"))
        raw_jobs.append((f"L{l}.wb", f"{lp}.linear_attn.in_proj_b.weight"))
        raw_jobs.append((f"L{l}.convw", f"{lp}.linear_attn.conv1d.weight"))
        conv_jobs.append((f"L{l}.dtb",   st.read_f32_bytes(f"{lp}.linear_attn.dt_bias")))
        conv_jobs.append((f"L{l}.expa",  np.exp(st.read_f32_array(f"{lp}.linear_attn.A_log")).astype(np.float32).tobytes()))
        conv_jobs.append((f"L{l}.gnorm", st.read_f32_bytes(f"{lp}.linear_attn.norm.weight")))
      else:
        specs[(l, "q")] = res_exl3(f"L{l}.q", f"{lp}.self_attn.q_proj")
        specs[(l, "k")] = res_exl3(f"L{l}.k", f"{lp}.self_attn.k_proj")
        specs[(l, "v")] = res_exl3(f"L{l}.v", f"{lp}.self_attn.v_proj")
        specs[(l, "o")] = res_exl3(f"L{l}.o", f"{lp}.self_attn.o_proj")
        res(f"L{l}.qn", self.HD * 4)
        res(f"L{l}.kn", self.HD * 4)
        conv_jobs.append((f"L{l}.qn", st.read_f32_bytes(f"{lp}.self_attn.q_norm.weight")))
        conv_jobs.append((f"L{l}.kn", st.read_f32_bytes(f"{lp}.self_attn.k_norm.weight")))

      specs[(l, "gate")] = res_exl3(f"L{l}.gate", f"{lp}.mlp.gate_proj")
      specs[(l, "up")]   = res_exl3(f"L{l}.up",   f"{lp}.mlp.up_proj")
      specs[(l, "down")] = res_exl3(f"L{l}.down", f"{lp}.mlp.down_proj")

    res("norm_f", self.H * 4)
    conv_jobs.append(("norm_f", st.read_f32_bytes("model.language_model.norm.weight")))
    specs["lm_head"] = res_exl3("lm_head", "lm_head")

    self.target_w_bytes = total
    self.d_target_w = self.ctx.malloc(total)

    def make_proj(tag: str, spec):
      K, N, bits, hk = spec
      return (self.d_target_w + lay[tag + ".tr"][0],
              self.d_target_w + lay[tag + ".su"][0],
              self.d_target_w + lay[tag + ".sv"][0], K, N, bits, hk)

    for l in range(self.NL):
      is_attn = (l % 4 == 3)
      ld = {
        "type": "A" if is_attn else "G",
        "in_ln": self.d_target_w + lay[f"L{l}.in_ln"][0],
        "pa_ln": self.d_target_w + lay[f"L{l}.pa_ln"][0],
        "gate":  make_proj(f"L{l}.gate", specs[(l, "gate")]),
        "up":    make_proj(f"L{l}.up",   specs[(l, "up")]),
        "down":  make_proj(f"L{l}.down", specs[(l, "down")]),
      }
      if not is_attn:
        ld.update({
          "g_idx": g_idx,
          "qkv":   make_proj(f"L{l}.qkv", specs[(l, "qkv")]),
          "z":     make_proj(f"L{l}.z",   specs[(l, "z")]),
          "out":   make_proj(f"L{l}.out", specs[(l, "out")]),
          "wa":    self.d_target_w + lay[f"L{l}.wa"][0],
          "wb":    self.d_target_w + lay[f"L{l}.wb"][0],
          "convw": self.d_target_w + lay[f"L{l}.convw"][0],
          "dtb":   self.d_target_w + lay[f"L{l}.dtb"][0],
          "expa":  self.d_target_w + lay[f"L{l}.expa"][0],
          "gnorm": self.d_target_w + lay[f"L{l}.gnorm"][0],
        })
        g_idx += 1
      else:
        ld.update({
          "a_idx": a_idx,
          "q":  make_proj(f"L{l}.q", specs[(l, "q")]),
          "k":  make_proj(f"L{l}.k", specs[(l, "k")]),
          "v":  make_proj(f"L{l}.v", specs[(l, "v")]),
          "o":  make_proj(f"L{l}.o", specs[(l, "o")]),
          "qn": self.d_target_w + lay[f"L{l}.qn"][0],
          "kn": self.d_target_w + lay[f"L{l}.kn"][0],
        })
        a_idx += 1
      self.layers.append(ld)

    self.d_norm_f = self.d_target_w + lay["norm_f"][0]
    self.lm_head = make_proj("lm_head", specs["lm_head"])

    # Stream all 9.15 GiB of target weights in 64 MiB double-buffered slabs via parallel C++ pread_gather!
    SLAB_CAP = 64 << 20
    conv_map = dict(conv_jobs)
    raw_map = dict(raw_jobs)
    ordered_tags = list(lay.keys())

    # Pack contiguous slabs up to SLAB_CAP (split >64 MiB tensors like lm_head.trellis into chunks)
    slabs = []
    cur_start, cur_end = 0, 0
    cur_raws, cur_convs = [], []

    def flush_slab():
      nonlocal cur_start, cur_end, cur_raws, cur_convs
      if cur_end > cur_start:
        slabs.append((cur_start, cur_end - cur_start, cur_raws, cur_convs))
      cur_raws, cur_convs = [], []

    for tag in ordered_tags:
      off, nb = lay[tag]
      end = off + nb
      if nb > SLAB_CAP:
        flush_slab()
        # Split giant tensor (lm_head.trellis = 635 MiB) into 64 MiB chunks
        sf, _, _, s0, _ = st.info(raw_map[tag])
        fd = st.fds[sf]
        fbase = st.bases[sf] + s0
        for p in range(0, nb, SLAB_CAP):
          clen = min(SLAB_CAP, nb - p)
          slabs.append((off + p, clen, [(fd, fbase + p, clen, 0)], []))
        cur_start = align256(end)
        cur_end = cur_start
        continue
      if cur_end == cur_start:
        cur_start = off
      if (end - cur_start) > SLAB_CAP:
        flush_slab()
        cur_start = off
      rel = off - cur_start
      if tag in raw_map:
        sf, _, _, s0, _ = st.info(raw_map[tag])
        cur_raws.append((st.fds[sf], st.bases[sf] + s0, nb, rel))
      else:
        cur_convs.append((rel, conv_map[tag]))
      cur_end = align256(end)
    flush_slab()

    max_sz = max(s[1] for s in slabs)
    bufs = [np.empty(max_sz, dtype=np.uint8), np.empty(max_sz, dtype=np.uint8)]

    def _fill(bi: int, slab):
      off, sz, raws, convs = slab
      buf = bufs[bi]
      if raws:
        fds   = [r[0] for r in raws]
        foffs = [r[1] for r in raws]
        lens  = [r[2] for r in raws]
        doffs = [r[3] for r in raws]
        self.host.pread_gather(fds, buf, foffs, lens, doffs)
      for rel, b in convs:
        buf[rel:rel + len(b)] = np.frombuffer(b, dtype=np.uint8)
      return self.d_target_w + off, memoryview(buf)[:sz]

    with ThreadPoolExecutor(max_workers=1) as pool:
      fut = pool.submit(_fill, 0, slabs[0])
      for si in range(len(slabs)):
        va, mv = fut.result()
        if si + 1 < len(slabs):
          fut = pool.submit(_fill, (si + 1) & 1, slabs[si + 1])
        self.ctx.ace.h2d(va, mv)
    self.ctx.synchronize()
    st.close()
    print(f"[Qwen3.8-27B] Streamed {total/1073741824:.2f} GiB EXL3 target weights in {time.perf_counter()-t0:.1f}s", flush=True)

  # --------------------------------------------------------------------------
  # Official DFlash-2 Loader (on-the-fly BF16 -> W4A16 Group-128 INT4 or W8A16 INT8!)
  # --------------------------------------------------------------------------
  def _load_df2_weights(self):
    if not self.has_df2:
      self.df2_w_bytes = 0
      return
    t0 = time.perf_counter()
    st = SafetensorsDir(self.dflash_dir)
    is_w4 = (self.df2_quant == "int4")

    df_projs = [
      ("ac_proj", "attention_conv.kernel_projection.weight"),
      ("mc_proj", "mlp_conv.kernel_projection.weight"),
      ("q_proj",  "self_attn.q_proj.weight"),
      ("k_proj",  "self_attn.k_proj.weight"),
      ("v_proj",  "self_attn.v_proj.weight"),
      ("o_proj",  "self_attn.o_proj.weight"),
      ("gate",    "mlp.gate_proj.weight"),
      ("up",      "mlp.up_proj.weight"),
      ("down",    "mlp.down_proj.weight"),
    ]

    total, lay = 0, {}
    def res(tag: str, nb: int) -> int:
      nonlocal total
      o = total
      total += align256(nb)
      lay[tag] = (o, nb)
      return o

    def res_qmat(tag: str, key: str):
      _, _, sh, _, _ = st.info(key)
      N, K = int(sh[0]), int(sh[1])
      assert N % 32 == 0 and K % 128 == 0, f"Unaligned DF2 matrix {key}: {sh}"
      if is_w4:
        res(tag + ".q",  N * (K // 8) * 4)
        res(tag + ".sc", N * (K // 128) * 2)
      else:
        res(tag + ".q",  N * K)
        res(tag + ".sc", N * 4)
      return (N, K)

    specs: dict = {}
    specs["fc"] = res_qmat("fc", "fc.weight")
    res("hidden_norm", self.H * 4)
    res("norm",        self.H * 4)
    res("sel_hproj",   self.DF2_SEL_RANK * self.H * 2)

    for l in range(self.DF2_NL):
      lp = f"layers.{l}"
      res(f"L{l}.in_ln",   self.H * 4)
      res(f"L{l}.pa_ln",   self.H * 4)
      res(f"L{l}.q_norm",  self.DF2_HD * 4)
      res(f"L{l}.k_norm",  self.DF2_HD * 4)
      res(f"L{l}.ac_base", 4 * self.H * 4)
      res(f"L{l}.mc_base", 4 * self.H * 4)
      for ptag, ksuf in df_projs:
        specs[(l, ptag)] = res_qmat(f"L{l}.{ptag}", f"{lp}.{ksuf}")

    swa_kv_b = align256(self.DF2_SWA * self.DF2_NKV * self.DF2_HD * 2)
    for l in range(self.DF2_NL):
      res(f"L{l}.k_ring", swa_kv_b)
      res(f"L{l}.v_ring", swa_kv_b)

    self.df2_w_bytes = total
    self.d_df2_w = self.ctx.malloc(total)

    def upload_bytes(tag: str, b: bytes):
      off, nb = lay[tag]
      assert len(b) == nb, f"size mismatch {tag}: {len(b)} != {nb}"
      self.ctx.ace.h2d(self.d_df2_w + off, b)

    def upload_qmat(tag: str, key: str, spec):
      N, K = spec
      raw, dt, _ = st.read_bytes(key)
      assert dt == "BF16", f"Expected BF16 for {key}, got {dt}"
      arr = np.frombuffer(raw, dtype=np.uint16)
      if is_w4:
        q, sc = self.host.quant_w4g128_coal(arr, N, K)
      else:
        q, sc = self.host.quant_w8pc(arr, N, K)
      self.ctx.ace.h2d(self.d_df2_w + lay[tag + ".q"][0], memoryview(q).cast("B"))
      self.ctx.ace.h2d(self.d_df2_w + lay[tag + ".sc"][0], memoryview(sc).cast("B"))
      return (self.d_df2_w + lay[tag + ".q"][0], self.d_df2_w + lay[tag + ".sc"][0], K, N)

    self.df2 = {
      "fc":          upload_qmat("fc", "fc.weight", specs["fc"]),
      "hidden_norm": self.d_df2_w + lay["hidden_norm"][0],
      "norm":        self.d_df2_w + lay["norm"][0],
      "sel_hproj":   self.d_df2_w + lay["sel_hproj"][0],
      "layers":      [],
    }
    upload_bytes("hidden_norm", st.read_f32_bytes("hidden_norm.weight"))
    upload_bytes("norm",        st.read_f32_bytes("norm.weight"))
    upload_bytes("sel_hproj",   st.read_f16_bytes("candidate_selector.hidden_projection.weight"))

    for l in range(self.DF2_NL):
      lp = f"layers.{l}"
      upload_bytes(f"L{l}.in_ln",   st.read_f32_bytes(f"{lp}.input_layernorm.weight"))
      upload_bytes(f"L{l}.pa_ln",   st.read_f32_bytes(f"{lp}.post_attention_layernorm.weight"))
      upload_bytes(f"L{l}.q_norm",  st.read_f32_bytes(f"{lp}.self_attn.q_norm.weight"))
      upload_bytes(f"L{l}.k_norm",  st.read_f32_bytes(f"{lp}.self_attn.k_norm.weight"))
      upload_bytes(f"L{l}.ac_base", st.read_f32_bytes(f"{lp}.attention_conv.base_kernel"))
      upload_bytes(f"L{l}.mc_base", st.read_f32_bytes(f"{lp}.mlp_conv.base_kernel"))
      dl = {
        "in_ln":   self.d_df2_w + lay[f"L{l}.in_ln"][0],
        "pa_ln":   self.d_df2_w + lay[f"L{l}.pa_ln"][0],
        "q_norm":  self.d_df2_w + lay[f"L{l}.q_norm"][0],
        "k_norm":  self.d_df2_w + lay[f"L{l}.k_norm"][0],
        "ac_base": self.d_df2_w + lay[f"L{l}.ac_base"][0],
        "mc_base": self.d_df2_w + lay[f"L{l}.mc_base"][0],
        "k_ring":  self.d_df2_w + lay[f"L{l}.k_ring"][0],
        "v_ring":  self.d_df2_w + lay[f"L{l}.v_ring"][0],
      }
      for ptag, ksuf in df_projs:
        dl[ptag] = upload_qmat(f"L{l}.{ptag}", f"{lp}.{ksuf}", specs[(l, ptag)])
      self.df2["layers"].append(dl)

    self.ctx.synchronize()
    st.close()
    print(f"[Qwen3.8-27B] Quantized & loaded DFlash-2 ({self.df2_quant.upper()}, {total/1048576:.1f} MiB incl. 40 MiB SWA-2048) in {time.perf_counter()-t0:.1f}s", flush=True)

  # --------------------------------------------------------------------------
  # Recurrent State (48x GDN FP32) + 16x 256K Paged H32 KV Cache
  # --------------------------------------------------------------------------
  def _alloc_kv_and_state(self):
    tot, off = 0, {}
    def res(tag: str, nb: int) -> int:
      nonlocal tot
      o = tot
      tot += align256(nb)
      off[tag] = o
      return o

    # Resettable recurrent state [0 .. state_zero_bytes): 48x GDN conv + FP32 SSM states (150.0 MiB)
    for g in range(self.n_gdn):
      res(f"gdn_cs_{g}",  self.GDN_QKV * 3 * 4)            # 120 KiB
      res(f"gdn_ssm_{g}", self.GDN_NV * 128 * 128 * 4)     # 3.00 MiB
    self.state_zero_bytes = tot

    # 16 Full GQA Attention layers (HD=256, NKV=4)
    kp_sz = align256(self.max_pages * self.NKV * kv256_page_bytes(self.kb))
    vp_sz = align256(self.max_pages * self.NKV * kv256_page_bytes(self.vb))
    sk_sz = align256(self.n_sinks * self.NKV * self.HD * 2)
    for a in range(self.n_attn):
      res(f"kv_kp_{a}", kp_sz)
      res(f"kv_vp_{a}", vp_sz)
      res(f"kv_ks_{a}", sk_sz)
      res(f"kv_vs_{a}", sk_sz)

    self.kv_state_bytes = tot
    self.d_kv_state = self.ctx.malloc(tot)
    self.gdn_cs  = [self.d_kv_state + off[f"gdn_cs_{g}"]  for g in range(self.n_gdn)]
    self.gdn_ssm = [self.d_kv_state + off[f"gdn_ssm_{g}"] for g in range(self.n_gdn)]
    self.attn_kv = [{
      "kp": self.d_kv_state + off[f"kv_kp_{a}"],
      "vp": self.d_kv_state + off[f"kv_vp_{a}"],
      "ks": self.d_kv_state + off[f"kv_ks_{a}"],
      "vs": self.d_kv_state + off[f"kv_vs_{a}"],
    } for a in range(self.n_attn)]

  def _alloc_scratch(self):
    M = max(self.prefill_chunk, 128)
    tot, off = 0, {}
    def res(tag: str, nb: int) -> int:
      nonlocal tot
      o = tot
      tot += align256(nb)
      off[tag] = o
      return o

    res("emb_bf16_vram", M * self.H * 2)
    res("resid",         M * self.H * 4)
    res("x_norm",        M * self.H * 2)
    res("y_sub",         M * self.H * 4)

    # GDN scratch + per-layer FP32 verify staging (48 layers * (8*10240*4*2 + 8*48*4*2) = 30.1 MiB)
    res("gdn_qkv",     M * self.GDN_QKV * 4)
    res("gdn_qkv_s",   M * self.GDN_QKV * 4)
    res("gdn_z",       M * self.GDN_V * 4)
    res("gdn_a",       M * self.GDN_NV * 4)
    res("gdn_b",       M * self.GDN_NV * 4)
    res("gdn_oraw",    M * self.GDN_V * 4)
    res("gdn_of16",    M * self.GDN_V * 2)
    for g in range(self.n_gdn):
      res(f"gdn_stg_raw_{g}",  8 * self.GDN_QKV * 4)
      res(f"gdn_stg_silu_{g}", 8 * self.GDN_QKV * 4)
      res(f"gdn_stg_a_{g}",    8 * self.GDN_NV * 4)
      res(f"gdn_stg_b_{g}",    8 * self.GDN_NV * 4)

    # Full GQA Attention scratch (HD=256, NQ=24, NKV=4; supports pf_splits=3 for exact 36-SM waves!)
    res("attn_qg",     M * self.NQ * 2 * self.HD * 2)
    res("attn_qrot",   M * self.NQ * self.HD * 2)
    res("attn_g",      M * self.NQ * self.HD * 2)
    res("attn_k",      M * self.NKV * self.HD * 2)
    res("attn_v",      M * self.NKV * self.HD * 2)
    res("attn_o",      M * self.NQ * self.HD * 2)
    res("attn_po",     max(M * 3, 8 * 16, 32) * self.NQ * self.HD * 4)
    res("attn_ml",     max(M * 3, 8 * 16, 32) * self.NQ * 2 * 4)

    # Dense MLP scratch + Pre-Hadamard A_had buffer
    res("mlp_g",       M * self.I * 2)
    res("mlp_u",       M * self.I * 2)
    res("x_had",       M * self.I * 2)

    # LM Head + EXL3 locks & GEMV workspace (16 MiB locks -> safe up to ks=8, M=8, N=17408!)
    res("logits",      8 * self.VOCAB * 4)
    res("locks",       16 * 1024 * 1024)
    res("gemv_ws",     16 * 1024 * 1024)

    # DFlash-2 scratch
    res("df2_taps",    M * 5 * self.H * 2)
    res("df2_ctx_h",   M * self.H * 2)
    res("df2_mask_row",self.H * 4)
    res("df2_res",     8 * self.H * 4)
    res("df2_h16",     8 * self.H * 2)
    res("df2_h16_b",   8 * self.H * 2)
    res("df2_dyn",     8 * self.DF2_DYN_STRIDE * 2)
    res("df2_q",       8 * self.DF2_NQ * self.DF2_HD * 2)
    res("df2_k",       M * self.DF2_NKV * self.DF2_HD * 2)
    res("df2_v",       M * self.DF2_NKV * self.DF2_HD * 2)
    res("df2_o",       8 * self.DF2_NQ * self.DF2_HD * 2)
    res("df2_sub32",   8 * self.H * 4)
    res("df2_swa_po",  8 * self.DF2_NQ * 9 * self.DF2_HD * 4)
    res("df2_swa_ml",  8 * self.DF2_NQ * 9 * 2 * 4)
    res("df2_g",       8 * self.DF2_I * 2)
    res("df2_u",       8 * self.DF2_I * 2)
    res("df2_top_pv",  7 * 32 * 16 * 4)
    res("df2_top_pi",  7 * 32 * 16 * 4)
    res("df2_topv",    7 * 16 * 4)
    res("df2_topi",    7 * 16 * 4)
    res("df2_gate",    7 * self.DF2_SEL_RANK * 2)
    res("df2_pack",    8192)
    res("d_state_v",   256)
    res("out_ids_v",   256)
    res("gdn_ptrs",    8 * self.n_gdn * 8)

    self.scratch_bytes = tot
    self.d_scratch = self.ctx.malloc(tot)
    self.s = {k: self.d_scratch + o for k, o in off.items()}
    self.ctx.write_vram(self.s["locks"], bytes(65536))
    self.ctx.write_vram(self.s["gemv_ws"], bytes(65536))

    # Populate all-48 GDN commit pointer tables on GPU (2 launches commit ALL 48 layers!)
    gdn_layers = [ld for ld in self.layers if ld["type"] == "G"]
    ptr_arr = []
    for lst in [
      self.gdn_cs,
      [self.s[f"gdn_stg_raw_{g}"]  for g in range(self.n_gdn)],
      [self.s[f"gdn_stg_silu_{g}"] for g in range(self.n_gdn)],
      [self.s[f"gdn_stg_b_{g}"]    for g in range(self.n_gdn)],
      [self.s[f"gdn_stg_a_{g}"]    for g in range(self.n_gdn)],
      [ld["dtb"]  for ld in gdn_layers],
      [ld["expa"] for ld in gdn_layers],
      self.gdn_ssm,
    ]:
      ptr_arr.extend(lst)
    self.ctx.write_vram(self.s["gdn_ptrs"], struct.pack(f"<{len(ptr_arr)}Q", *ptr_arr))
    stride = self.n_gdn * 8
    self.gdn_cs_ptrs   = self.s["gdn_ptrs"] + 0 * stride
    self.gdn_raw_ptrs  = self.s["gdn_ptrs"] + 1 * stride
    self.gdn_silu_ptrs = self.s["gdn_ptrs"] + 2 * stride
    self.gdn_b_ptrs    = self.s["gdn_ptrs"] + 3 * stride
    self.gdn_a_ptrs    = self.s["gdn_ptrs"] + 4 * stride
    self.gdn_dtb_ptrs  = self.s["gdn_ptrs"] + 5 * stride
    self.gdn_ea_ptrs   = self.s["gdn_ptrs"] + 6 * stride
    self.gdn_ssm_ptrs  = self.s["gdn_ptrs"] + 7 * stride

    # Zero-copy mapped pinned slab: state (32 B) + toks (32 B) + out_ids (64 B) + emb_bf16[8, 5120] (80 KiB)!
    self.d_io_va, self.d_io_off = self.ctx.mapped_alloc(128 * 1024)
    self.d_io_state    = self.d_io_va
    self.d_io_toks     = self.d_io_va + 32
    self.d_out_ids     = self.d_io_va + 64
    self.d_io_emb_bf16 = self.d_io_va + 256
    self.d_state       = self.s["d_state_v"]

    # Hardware cost curve for Bayes-optimal k*(p) (calibrated live on 5060 Ti)
    self.vcd_cost_ms = [27.0, 27.4, 27.8, 28.2, 28.6, 29.0, 29.5]

  def _alloc_embed_cache(self):
    if self.embed_cache_n <= 0:
      self.embed_cache_bytes = 0
      self.d_embed_cache = 0
      return
    t0 = time.perf_counter()
    nb = align256(self.embed_cache_n * self.H * 2)
    self.embed_cache_bytes = nb
    self.d_embed_cache = self.ctx.malloc(nb)
    chunk_toks = 4096
    tmp_ids = np.empty(chunk_toks, dtype=np.int32)
    tmp_emb = np.empty((chunk_toks, self.H), dtype=np.uint16)
    for start in range(0, self.embed_cache_n, chunk_toks):
      cnt = min(chunk_toks, self.embed_cache_n - start)
      ids = tmp_ids[:cnt]
      ids[:] = np.arange(start, start + cnt, dtype=np.int32)
      emb = tmp_emb[:cnt]
      self.host.embed_gather_bf16(ids, emb)
      self.ctx.ace.h2d(self.d_embed_cache + start * self.H * 2, memoryview(emb).cast("B"))
    self.ctx.synchronize()
    print(f"[Qwen3.8-27B] Cached {self.embed_cache_n} BF16 token embeddings ({nb/1048576:.1f} MiB VRAM) in {time.perf_counter()-t0:.2f}s", flush=True)

  def reset_state(self):
    n_u32 = self.state_zero_bytes // 4
    self.ctx.launch(self.k_zero_u32, ((n_u32 + 255) // 256, 1, 1), (256, 1, 1), 0,
                    struct.pack("<Qi", self.d_kv_state, n_u32))
    self.ctx.synchronize()
    self.pos = 0
    self.df2_ctx_len = 0

  def _pack_state(self, pos0: int, total_seqlen: int, ov_full: int = 0,
                  n_acc: int = 0, df2_ctx_before: int = 0, df2_ctx_after: int = 0,
                  k_draft: int = 0, anchor: int = 0) -> bytes:
    return struct.pack("<iiiiiiii", pos0, total_seqlen, ov_full, n_acc, df2_ctx_before, df2_ctx_after, k_draft, anchor)

  def _read_out_ids(self, count: int) -> tuple[int, ...]:
    return struct.unpack(f"<{count}i", bytes(self.ctx.mapped_mv[self.d_io_off + 64 : self.d_io_off + 64 + count * 4]))

  def _use_mapped_emb(self, M: int) -> bool:
    # On native PCIe CUDA, mapped_mv is pinned host RAM (0.003 ms zero-h2d!).
    # On USB4 Chestnut, mapped_mv is uncached BAR1 MMIO (21 ms for 80 KiB!), so always use ace.h2d DMA (0.9 ms)!
    return (M <= 8) and (self.backend_name == "cuda")

  def _stage_embeddings(self, tok_ids, M: int, mapped: bool):
    arr = self._h_tok_buf[:M]
    arr[:] = tok_ids
    emb = self._h_emb_bf16[:M]
    self.host.embed_gather_bf16(arr, emb)
    raw = memoryview(emb).cast("B")
    if mapped:
      self.ctx.mapped_mv[self.d_io_off + 256 : self.d_io_off + 256 + len(raw)] = raw
    else:
      self.ctx.ace.h2d(self.s["emb_bf16_vram"], raw)

  def _launch_sync(self, tok_ids, M: int, st_bytes: bytes, g_va: int, mapped: bool | None = None):
    use_map = self._use_mapped_emb(M) if mapped is None else mapped
    self._stage_embeddings(tok_ids, M, mapped=use_map)
    self.ctx.mapped_mv[self.d_io_off : self.d_io_off + len(st_bytes)] = st_bytes
    self.ctx.graph_launch(g_va)
    self.ctx.synchronize()

  def _launch_d2h(self, tok_ids, M: int, st_bytes: bytes, g_va: int, d2h_va: int, d2h_n: int) -> bytes:
    self._stage_embeddings(tok_ids, M, mapped=self._use_mapped_emb(M))
    self.ctx.mapped_mv[self.d_io_off : self.d_io_off + len(st_bytes)] = st_bytes
    self.ctx.graph_launch(g_va)
    self.ctx.ace.d2h_arm(d2h_va, d2h_n, self.ctx.sem_va, self.ctx.sem_value)
    return self.ctx.ace.d2h_collect(timeout=20000)

  # --------------------------------------------------------------------------
  # Linear Dispatchers (EXL3 Dense Target + Coalesced W4A16/W8A16 DFlash-2)
  # --------------------------------------------------------------------------
  def _exl3_dense(self, proj, d_A: int, d_C: int, M: int, fp32_out: bool, ksplit: int = 0):
    va_tr, va_su, va_sv, K, N, bits, hk = proj

    # 1. Prefill M >= 64: Pre-Hadamarded M_TILE=192 / M_TILE=128 / M_TILE=64 Tensor-Core kernels!
    if M >= 64 and (bits, hk, fp32_out) in self.exl3_pm128:
      d_Ah = self.s["x_had"]
      self.ctx.launch(self.k_had128, (K // 128, (M + 1) // 2, 1), (32, 1, 1), 0,
                      struct.pack("<QQQii", d_A, va_su, d_Ah, M, K))
      pf_mode = getattr(self, "pf_mode", "m128")
      if pf_mode == "m192" and M >= 192 and (bits, hk, fp32_out) in self.exl3_pm192:
        k = self.exl3_pm192[(bits, hk, fp32_out)]
        smem = exl3_prehad_m192_smem_bytes(bits, hk)
        self.ctx.launch(k, ((N // 128) * ((M + 191) // 192), 1, 1), (256, 1, 1), smem,
                        struct.pack("<QQQiii4xQ", d_Ah, va_tr, d_C, M, K, N, va_sv))
      elif pf_mode == "m64" and (bits, hk, fp32_out) in self.exl3_pm64:
        k = self.exl3_pm64[(bits, hk, fp32_out)]
        smem = exl3_prehad_m64_smem_bytes(bits, hk)
        self.ctx.launch(k, ((N // 128) * ((M + 63) // 64), 1, 1), (256, 1, 1), smem,
                        struct.pack("<QQQiii4xQ", d_Ah, va_tr, d_C, M, K, N, va_sv))
      elif M >= 128:
        k = self.exl3_pm128[(bits, hk, fp32_out)]
        smem = exl3_prehad_m128_smem_bytes(bits, hk)
        self.ctx.launch(k, ((N // 128) * ((M + 127) // 128), 1, 1), (256, 1, 1), smem,
                        struct.pack("<QQQiii4xQ", d_Ah, va_tr, d_C, M, K, N, va_sv))
      else:
        k = self.exl3_pm64[(bits, hk, fp32_out)]
        smem = exl3_prehad_m64_smem_bytes(bits, hk)
        self.ctx.launch(k, ((N // 128) * ((M + 63) // 64), 1, 1), (256, 1, 1), smem,
                        struct.pack("<QQQiii4xQ", d_Ah, va_tr, d_C, M, K, N, va_sv))
      return

    # 2. Mid-batch M > 16: M_TILE=16 multi-tile split-K kernel (supports ALL bits including half-K!)
    if M > 16 and (bits, hk, fp32_out) in self.exl3_m16:
      k = self.exl3_m16[(bits, hk, fp32_out)]
      smem = exl3_smem_bytes(128, bits, hk)
      self.ctx.launch(k, ((N // 128) * ((M + 15) // 16), 1, 1), (128, 1, 1), smem,
                      struct.pack("<QQQiii4xQQQ", d_A, va_tr, d_C, M, K, N, self.s["locks"], va_su, va_sv))
      return

    # 3. M == 1 integer bits: fast Blackwell FP32 GEMV (wave-tuned ks!)
    use_gemv = (
      self.use_gemv and (not hk) and M == 1 and N <= 50000
      and ((bits, 1, fp32_out) in self.exl3_gemv)
    )
    if use_gemv:
      kfp = self.exl3_gemv[(bits, 1, fp32_out)]
      nb128, kc = N // 128, K // 128
      if ksplit > 0:
        ks = ksplit
      elif N >= 16384:
        ks = 4
      elif N >= 8192:
        ks = 6
      elif N >= 4096:
        ks = 6
      else:
        ks = max(1, min(kc, 144 // max(1, nb128)))
      ks = min(ks, kc)
      extra = (256 * 4) if bits <= 4 else (4 * 4 * (2 * 8 * bits) * 4)
      while ks < kc and (((kc + ks - 1) // ks) * 128 * 4 + extra) > 46080:
        ks += 1
      mkc = (kc + ks - 1) // ks
      sm = mkc * 128 * 4 + extra
      if sm <= 48128 and (ks * N * 4) < (15 * 1024 * 1024):
        self.ctx.launch(kfp, (nb128 * ks, 1, 1), (128, 1, 1), sm,
                        struct.pack("<QQQQQQQiii", d_A, va_tr, d_C, va_su, 0, va_sv, self.s["gemv_ws"], K, N, ks))
        return

    # 4. M <= 16: Pre-Hadamarded Split-K (Wave 2 RTX 5060 Ti 36-SM wave-aligned winner: ~300 GB/s!)
    tn = 256 if (N % 256 == 0 and N >= 5120 and (bits, hk, fp32_out, 256) in self.exl3_pm16) else 128
    if (bits, hk, fp32_out, tn) in self.exl3_pm16:
      d_Ah = self.s["x_had"]
      self.ctx.launch(self.k_had128, (K // 128, (M + 1) // 2, 1), (32, 1, 1), 0,
                      struct.pack("<QQQii", d_A, va_su, d_Ah, M, K))
      k = self.exl3_pm16[(bits, hk, fp32_out, tn)]
      ntiles = N // tn
      kc = K // 128
      if ksplit > 0:
        ks = ksplit
      elif N > 50000:
        ks = 1
      elif N >= 16384:
        ks = 1           # 68 CTAs, ZERO split-K global sync -> 356.9 GB/s (-0.99 ms)!
      elif N >= 12288:
        ks = min(kc, 3)  # 48 * 3 = 144 CTAs = EXACT 4.00 waves on 36 SMs!
      elif N >= 10240:
        ks = min(kc, 4)  # 40 * 4 = 160 CTAs -> 287.0 GB/s!
      elif N >= 6144:
        ks = min(kc, 3)  # 24 * 3 = 72 CTAs = EXACT 2.00 waves -> 305.3 GB/s (-0.22 ms)!
      elif N >= 5120:
        ks = min(kc, 9)  # 20 * 9 = 180 CTAs = EXACT 5.00 waves -> 344.7 GB/s!
      else:
        ks = max(1, min(kc, (72 + ntiles - 1) // ntiles))  # 2.00 waves for small N=1024 (k/v)!
      smem = exl3_prehad_m16_smem_bytes(tn, bits, hk)
      self.ctx.launch(k, (ntiles, 1, ks), (128, 1, 1), smem,
                      struct.pack("<QQQiii4xQQ", d_Ah, va_tr, d_C, M, K, N, self.s["locks"], va_sv))
      return

    # Fallback: legacy exl3_splitk
    tn = 256 if (N % 256 == 0 and N >= 16384 and (bits, hk, fp32_out, 256, 128) in self.exl3_sk) else 128
    k = self.exl3_sk[(bits, hk, fp32_out, tn, 128)]
    ntiles = N // tn
    kc = K // 128
    ks = ksplit if ksplit > 0 else (1 if N > 50000 else min(kc, 2 if N >= 8192 else 4))
    smem = exl3_smem_bytes(tn, bits, hk)
    self.ctx.launch(k, (ntiles, 1, ks), (128, 1, 1), smem,
                    struct.pack("<QQQiiiIQQQQ", d_A, va_tr, d_C, M, K, N, 0, self.s["locks"], va_su, 0, va_sv))

  def _df2_linear(self, qmat, d_A: int, d_C: int, M: int, fp32_out: bool):
    d_q, d_sc, K, N = qmat
    if self.df2_quant == "int4":
      k = self.k_w4_f32 if fp32_out else self.k_w4_f16
      self.ctx.launch(k, (N // 32, (M + 15) // 16, 1), (128, 1, 1), 0,
                      struct.pack("<QQQQiii", d_A, d_q, d_sc, d_C, M, K, N))
    else:
      k = self.k_w8_f32 if fp32_out else self.k_w8_f16
      self.ctx.launch(k, (N // 32, (M + 7) // 8, 1), (128, 1, 1), 0,
                      struct.pack("<QQQQiii", d_A, d_q, d_sc, d_C, M, K, N))

  # --------------------------------------------------------------------------
  # Forward Graph Emission (64-layer Qwen3.8-27B Target)
  # --------------------------------------------------------------------------
  def _emit_forward(self, M: int, compute_logits: bool, write_recurrent: bool, capture_taps: bool,
                    use_cached_ingress: bool = False, out_ids_va: int | None = None):
    s = self.s
    if use_cached_ingress and self.embed_cache_n > 0:
      self.ctx.launch(self.k_ingress_cached, ((self.H + 255) // 256, M, 1), (256, 1, 1), 0,
                      struct.pack("<QQQQQQii", self.d_embed_cache, s["emb_bf16_vram"],
                                  self.d_io_state, self.d_io_toks, self.d_state, s["resid"],
                                  self.H, self.embed_cache_n))
    else:
      emb_src = self.d_io_emb_bf16 if self._use_mapped_emb(M) else s["emb_bf16_vram"]
      self.ctx.launch(self.k_ingress, ((self.H + 255) // 256, M, 1), (256, 1, 1), 0,
                      struct.pack("<QQQQi", emb_src, self.d_io_state, self.d_state, s["resid"], self.H))

    # Identical split-K across M=1 and M=2..8 for 100% bit-exact parity!
    attn_splits = 16 if M <= 8 else (4 if M <= 32 else 2)

    pending_add = False
    for l in range(self.NL):
      ld = self.layers[l]

      # 1. Pre-attention (1+w) RMSNorm (fused with previous MLP residual add!)
      if pending_add:
        self.ctx.launch(self.k_add_rms1p, (M, 1, 1), (256, 1, 1), 0,
                        struct.pack("<QQQQif", s["resid"], s["y_sub"], ld["in_ln"], s["x_norm"], self.H, self.RMS_EPS))
        pending_add = False
      else:
        self.ctx.launch(self.k_rms1p, (M, 1, 1), (256, 1, 1), 0,
                        struct.pack("<QQQif", s["resid"], ld["in_ln"], s["x_norm"], self.H, self.RMS_EPS))

      if ld["type"] == "G":
        gi = ld["g_idx"]
        # QKV + Z + fused (a, b) projections
        self._exl3_dense(ld["qkv"], s["x_norm"], s["gdn_qkv"], M, fp32_out=True)
        self._exl3_dense(ld["z"],   s["x_norm"], s["gdn_z"],   M, fp32_out=True)
        a_dst = s["gdn_a"] if write_recurrent else s[f"gdn_stg_a_{gi}"]
        b_dst = s["gdn_b"] if write_recurrent else s[f"gdn_stg_b_{gi}"]
        self.ctx.launch(self.k_gdn_ab, (96, (M + 7) // 8, 1), (128, 1, 1), 0,
                        struct.pack("<QQQQQi", ld["wa"], ld["wb"], s["x_norm"], a_dst, b_dst, M))
        # Causal Conv1d (k=4) + SiLU
        raw_stg  = 0 if write_recurrent else s[f"gdn_stg_raw_{gi}"]
        silu_stg = 0 if write_recurrent else s[f"gdn_stg_silu_{gi}"]
        self.ctx.launch(self.k_gdn_conv, (40, 1, 1), (256, 1, 1), 0,
                        struct.pack("<QQQQQQii", s["gdn_qkv"], self.gdn_cs[gi], ld["convw"],
                                    s["gdn_qkv_s"], raw_stg, silu_stg, M, 1 if write_recurrent else 0))
        # Register-resident FP32 DeltaNet scan (48 heads x 4 col-blocks = 192 CTAs!)
        self.ctx.launch(self.k_gdn_delta, (48, 4, 1), (128, 1, 1), 0,
                        struct.pack("<QQQQQQQii", s["gdn_qkv_s"], b_dst, a_dst, ld["dtb"], ld["expa"],
                                    self.gdn_ssm[gi], s["gdn_oraw"], M, 1 if write_recurrent else 0))
        # Plain RMSNorm * SiLU(z) -> FP16 [M, 6144]
        self.ctx.launch(self.k_gdn_gate, (48, M, 1), (32, 1, 1), 0,
                        struct.pack("<QQQQif", s["gdn_oraw"], s["gdn_z"], ld["gnorm"], s["gdn_of16"], M, self.RMS_EPS))
        # out_proj -> y_sub (fused with post_attention_layernorm!)
        self._exl3_dense(ld["out"], s["gdn_of16"], s["y_sub"], M, fp32_out=True)

      else:
        ai = ld["a_idx"]
        kv = self.attn_kv[ai]
        # Q+Gate interleaved [M, 12288], K [M, 1024], V [M, 1024]
        self._exl3_dense(ld["q"], s["x_norm"], s["attn_qg"], M, fp32_out=False)
        self._exl3_dense(ld["k"], s["x_norm"], s["attn_k"],  M, fp32_out=False)
        self._exl3_dense(ld["v"], s["x_norm"], s["attn_v"],  M, fp32_out=False)
        # Deinterleave Q/Gate + (1+w) QK-Norm + 64-dim NeoX Partial RoPE + H32 Q-Rot
        self.ctx.launch(self.k_qk_rope, (self.NQ + self.NKV, M, 1), (64, 1, 1), 0,
                        struct.pack("<QQQQQQQiifff", s["attn_qg"], s["attn_k"], s["attn_qrot"], s["attn_g"],
                                    ld["qn"], ld["kn"], self.d_state, self.NQ, self.NKV,
                                    self.RMS_EPS, self.ROPE_THETA, self.SM_SCALE))
        # Store K/V into 32-token Hadamard-32 Paged KV cache (+ FP16 sinks)
        self.ctx.launch(self.k_kv_store, (self.NKV, M, 1), (64, 1, 1), 0,
                        struct.pack("<QQQQQQQiif", s["attn_k"], s["attn_v"], kv["kp"], kv["vp"],
                                    kv["ks"], kv["vs"], self.d_state, self.NKV, self.n_sinks, self.comp_a))
        # Zero-spill HD=256 Tensor-Core Paged FlashDecoding (M<=16) / 2x-rate FP16-TC 128-Query FlashAttention (M>=32)!
        if M >= 32:
          pf_splits = 3   # 24 * 3 = 72 CTAs/m128_blk = EXACT 2.00 waves on 36 SMs!
          self.ctx.launch(self.k_kv_pf128, (self.NQ, pf_splits, (M + 127) // 128), (256, 1, 1), 0,
                          struct.pack("<QQQQQQQQiiiiif", s["attn_qrot"], kv["kp"], kv["vp"], kv["ks"], kv["vs"],
                                      s["attn_po"], s["attn_ml"], self.d_state,
                                      M, self.NQ, self.NKV, self.n_sinks, pf_splits, self.comp_a))
          self.ctx.launch(self.k_kv_red, (self.NQ, M, 1), (64, 1, 1), 0,
                          struct.pack("<QQQQii", s["attn_po"], s["attn_ml"], s["attn_g"], s["attn_o"],
                                      self.NQ, pf_splits))
        else:
          self.ctx.launch(self.k_kv_attn, (self.NKV, attn_splits, (M + 7) // 8), (256, 1, 1), 0,
                          struct.pack("<QQQQQQQQiiiiif", s["attn_qrot"], kv["kp"], kv["vp"], kv["ks"], kv["vs"],
                                      s["attn_po"], s["attn_ml"], self.d_state,
                                      M, self.NQ, self.NKV, self.n_sinks, attn_splits, self.comp_a))
          self.ctx.launch(self.k_kv_red, (self.NQ, M, 1), (64, 1, 1), 0,
                          struct.pack("<QQQQii", s["attn_po"], s["attn_ml"], s["attn_g"], s["attn_o"],
                                      self.NQ, attn_splits))
        # o_proj -> y_sub
        self._exl3_dense(ld["o"], s["attn_o"], s["y_sub"], M, fp32_out=True)

      # 2. Fused residual add + post_attention_layernorm (1+w) -> Dense SwiGLU MLP
      self.ctx.launch(self.k_add_rms1p, (M, 1, 1), (256, 1, 1), 0,
                      struct.pack("<QQQQif", s["resid"], s["y_sub"], ld["pa_ln"], s["x_norm"], self.H, self.RMS_EPS))
      self._exl3_dense(ld["gate"], s["x_norm"], s["mlp_g"], M, fp32_out=False)
      self._exl3_dense(ld["up"],   s["x_norm"], s["mlp_u"], M, fp32_out=False)
      n_mlp = M * self.I
      self.ctx.launch(self.k_swiglu, ((n_mlp + 255) // 256, 1, 1), (256, 1, 1), 0,
                      struct.pack("<QQQi", s["mlp_g"], s["mlp_u"], s["mlp_g"], n_mlp))
      self._exl3_dense(ld["down"], s["mlp_g"], s["y_sub"], M, fp32_out=True)

      # Capture DFlash-2 tap AFTER layer completes!
      if capture_taps and l in self.DF2_TAPS:
        n_el = M * self.H
        self.ctx.launch(self.k_add_f32, ((n_el + 255) // 256, 1, 1), (256, 1, 1), 0,
                        struct.pack("<QQi", s["resid"], s["y_sub"], n_el))
        self.ctx.launch(self.k_df2_tap, ((n_el + 255) // 256, 1, 1), (256, 1, 1), 0,
                        struct.pack("<QQiiii", s["resid"], s["df2_taps"], M, self.H, self.DF2_TAPS[l], 5))
        pending_add = False
      else:
        pending_add = True

    if pending_add:
      n_el = M * self.H
      self.ctx.launch(self.k_add_f32, ((n_el + 255) // 256, 1, 1), (256, 1, 1), 0,
                      struct.pack("<QQi", s["resid"], s["y_sub"], n_el))

    if compute_logits:
      dst_ids = self.d_out_ids if out_ids_va is None else out_ids_va
      if M > 8:
        last_res = s["resid"] + (M - 1) * self.H * 4
        self.ctx.launch(self.k_rms1p, (1, 1, 1), (256, 1, 1), 0,
                        struct.pack("<QQQif", last_res, self.d_norm_f, s["x_norm"], self.H, self.RMS_EPS))
        self._exl3_dense(self.lm_head, s["x_norm"], s["logits"], 1, fp32_out=True, ksplit=1)
        self.ctx.launch(self.k_argmax, (1, 1, 1), (512, 1, 1), 0,
                        struct.pack("<QQii", s["logits"], dst_ids, self.VOCAB, self.VOCAB))
      else:
        self.ctx.launch(self.k_rms1p, (M, 1, 1), (256, 1, 1), 0,
                        struct.pack("<QQQif", s["resid"], self.d_norm_f, s["x_norm"], self.H, self.RMS_EPS))
        self._exl3_dense(self.lm_head, s["x_norm"], s["logits"], M, fp32_out=True, ksplit=1)
        self.ctx.launch(self.k_argmax, (M, 1, 1), (512, 1, 1), 0,
                        struct.pack("<QQii", s["logits"], dst_ids, self.VOCAB, self.VOCAB))

  # --------------------------------------------------------------------------
  # Non-Causal SWA-2048 DFlash-2 Context Append + Commit + Parallel Block Draft
  # --------------------------------------------------------------------------
  def _emit_df2_ctx_append(self, M: int):
    s = self.s
    self._df2_linear(self.df2["fc"], s["df2_taps"], s["df2_ctx_h"], M, fp32_out=False)
    self.ctx.launch(self.k_rmsplain_f16, (M, 1, 1), (256, 1, 1), 0,
                    struct.pack("<QQQif", s["df2_ctx_h"], self.df2["hidden_norm"], s["df2_ctx_h"], self.H, self.DF2_EPS))
    for l in range(self.DF2_NL):
      dl = self.df2["layers"][l]
      self._df2_linear(dl["k_proj"], s["df2_ctx_h"], s["df2_k"], M, fp32_out=False)
      self._df2_linear(dl["v_proj"], s["df2_ctx_h"], s["df2_v"], M, fp32_out=False)
      self.ctx.launch(self.k_df2_rope_ind, (self.DF2_NKV, M, 1), (64, 1, 1), 0,
                      struct.pack("<QQQiiff", s["df2_k"], dl["k_norm"], self.d_state, 4,
                                  self.DF2_NKV, self.DF2_EPS, self.DF2_ROPE_THETA))
      self.ctx.launch(self.k_df2_kv_wr_ind, (self.DF2_NKV, M, 1), (128, 1, 1), 0,
                      struct.pack("<QQQQQii", s["df2_k"], s["df2_v"], dl["k_ring"], dl["v_ring"],
                                  self.d_state, self.DF2_NKV, self.DF2_SWA))

  def _emit_df2_body(self, pack_out_ids_va: int = 0):
    s = self.s
    M = self.DF2_BLK  # 8
    swa_splits = 9    # 8 NKV * 9 splits = 72 CTAs = EXACT 2.00 waves on 36 SMs (GQA-4 fused TC!)
    for l in range(self.DF2_NL):
      dl = self.df2["layers"][l]
      self.ctx.launch(self.k_rmsplain, (M, 1, 1), (256, 1, 1), 0,
                      struct.pack("<QQQif", s["df2_res"], dl["in_ln"], s["df2_h16"], self.H, self.DF2_EPS))
      self._df2_linear(dl["ac_proj"], s["df2_h16"], s["df2_dyn"], M, fp32_out=False)
      self.ctx.launch(self.k_df2_cprep, ((self.H + 255) // 256, M, 1), (256, 1, 1), 0,
                      struct.pack("<QQQQiiii", s["df2_h16"], s["df2_dyn"], dl["ac_base"], s["df2_h16_b"],
                                  M, self.H, self.DF2_CONV_GROUP, self.DF2_DYN_STRIDE))
      self._df2_linear(dl["q_proj"], s["df2_h16_b"], s["df2_q"], M, fp32_out=False)
      self._df2_linear(dl["k_proj"], s["df2_h16_b"], s["df2_k"], M, fp32_out=False)
      self._df2_linear(dl["v_proj"], s["df2_h16_b"], s["df2_v"], M, fp32_out=False)
      self.ctx.launch(self.k_df2_rope_ind, (self.DF2_NQ, M, 1), (64, 1, 1), 0,
                      struct.pack("<QQQiiff", s["df2_q"], dl["q_norm"], self.d_state, 0,
                                  self.DF2_NQ, self.DF2_EPS, self.DF2_ROPE_THETA))
      self.ctx.launch(self.k_df2_rope_ind, (self.DF2_NKV, M, 1), (64, 1, 1), 0,
                      struct.pack("<QQQiiff", s["df2_k"], dl["k_norm"], self.d_state, 0,
                                  self.DF2_NKV, self.DF2_EPS, self.DF2_ROPE_THETA))
      self.ctx.launch(self.k_df2_attn_tc, (self.DF2_NKV, swa_splits, 1), (128, 1, 1), 0,
                      struct.pack("<QQQQQQQQiiiiif",
                                  s["df2_q"], s["df2_k"], s["df2_v"], dl["k_ring"], dl["v_ring"],
                                  s["df2_swa_po"], s["df2_swa_ml"], self.d_state,
                                  self.DF2_NQ, self.DF2_NKV, self.DF2_SWA, M, swa_splits, self.DF2_SM_SCALE))
      self.ctx.launch(self.k_df2_attn_rd, (self.DF2_NQ, M, 1), (32, 1, 1), 0,
                      struct.pack("<QQQii", s["df2_swa_po"], s["df2_swa_ml"], s["df2_o"], self.DF2_NQ, swa_splits))
      self._df2_linear(dl["o_proj"], s["df2_o"], s["df2_sub32"], M, fp32_out=True)
      self.ctx.launch(self.k_df2_cfin, ((self.H + 255) // 256, M, 1), (256, 1, 1), 0,
                      struct.pack("<QQQQiiii", s["df2_sub32"], s["df2_dyn"], dl["ac_base"], s["df2_res"],
                                  M, self.H, self.DF2_CONV_GROUP, self.DF2_DYN_STRIDE))

      self.ctx.launch(self.k_rmsplain, (M, 1, 1), (256, 1, 1), 0,
                      struct.pack("<QQQif", s["df2_res"], dl["pa_ln"], s["df2_h16"], self.H, self.DF2_EPS))
      self._df2_linear(dl["mc_proj"], s["df2_h16"], s["df2_dyn"], M, fp32_out=False)
      self.ctx.launch(self.k_df2_cprep, ((self.H + 255) // 256, M, 1), (256, 1, 1), 0,
                      struct.pack("<QQQQiiii", s["df2_h16"], s["df2_dyn"], dl["mc_base"], s["df2_h16_b"],
                                  M, self.H, self.DF2_CONV_GROUP, self.DF2_DYN_STRIDE))
      self._df2_linear(dl["gate"], s["df2_h16_b"], s["df2_g"], M, fp32_out=False)
      self._df2_linear(dl["up"],   s["df2_h16_b"], s["df2_u"], M, fp32_out=False)
      n_mlp = M * self.DF2_I
      self.ctx.launch(self.k_swiglu, ((n_mlp + 255) // 256, 1, 1), (256, 1, 1), 0,
                      struct.pack("<QQQi", s["df2_g"], s["df2_u"], s["df2_g"], n_mlp))
      self._df2_linear(dl["down"], s["df2_g"], s["df2_sub32"], M, fp32_out=True)
      self.ctx.launch(self.k_df2_cfin, ((self.H + 255) // 256, M, 1), (256, 1, 1), 0,
                      struct.pack("<QQQQiiii", s["df2_sub32"], s["df2_dyn"], dl["mc_base"], s["df2_res"],
                                  M, self.H, self.DF2_CONV_GROUP, self.DF2_DYN_STRIDE))

    self.ctx.launch(self.k_rmsplain, (M, 1, 1), (256, 1, 1), 0,
                    struct.pack("<QQQif", s["df2_res"], self.df2["norm"], s["df2_h16"], self.H, self.DF2_EPS))
    d_h_draft = s["df2_h16"] + self.H * 2
    self._exl3_dense(self.lm_head, d_h_draft, s["logits"], 7, fp32_out=True, ksplit=1)
    self.ctx.launch(self.k_df2_topk_s1, (32, 7, 1), (256, 1, 1), 0,
                    struct.pack("<QQQii", s["logits"], s["df2_top_pv"], s["df2_top_pi"], self.VOCAB, self.VOCAB))
    self.ctx.launch(self.k_df2_topk_s2, (7, 1, 1), (512, 1, 1), 0,
                    struct.pack("<QQQQ", s["df2_top_pv"], s["df2_top_pi"], s["df2_topv"], s["df2_topi"]))
    self.ctx.launch(self.k_df2_lin16, (self.DF2_SEL_RANK // 4, 1, 1), (128, 1, 1), 0,
                    struct.pack("<QQQiii", d_h_draft, self.df2["sel_hproj"], s["df2_gate"], 7, self.H, self.DF2_SEL_RANK))
    self.ctx.launch(self.k_df2_packbar1, (1, 1, 1), (256, 1, 1), 0,
                    struct.pack("<QQQQQii", s["df2_topv"], s["df2_topi"], s["df2_gate"], pack_out_ids_va, s["df2_pack"], 7, self.DF2_SEL_RANK))

  def _emit_commit_and_df2_draft(self):
    s = self.s
    M = self.DF2_BLK
    emb_src = self.d_io_emb_bf16 if self._use_mapped_emb(1) else s["emb_bf16_vram"]
    self.ctx.launch(self.k_ingress, ((self.H + 255) // 256, 1, 1), (256, 1, 1), 0,
                    struct.pack("<QQQQi", emb_src, self.d_io_state, self.d_state, s["df2_res"], self.H))
    n_mask_el = (M - 1) * self.H
    self.ctx.launch(self.k_df2_fill_mask, ((n_mask_el + 255) // 256, 1, 1), (256, 1, 1), 0,
                    struct.pack("<QQii", s["df2_res"], s["df2_mask_row"], M - 1, self.H))
    self.ctx.launch(self.k_gdn_conv_c48, (40, self.n_gdn, 1), (256, 1, 1), 0,
                    struct.pack("<QQQ", self.gdn_cs_ptrs, self.gdn_raw_ptrs, self.d_state))
    self.ctx.launch(self.k_gdn_delta_c48, (48, 4, self.n_gdn), (128, 1, 1), 0,
                    struct.pack("<QQQQQQQ", self.gdn_silu_ptrs, self.gdn_b_ptrs, self.gdn_a_ptrs,
                                self.gdn_dtb_ptrs, self.gdn_ea_ptrs, self.gdn_ssm_ptrs, self.d_state))
    self._emit_df2_ctx_append(8)
    self._emit_df2_body(pack_out_ids_va=0)

  def _emit_draft_only(self):
    s = self.s
    M = self.DF2_BLK
    emb_src = self.d_io_emb_bf16 if self._use_mapped_emb(1) else s["emb_bf16_vram"]
    self.ctx.launch(self.k_ingress, ((self.H + 255) // 256, 1, 1), (256, 1, 1), 0,
                    struct.pack("<QQQQi", emb_src, self.d_io_state, self.d_state, s["df2_res"], self.H))
    n_mask_el = (M - 1) * self.H
    self.ctx.launch(self.k_df2_fill_mask, ((n_mask_el + 255) // 256, 1, 1), (256, 1, 1), 0,
                    struct.pack("<QQii", s["df2_res"], s["df2_mask_row"], M - 1, self.H))
    self._emit_df2_body(pack_out_ids_va=0)

  def _emit_fused_vcd(self, M: int):
    """Wave 4: 1-Roundtrip Fused Verify(M) + Match + 48L GDN Commit + DF2 Ctx Append + 5L DF2 Draft!"""
    s = self.s
    self._emit_forward(M, compute_logits=True, write_recurrent=False, capture_taps=True,
                       use_cached_ingress=True, out_ids_va=s["out_ids_v"])
    self.ctx.launch(self.k_vcd_match, (1, 1, 1), (256, 1, 1), 0,
                    struct.pack("<QQQQQQii", self.d_embed_cache, s["df2_mask_row"],
                                self.d_io_toks, s["out_ids_v"], self.d_state, s["df2_res"],
                                self.H, self.embed_cache_n))
    self.ctx.launch(self.k_gdn_conv_c48, (40, self.n_gdn, 1), (256, 1, 1), 0,
                    struct.pack("<QQQ", self.gdn_cs_ptrs, self.gdn_raw_ptrs, self.d_state))
    self.ctx.launch(self.k_gdn_delta_c48, (48, 4, self.n_gdn), (128, 1, 1), 0,
                    struct.pack("<QQQQQQQ", self.gdn_silu_ptrs, self.gdn_b_ptrs, self.gdn_a_ptrs,
                                self.gdn_dtb_ptrs, self.gdn_ea_ptrs, self.gdn_ssm_ptrs, self.d_state))
    self._emit_df2_ctx_append(8)
    self._emit_df2_body(pack_out_ids_va=s["out_ids_v"])

  def _get_graph(self, key):
    if key in self.graphs:
      return self.graphs[key]
    assert not self.ctx.pending
    if key == "m1_base":
      self._emit_forward(1, compute_logits=True, write_recurrent=True, capture_taps=False)
    elif key == "m1":
      self._emit_forward(1, compute_logits=True, write_recurrent=True, capture_taps=self.has_df2)
      if self.has_df2:
        self._emit_df2_ctx_append(1)
    elif key[0] == "verify":
      _, M = key
      self._emit_forward(M, compute_logits=True, write_recurrent=False, capture_taps=True)
    elif key[0] == "fused_vcd":
      _, M = key
      self._emit_fused_vcd(M)
    elif key == "commit_draft":
      self._emit_commit_and_df2_draft()
    elif key == "draft_only":
      self._emit_draft_only()
    elif key[0] == "pf":
      _, M, do_df2, do_logits = key
      self._emit_forward(M, compute_logits=do_logits, write_recurrent=True, capture_taps=do_df2)
      if do_df2:
        self._emit_df2_ctx_append(M)
    else:
      raise ValueError(key)
    recs = self.ctx.pending
    self.ctx.pending = []
    va = self.ctx.graph_instantiate(recs)
    self.graphs[key] = va
    return va

  # --------------------------------------------------------------------------
  # High-level Execution APIs
  # --------------------------------------------------------------------------
  def prefill(self, token_ids: list[int], need_df2: bool = True) -> int:
    self.reset_state()
    n = len(token_ids)
    assert 0 < n < self.max_ctx
    C = self.prefill_chunk
    use_df2 = self.has_df2 and need_df2
    df2_start = max(0, n - self.DF2_SWA)

    pos = 0
    while pos < n:
      rem = n - pos
      if rem >= C: m = C
      elif rem >= 128 and C > 128: m = 128
      elif rem >= 64 and C > 64: m = 64
      elif rem >= 16: m = 16
      else: m = 1
      is_last = (pos + m == n)
      do_df2 = use_df2 and (pos + m > df2_start)
      st_bytes = self._pack_state(pos, pos + m, 0, m, pos, pos + m)
      if m == 1 and is_last:
        g = self._get_graph("m1" if do_df2 else "m1_base")
      else:
        g = self._get_graph(("pf", m, do_df2, is_last))
      self._launch_sync(token_ids[pos:pos + m], m, st_bytes, g)
      pos += m
      if do_df2:
        self.df2_ctx_len = pos

    self.pos = n
    return int(self._read_out_ids(1)[0])

  def step_m1(self, tok_id: int, update_df2: bool = False) -> int:
    st_bytes = self._pack_state(self.pos, self.pos + 1, 0, 1, self.pos, self.pos + 1)
    g = self._get_graph("m1" if (self.has_df2 and update_df2) else "m1_base")
    self._launch_sync([tok_id], 1, st_bytes, g)
    self.pos += 1
    if self.has_df2 and update_df2:
      self.df2_ctx_len = self.pos
    return int(self._read_out_ids(1)[0])

  def generate_base(self, token_ids: list[int], max_new_tokens: int = 128,
                    on_batch=None, cancel_ev=None, already_prefilled_anchor: int | None = None,
                    prefill_dt: float = 0.0) -> tuple[list[int], dict]:
    self._get_graph("m1_base")
    if already_prefilled_anchor is not None:
      nxt = already_prefilled_anchor
      t_pf = prefill_dt
    else:
      t0 = time.perf_counter()
      nxt = self.prefill(token_ids, need_df2=False)
      t_pf = time.perf_counter() - t0
    out = [nxt]
    if on_batch is not None and nxt not in self.STOP_IDS:
      on_batch([nxt])
    t_dec0 = time.perf_counter()
    while len(out) < max_new_tokens and nxt not in self.STOP_IDS and self.pos + 1 < self.max_ctx:
      if cancel_ev is not None and cancel_ev.is_set():
        return out, {"cancelled": True}
      nxt = self.step_m1(nxt, update_df2=False)
      out.append(nxt)
      if on_batch is not None and nxt not in self.STOP_IDS:
        on_batch([nxt])
    t_dec = time.perf_counter() - t_dec0
    gen_steps = max(0, len(out) - 1)
    return out, {
      "prompt_toks": len(token_ids),
      "prefill_s": t_pf,
      "prefill_tps": len(token_ids) / max(t_pf, 1e-6),
      "gen_toks": len(out),
      "decode_s": t_dec,
      "decode_tps": gen_steps / max(t_dec, 1e-6),
    }

  def _run_commit_draft(self, anchor_tok: int, n_acc: int, ctx_before: int, draft_only: bool = False) -> tuple[list[int], list[float]]:
    ctx_after = ctx_before + n_acc
    st_bytes = self._pack_state(ctx_after, ctx_after, 0, n_acc, ctx_before, ctx_after)
    g = self._get_graph("draft_only" if draft_only else "commit_draft")
    pack_bytes = 7 * 16 * 4 + 7 * 16 * 4 + 7 * self.DF2_SEL_RANK * 2  # 4480 B
    raw = self._launch_d2h([anchor_tok], 1, st_bytes, g, self.s["df2_pack"], pack_bytes)
    top_v = np.frombuffer(raw, dtype=np.float32, count=7 * 16, offset=0)
    top_i = np.frombuffer(raw, dtype=np.int32,   count=7 * 16, offset=7 * 16 * 4)
    gate  = np.frombuffer(raw, dtype=np.uint16,  count=7 * self.DF2_SEL_RANK, offset=2 * 7 * 16 * 4)
    self.host.df2_select(top_v, top_i, gate, anchor_tok, 7, self._h_draft_ids, self._h_draft_probs)
    return self._h_draft_ids.tolist(), self._h_draft_probs.tolist()

  def _run_fused_vcd(self, v_toks: list[int], k: int) -> tuple[np.ndarray, int, int, int, bytes]:
    vm = k + 1
    # Only upload rare uncached token embeddings (>= embed_cache_n) — 0 H2D on ~78-95% of rounds!
    for m_idx, tid in enumerate(v_toks):
      if tid < 0 or tid >= self.embed_cache_n:
        self._h_tok_buf[0] = tid
        emb1 = self._h_emb_bf16[:1]
        self.host.embed_gather_bf16(self._h_tok_buf[:1], emb1)
        self.ctx.ace.h2d(self.s["emb_bf16_vram"] + m_idx * self.H * 2, memoryview(emb1).cast("B"))
    st_bytes = self._pack_state(self.pos, self.pos + vm, 0, 0, self.df2_ctx_len, self.df2_ctx_len, k, 0)
    padded_toks = list(v_toks) + [0] * (8 - len(v_toks))
    hdr = st_bytes + struct.pack("<8i", *padded_toks)
    self.ctx.mapped_mv[self.d_io_off : self.d_io_off + 64] = hdr
    g = self._get_graph(("fused_vcd", vm))
    pack_bytes = 7 * 16 * 4 + 7 * 16 * 4 + 7 * self.DF2_SEL_RANK * 2 + 12 * 4  # 4528 B
    self.ctx.graph_launch(g)
    self.ctx.ace.d2h_arm(self.s["df2_pack"], pack_bytes, self.ctx.sem_va, self.ctx.sem_value)
    raw = self.ctx.ace.d2h_collect(timeout=20000)
    out_ids = np.frombuffer(raw, dtype=np.int32, count=12, offset=pack_bytes - 48)
    return out_ids, int(out_ids[8]), int(out_ids[9]), int(out_ids[10]), raw

  def _choose_draft_k(self, probs: list[float], tau: float) -> int:
    if tau < 0.0:
      best_k, best_tps = 1, -1.0
      surv, e_acc = 1.0, 1.0
      for j in range(7):
        surv *= probs[j]
        e_acc += surv
        tps = e_acc / self.vcd_cost_ms[j]
        if tps > best_tps:
          best_tps, best_k = tps, j + 1
      return best_k
    if tau == 0.0:
      return 7
    p_cum, k = 1.0, 0
    for j in range(7):
      p_cum *= probs[j]
      if p_cum >= tau:
        k = j + 1
      else:
        break
    return max(1, k)

  def generate_dflash2(self, token_ids: list[int], max_new_tokens: int = 128,
                       tau: float | None = None, fixed_k: int | None = None,
                       on_batch=None, cancel_ev=None,
                       already_prefilled_anchor: int | None = None, prefill_dt: float = 0.0) -> tuple[list[int], dict]:
    assert self.has_df2, "DFlash-2 not loaded"
    use_tau = self.dyn_tau if tau is None else float(tau)
    if fixed_k is not None:
      use_tau = 0.0

    use_fused = (self.embed_cache_n > 0)

    # Pre-instantiate hot graphs before timing
    self._get_graph("commit_draft")
    if use_fused:
      self._get_graph("draft_only")
    self._get_graph("m1")
    g_tag = "fused_vcd" if use_fused else "verify"
    if fixed_k is not None:
      self._get_graph((g_tag, fixed_k + 1))
    else:
      for vm in range(2, 9):
        self._get_graph((g_tag, vm))

    if already_prefilled_anchor is not None:
      anchor = already_prefilled_anchor
      t_pf = prefill_dt
    else:
      t0 = time.perf_counter()
      anchor = self.prefill(token_ids, need_df2=True)
      t_pf = time.perf_counter() - t0

    out = [anchor]
    if on_batch is not None and anchor not in self.STOP_IDS:
      on_batch([anchor])
    if anchor in self.STOP_IDS or max_new_tokens <= 1:
      return out, {
        "prompt_toks": len(token_ids), "prefill_s": t_pf, "prefill_tps": len(token_ids) / max(t_pf, 1e-6),
        "gen_toks": len(out), "decode_s": 1e-6, "decode_tps": 0.0, "rounds": 0, "al": 1.0,
      }

    t_dec0 = time.perf_counter()
    draft_ids, draft_probs = self._run_commit_draft(anchor, n_acc=0, ctx_before=self.df2_ctx_len)
    rounds, total_acc, total_k = 0, 0, 0
    t_ver_s, t_cd_s = 0.0, 0.0

    while len(out) < max_new_tokens and anchor not in self.STOP_IDS:
      if cancel_ev is not None and cancel_ev.is_set():
        return out, {"cancelled": True}
      rem_ctx = self.max_ctx - 1 - self.pos
      if rem_ctx <= 1:
        break
      rem_tok = max_new_tokens - len(out)
      k = fixed_k if fixed_k is not None else self._choose_draft_k(draft_probs, use_tau)
      k = max(1, min(k, 7, rem_ctx - 1, rem_tok))
      vm = k + 1
      v_toks = [anchor] + draft_ids[:k]

      if use_fused:
        tr0 = time.perf_counter()
        out_ids, n_acc, cache_hit, new_anchor, raw = self._run_fused_vcd(v_toks, k)
        t_ver_s += time.perf_counter() - tr0
        new_toks = [int(out_ids[j]) for j in range(n_acc)]
        emitted, hit_stop = [], False
        for tid in new_toks:
          out.append(tid)
          if tid in self.STOP_IDS:
            hit_stop = True
            break
          emitted.append(tid)
          if len(out) >= max_new_tokens:
            break
        if on_batch is not None and emitted:
          on_batch(emitted)
        self.pos += n_acc
        self.df2_ctx_len += n_acc
        anchor = new_anchor
        rounds += 1
        total_acc += n_acc
        total_k += k
        if hit_stop or len(out) >= max_new_tokens or self.pos + 2 >= self.max_ctx:
          break
        if cache_hit:
          top_v = np.frombuffer(raw, dtype=np.float32, count=7 * 16, offset=0)
          top_i = np.frombuffer(raw, dtype=np.int32,   count=7 * 16, offset=7 * 16 * 4)
          gate  = np.frombuffer(raw, dtype=np.uint16,  count=7 * self.DF2_SEL_RANK, offset=2 * 7 * 16 * 4)
          self.host.df2_select(top_v, top_i, gate, anchor, 7, self._h_draft_ids, self._h_draft_probs)
          draft_ids, draft_probs = self._h_draft_ids.tolist(), self._h_draft_probs.tolist()
        else:
          # Rare uncached anchor (~3%): GDN + DF2 ctx already committed; run lightweight draft_only!
          tc0 = time.perf_counter()
          draft_ids, draft_probs = self._run_commit_draft(anchor, n_acc=0, ctx_before=self.df2_ctx_len, draft_only=True)
          t_cd_s += time.perf_counter() - tc0
        continue

      # Fallback 2-roundtrip path (when embed_cache_n == 0)
      tv0 = time.perf_counter()
      st_v = self._pack_state(self.pos, self.pos + vm)
      g_v = self._get_graph(("verify", vm))
      self._launch_sync(v_toks, vm, st_v, g_v)
      t_out = self._read_out_ids(vm)
      t_ver_s += time.perf_counter() - tv0

      n_acc = 1
      for j in range(k):
        if t_out[j] == draft_ids[j]:
          n_acc += 1
        else:
          break

      new_toks = list(t_out[:n_acc])
      emitted = []
      hit_stop = False
      for tid in new_toks:
        out.append(tid)
        if tid in self.STOP_IDS:
          hit_stop = True
          break
        emitted.append(tid)
        if len(out) >= max_new_tokens:
          break
      if on_batch is not None and emitted:
        on_batch(emitted)

      ctx_before = self.df2_ctx_len
      self.pos += n_acc
      self.df2_ctx_len += n_acc
      anchor = int(t_out[n_acc - 1])
      rounds += 1
      total_acc += n_acc
      total_k += k

      if hit_stop or len(out) >= max_new_tokens or self.pos + 2 >= self.max_ctx:
        break

      tc0 = time.perf_counter()
      draft_ids, draft_probs = self._run_commit_draft(anchor, n_acc=n_acc, ctx_before=ctx_before)
      t_cd_s += time.perf_counter() - tc0

    t_dec = time.perf_counter() - t_dec0
    gen_steps = max(0, len(out) - 1)
    return out, {
      "prompt_toks": len(token_ids),
      "prefill_s": t_pf,
      "prefill_tps": len(token_ids) / max(t_pf, 1e-6),
      "gen_toks": len(out),
      "decode_s": t_dec,
      "decode_tps": gen_steps / max(t_dec, 1e-6),
      "rounds": rounds,
      "al": total_acc / max(rounds, 1),
      "avg_k": total_k / max(rounds, 1),
      "ver_ms": (t_ver_s / max(rounds, 1)) * 1000.0,
      "cd_ms": (t_cd_s / max(rounds - 1, 1)) * 1000.0,
    }


# ---------------------------------------------------------------------------
# CLI Benchmark, Parity Verification & Prefill Probe
# ---------------------------------------------------------------------------
def main():
  ap = argparse.ArgumentParser(description="Qwen/Qwen3.8-27B EXL3 + DFlash-2 Dual-Backend Runner")
  ap.add_argument("--model-dir", type=Path, default=default_model_dir())
  ap.add_argument("--draft-dir", type=Path, default=default_dflash_dir())
  ap.add_argument("--backend", default="auto", choices=["auto", "cuda", "usb"])
  ap.add_argument("--device", type=int, default=0)
  ap.add_argument("--kv", default="k4v3", choices=list(Qwen38Runner.KV_MODES.keys()))
  ap.add_argument("--max-ctx", type=int, default=262144)
  ap.add_argument("--df2-quant", default="int4", choices=["int4", "int8"])
  ap.add_argument("--tap-shift", type=int, default=0)
  ap.add_argument("--no-dflash", action="store_true")
  ap.add_argument("--tau", type=float, default=0.0, help="0.0=fixed k=7, >0=cum:tau, <0=Bayes-optimal")
  ap.add_argument("--fixed-k", type=int, default=None)
  ap.add_argument("--max-tokens", type=int, default=256)
  ap.add_argument("--prompt", default="Prove that there are infinitely many prime numbers and then write a clean Python implementation of the Sieve of Eratosthenes.")
  ap.add_argument("--no-think", action="store_true")
  ap.add_argument("--verify-parity", action="store_true", help="Compare Base M=1 vs DFlash-2 token-by-token")
  ap.add_argument("--bench-prefill", type=int, default=0, help="Run cold prefill benchmark of N tokens")
  args = ap.parse_args()

  r = Qwen38Runner(
    model_dir=args.model_dir,
    dflash_dir=None if args.no_dflash else args.draft_dir,
    kv_mode=args.kv,
    max_ctx=args.max_ctx,
    use_dflash=not args.no_dflash,
    df2_quant=args.df2_quant,
    tap_shift=args.tap_shift,
    dyn_tau=args.tau,
    backend=args.backend,
    device_id=args.device,
  )

  if args.bench_prefill > 0:
    N = args.bench_prefill
    # Warm up pf graphs first
    _ = r.prefill([100] * 128, need_df2=not args.no_dflash)
    toks = ([100, 200, 300, 400] * ((N // 4) + 1))[:N]
    t0 = time.perf_counter()
    nxt = r.prefill(toks, need_df2=not args.no_dflash)
    dt = time.perf_counter() - t0
    print(f"[Prefill Bench] N={N} tokens | {dt:.2f}s | {N/dt:.1f} tok/s | next_tok={nxt}", flush=True)
    return

  if args.no_think:
    prompt_str = f"<|im_start|>user\n{args.prompt}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
  else:
    prompt_str = f"<|im_start|>user\n{args.prompt}<|im_end|>\n<|im_start|>assistant\n<think>\n"
  prompt_ids = r.tok.encode(prompt_str, add_special_tokens=False).ids

  if args.verify_parity:
    print(f"\n=== Parity Check (Base M=1 vs DFlash-2, {args.max_tokens} toks) ===", flush=True)
    out_b, sb = r.generate_base(prompt_ids, max_new_tokens=args.max_tokens)
    print(f"[Base M=1]  {sb['gen_toks']} toks | {sb['decode_tps']:.1f} tok/s | pf={sb['prefill_tps']:.0f} tok/s", flush=True)
    out_d, sd = r.generate_dflash2(prompt_ids, max_new_tokens=args.max_tokens, tau=args.tau, fixed_k=args.fixed_k)
    print(f"[DFlash-2]  {sd['gen_toks']} toks | {sd['decode_tps']:.1f} tok/s | AL={sd['al']:.2f} | ver={sd['ver_ms']:.2f}ms cd={sd['cd_ms']:.2f}ms", flush=True)
    mism = next((i for i, (a, b) in enumerate(zip(out_b, out_d)) if a != b), None)
    exact = (out_b == out_d)
    print(f"[Parity]    EXACT={exact} | len_b={len(out_b)} len_d={len(out_d)} | first_diff={mism}", flush=True)
    print("\n--- Output preview ---\n" + r.tok.decode(out_d[:200], skip_special_tokens=False))
    if not exact:
      sys.exit(2)
    return

  if r.has_df2:
    out, st = r.generate_dflash2(prompt_ids, max_new_tokens=args.max_tokens, tau=args.tau, fixed_k=args.fixed_k)
    print(f"[DFlash-2]  {st['gen_toks']} toks | {st['decode_tps']:.1f} tok/s | pf={st['prefill_tps']:.0f} tok/s | "
          f"AL={st['al']:.2f} | avg_k={st['avg_k']:.2f} | ver={st['ver_ms']:.2f}ms cd={st['cd_ms']:.2f}ms", flush=True)
  else:
    out, st = r.generate_base(prompt_ids, max_new_tokens=args.max_tokens)
    print(f"[Base M=1]  {st['gen_toks']} toks | {st['decode_tps']:.1f} tok/s | pf={st['prefill_tps']:.0f} tok/s", flush=True)
  print("\n" + r.tok.decode(out, skip_special_tokens=False))


if __name__ == "__main__":
  main()
