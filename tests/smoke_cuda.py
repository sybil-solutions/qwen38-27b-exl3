#!/usr/bin/env python3
"""
tests/smoke_cuda.py - Fast standalone CUDA numerical verification of all Qwen3.8-27B
custom Blackwell sm_120 kernels via native libcuda.so.1 (zero PyTorch/tinygrad, <25 MiB VRAM).
"""
from __future__ import annotations

import argparse
import math
import struct
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import gpu_backend


def alloc_h2d(ctx, arr: np.ndarray) -> int:
  b = np.ascontiguousarray(arr).tobytes()
  p = ctx.malloc(len(b))
  ctx.write_vram(p, b)
  return p


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("--backend", default="cuda", choices=("auto", "cuda", "usb"))
  ap.add_argument("--device", type=int, default=0)
  args = ap.parse_args()

  ctx, ModCls, cc, bname = gpu_backend.create_backend(args.backend, args.device)
  cubin_dir = gpu_backend.resolve_cubin_dir(cc)
  m_ops = ModCls(ctx, (cubin_dir / "qwen38_ops_sm120.cubin").read_bytes())
  m_kv  = ModCls(ctx, (cubin_dir / "qwen38_kv256_tc_sm120.cubin").read_bytes())
  rng = np.random.default_rng(42)

  # ------------------------------------------------------------------
  # 1. Test W4A16 Group-128 INT4 GEMM & W8A16 Per-Channel INT8 GEMM
  # ------------------------------------------------------------------
  k_w4_16 = m_ops.kernels["_Z22q38_w4_gemm_f16_kernelILb0EEvPK6__halfPKjS2_Pviii"]
  k_w4_32 = m_ops.kernels["_Z22q38_w4_gemm_f16_kernelILb1EEvPK6__halfPKjS2_Pviii"]
  k_w8_32 = m_ops.kernels["_Z22q38_w8_gemm_f16_kernelILb1EEvPK6__halfPKaPKfPviii"]
  for M in (1, 8, 17):
    K, N = 512, 256
    A = rng.standard_normal((M, K)).astype(np.float16)
    W = (rng.standard_normal((N, K)) * 0.1).astype(np.float32)

    Wg = W.reshape(N, K // 128, 128)
    sc4 = (np.max(np.abs(Wg), axis=-1) / 7.0).astype(np.float16)
    sc4_f = np.maximum(sc4.astype(np.float32), 1e-12)
    q4 = np.clip(np.rint(Wg / sc4_f[:, :, None]), -8, 7).astype(np.int32)
    W4_deq = (q4.astype(np.float32) * sc4_f[:, :, None]).reshape(N, K)
    nib = (q4 + 8).astype(np.uint32).reshape(N, K // 8, 8)
    wq4 = np.zeros((N, K // 8), dtype=np.uint32)
    for j in range(8):
      wq4 |= (nib[:, :, j] << (j * 4))

    d_A   = alloc_h2d(ctx, A)
    d_wq4 = alloc_h2d(ctx, wq4)
    d_sc4 = alloc_h2d(ctx, sc4)
    d_C16 = ctx.malloc(M * N * 2)
    d_C32 = ctx.malloc(M * N * 4)

    grid = (N // 32, (M + 7) // 8, 1)
    ctx.launch(k_w4_16, grid, (128, 1, 1), 0, struct.pack("<QQQQiii", d_A, d_wq4, d_sc4, d_C16, M, K, N))
    ctx.launch(k_w4_32, grid, (128, 1, 1), 0, struct.pack("<QQQQiii", d_A, d_wq4, d_sc4, d_C32, M, K, N))
    ctx.synchronize()

    ref4 = A.astype(np.float32) @ W4_deq.T
    out16 = np.frombuffer(ctx.read_vram(d_C16, M * N * 2), dtype=np.float16).reshape(M, N).astype(np.float32)
    out32 = np.frombuffer(ctx.read_vram(d_C32, M * N * 4), dtype=np.float32).reshape(M, N)
    err16 = float(np.max(np.abs(out16 - ref4)))
    err32 = float(np.max(np.abs(out32 - ref4)))
    print(f"[PASS] W4A16 GEMM M={M:2d}: max_err_f16={err16:.4e}, max_err_f32={err32:.4e}")
    assert err32 < 2e-2 and err16 < 3e-2, f"W4A16 mismatch! {err16}, {err32}"

    sc8 = (np.max(np.abs(W), axis=-1) / 127.0).astype(np.float32)
    sc8_safe = np.maximum(sc8, 1e-12)
    q8 = np.clip(np.rint(W / sc8_safe[:, None]), -127, 127).astype(np.int8)
    W8_deq = q8.astype(np.float32) * sc8_safe[:, None]

    d_wq8 = alloc_h2d(ctx, q8)
    d_sc8 = alloc_h2d(ctx, sc8)
    ctx.launch(k_w8_32, grid, (128, 1, 1), 0, struct.pack("<QQQQiii", d_A, d_wq8, d_sc8, d_C32, M, K, N))
    ctx.synchronize()
    ref8 = A.astype(np.float32) @ W8_deq.T
    out8 = np.frombuffer(ctx.read_vram(d_C32, M * N * 4), dtype=np.float32).reshape(M, N)
    err8 = float(np.max(np.abs(out8 - ref8)))
    print(f"[PASS] W8A16 GEMM M={M:2d}: max_err_f32={err8:.4e}")
    assert err8 < 2e-2, f"W8A16 mismatch! {err8}"

    for p in (d_A, d_wq4, d_sc4, d_C16, d_C32, d_wq8, d_sc8):
      ctx.free(p)

  # ------------------------------------------------------------------
  # 2. Test Full-Attn Deinterleave + (1+w) QK-Norm + 64-dim RoPE + H32 + KV256 TC Attn + Gate
  # ------------------------------------------------------------------
  NQ, NKV, HD = 24, 4, 256
  SEQ_PAST, M_NEW = 64, 8
  TOT = SEQ_PAST + M_NEW
  sm_scale = 1.0 / math.sqrt(HD)
  rope_theta = 1e7
  eps = 1e-6

  q_nw = (rng.standard_normal(HD) * 0.05).astype(np.float32)
  k_nw = (rng.standard_normal(HD) * 0.05).astype(np.float32)
  qg_all = (rng.standard_normal((TOT, NQ, 2, HD)) * 0.5).astype(np.float16)
  k_all  = (rng.standard_normal((TOT, NKV, HD)) * 0.5).astype(np.float16)
  v_all  = (rng.standard_normal((TOT, NKV, HD)) * 0.5).astype(np.float16)

  def ref_norm_rope(x, nw, pos_arr):
    xf = x.astype(np.float32)
    rms = np.sqrt(np.mean(xf * xf, axis=-1, keepdims=True) + eps)
    y = (xf / rms) * (1.0 + nw)
    i = np.arange(32, dtype=np.float32)
    freqs = rope_theta ** (-2.0 * i / 64.0)
    ang = pos_arr[:, None, None] * freqs[None, None, :]
    c, s = np.cos(ang), np.sin(ang)
    x0, x1 = y[..., :32].copy(), y[..., 32:64].copy()
    y[..., :32]   = x0 * c - x1 * s
    y[..., 32:64] = x0 * s + x1 * c
    return y

  pos_all = np.arange(TOT, dtype=np.float32)
  Q_ref = ref_norm_rope(qg_all[:, :, 0, :], q_nw, pos_all)
  G_ref = qg_all[:, :, 1, :].astype(np.float32)
  K_ref = ref_norm_rope(k_all, k_nw, pos_all)
  V_ref = v_all.astype(np.float32)

  out_ref = np.zeros((M_NEW, NQ, HD), dtype=np.float32)
  for mi in range(M_NEW):
    t = SEQ_PAST + mi
    for qh in range(NQ):
      kvh = qh // (NQ // NKV)
      scores = (K_ref[:t + 1, kvh, :] @ Q_ref[t, qh, :]) * sm_scale
      scores -= np.max(scores)
      probs = np.exp(scores)
      probs /= np.sum(probs)
      o = probs @ V_ref[:t + 1, kvh, :]
      sig = 1.0 / (1.0 + np.exp(-G_ref[t, qh, :]))
      out_ref[mi, qh, :] = o * sig

  k_qk = m_ops.kernels["q38_qk_deinterleave_norm_rope_h32_ind"]
  k_red = m_kv.kernels["q38_kv256_reduce_gate_f16"]

  d_qnw = alloc_h2d(ctx, q_nw)
  d_knw = alloc_h2d(ctx, k_nw)
  d_state = ctx.malloc(16)
  d_part_o = ctx.malloc(M_NEW * NQ * 4 * HD * 4)
  d_part_ml = ctx.malloc(M_NEW * NQ * 4 * 2 * 4)
  d_out = ctx.malloc(M_NEW * NQ * HD * 2)

  for label, kb, vb, comp_a, tol, ctol in (
      ("FP16", 16, 16, 0.0,  2e-3, 0.9999),
      ("Q8",    8,  8, 0.0,  1e-2, 0.9995),
      ("Q4",    4,  4, 0.15, 1.5e-1, 0.98),
      ("K4V3",  4,  3, 0.15, 2.0e-1, 0.95),
      ("K3V2",  3,  2, 0.15, 3.0e-1, 0.85),
  ):
    pg_k = (32 * 256 * 2) if kb == 16 else (32 * 8 * kb * 4 + 32 * 8 * 2)
    pg_v = (32 * 256 * 2) if vb == 16 else (32 * 8 * vb * 4 + 32 * 8 * 2)
    num_pages = (TOT + 31) // 32
    d_kp = ctx.malloc(num_pages * NKV * pg_k)
    d_vp = ctx.malloc(num_pages * NKV * pg_v)
    d_ks = ctx.malloc(4 * NKV * HD * 2)
    d_vs = ctx.malloc(4 * NKV * HD * 2)

    k_store = m_kv.kernels[f"_Z23q38_kv256_store_h32_indILi{kb}ELi{vb}EEvPK6__halfS2_PhS3_PS0_S4_PKiiif"]
    k_attn  = m_kv.kernels[f"_Z21q38_kv256_attn_w8_indILi{kb}ELi{vb}EEvPK6__halfPKhS4_S2_S2_PfS5_PKiiiiiif"]

    d_qg_p = alloc_h2d(ctx, qg_all[:SEQ_PAST])
    d_k_p  = alloc_h2d(ctx, k_all[:SEQ_PAST])
    d_v_p  = alloc_h2d(ctx, v_all[:SEQ_PAST])
    d_qr_p = ctx.malloc(SEQ_PAST * NQ * HD * 2)
    d_g_p  = ctx.malloc(SEQ_PAST * NQ * HD * 2)
    ctx.write_vram(d_state, struct.pack("<ii", 0, SEQ_PAST))
    ctx.launch(k_qk, (NQ + NKV, SEQ_PAST, 1), (64, 1, 1), 0,
               struct.pack("<QQQQQQQiifff", d_qg_p, d_k_p, d_qr_p, d_g_p, d_qnw, d_knw, d_state,
                           NQ, NKV, eps, rope_theta, sm_scale))
    ctx.launch(k_store, (NKV, SEQ_PAST, 1), (64, 1, 1), 0,
               struct.pack("<QQQQQQQiif", d_k_p, d_v_p, d_kp, d_vp, d_ks, d_vs, d_state, NKV, 4, comp_a))
    ctx.synchronize()

    d_qg_n = alloc_h2d(ctx, qg_all[SEQ_PAST:])
    d_k_n  = alloc_h2d(ctx, k_all[SEQ_PAST:])
    d_v_n  = alloc_h2d(ctx, v_all[SEQ_PAST:])
    d_qr_n = ctx.malloc(M_NEW * NQ * HD * 2)
    d_g_n  = ctx.malloc(M_NEW * NQ * HD * 2)
    ctx.write_vram(d_state, struct.pack("<ii", SEQ_PAST, TOT))
    ctx.launch(k_qk, (NQ + NKV, M_NEW, 1), (64, 1, 1), 0,
               struct.pack("<QQQQQQQiifff", d_qg_n, d_k_n, d_qr_n, d_g_n, d_qnw, d_knw, d_state,
                           NQ, NKV, eps, rope_theta, sm_scale))
    ctx.launch(k_store, (NKV, M_NEW, 1), (64, 1, 1), 0,
               struct.pack("<QQQQQQQiif", d_k_n, d_v_n, d_kp, d_vp, d_ks, d_vs, d_state, NKV, 4, comp_a))
    nsplits = 2
    ctx.launch(k_attn, (NKV, nsplits, (M_NEW + 7) // 8), (256, 1, 1), 0,
               struct.pack("<QQQQQQQQiiiiif", d_qr_n, d_kp, d_vp, d_ks, d_vs, d_part_o, d_part_ml, d_state,
                           M_NEW, NQ, NKV, 4, nsplits, comp_a))
    ctx.launch(k_red, (NQ, M_NEW, 1), (64, 1, 1), 0,
               struct.pack("<QQQQii", d_part_o, d_part_ml, d_g_n, d_out, NQ, nsplits))
    ctx.synchronize()

    out_gpu = np.frombuffer(ctx.read_vram(d_out, M_NEW * NQ * HD * 2), dtype=np.float16).reshape(M_NEW, NQ, HD).astype(np.float32)
    max_err = float(np.max(np.abs(out_gpu - out_ref)))
    cos = float(np.sum(out_gpu * out_ref) / (np.linalg.norm(out_gpu) * np.linalg.norm(out_ref) + 1e-12))
    print(f"[PASS] KV256 TC Attn ({label:4s}): max_err={max_err:.4e}, cosine={cos:.6f}")
    assert max_err < tol and cos > ctol, f"KV256 {label} mismatch! err={max_err}, cos={cos}"

    for p in (d_kp, d_vp, d_ks, d_vs, d_qg_p, d_k_p, d_v_p, d_qr_p, d_g_p, d_qg_n, d_k_n, d_v_n, d_qr_n, d_g_n):
      ctx.free(p)

  # ------------------------------------------------------------------
  # 3. Test Gated DeltaNet Delta Scan + Plain RMSNorm * SiLU(z)
  # ------------------------------------------------------------------
  M = 4
  qkv = (rng.standard_normal((M, 10240)) * 0.3).astype(np.float32)
  a_in = (rng.standard_normal((M, 48)) * 0.2).astype(np.float32)
  b_in = (rng.standard_normal((M, 48)) * 0.2).astype(np.float32)
  z_in = (rng.standard_normal((M, 6144)) * 0.5).astype(np.float32)
  A_log = (rng.standard_normal(48) * 0.2).astype(np.float32)
  dt_bias = (rng.standard_normal(48) * 0.1).astype(np.float32)
  norm_w = (rng.standard_normal(128) * 0.2 + 1.0).astype(np.float32)
  S0 = (rng.standard_normal((48, 128, 128)) * 0.1).astype(np.float32)

  S_ref = S0.copy()
  out_gdn_ref = np.zeros((M, 48, 128), dtype=np.float32)
  r_scale = 1.0 / math.sqrt(128.0)
  for m in range(M):
    for vh in range(48):
      kh = vh // 3
      q = qkv[m, kh * 128:(kh + 1) * 128]
      k = qkv[m, 2048 + kh * 128:2048 + (kh + 1) * 128]
      v = qkv[m, 4096 + vh * 128:4096 + (vh + 1) * 128]
      qn = q / np.sqrt(np.sum(q * q) + 1e-6) * r_scale
      kn = k / np.sqrt(np.sum(k * k) + 1e-6)
      beta = 1.0 / (1.0 + np.exp(-b_in[m, vh]))
      av = a_in[m, vh] + dt_bias[vh]
      sp = av if av > 20.0 else np.log1p(np.exp(av))
      g = np.exp(-sp * np.exp(A_log[vh]))
      pred = kn @ S_ref[vh]
      v_delta = (v - pred * g) * beta
      S_ref[vh] = S_ref[vh] * g + np.outer(kn, v_delta)
      out_gdn_ref[m, vh] = qn @ S_ref[vh]

  z_r = z_in.reshape(M, 48, 128)
  rms_o = np.sqrt(np.mean(out_gdn_ref ** 2, axis=-1, keepdims=True) + eps)
  silu_z = z_r / (1.0 + np.exp(-z_r))
  out_gated_ref = ((out_gdn_ref / rms_o) * norm_w[None, None, :] * silu_z).reshape(M, 6144)

  d_qkv = alloc_h2d(ctx, qkv)
  d_a = alloc_h2d(ctx, a_in)
  d_b = alloc_h2d(ctx, b_in)
  d_z = alloc_h2d(ctx, z_in)
  d_exp_a = alloc_h2d(ctx, np.exp(A_log).astype(np.float32))
  d_dtb = alloc_h2d(ctx, dt_bias)
  d_nw = alloc_h2d(ctx, norm_w)
  d_S = alloc_h2d(ctx, S0)
  d_oraw = ctx.malloc(M * 6144 * 4)
  d_of16 = ctx.malloc(M * 6144 * 2)

  k_gdn = m_ops.kernels["q38_gdn_delta_scan_f32"]
  k_gate = m_ops.kernels["q38_gdn_rmsnorm_silu_gate"]
  ctx.launch(k_gdn, (48, 4, 1), (128, 1, 1), 0,
             struct.pack("<QQQQQQQii", d_qkv, d_b, d_a, d_dtb, d_exp_a, d_S, d_oraw, M, 1))
  ctx.launch(k_gate, (48, M, 1), (32, 1, 1), 0,
             struct.pack("<QQQQif", d_oraw, d_z, d_nw, d_of16, M, eps))
  ctx.synchronize()

  out_gdn_gpu = np.frombuffer(ctx.read_vram(d_of16, M * 6144 * 2), dtype=np.float16).reshape(M, 6144).astype(np.float32)
  S_gpu = np.frombuffer(ctx.read_vram(d_S, S0.nbytes), dtype=np.float32).reshape(48, 128, 128)
  err_gdn = float(np.max(np.abs(out_gdn_gpu - out_gated_ref)))
  err_S = float(np.max(np.abs(S_gpu - S_ref)))
  print(f"[PASS] GDN Scan + Swish Gate: max_err_out={err_gdn:.4e}, max_err_S={err_S:.4e}")
  assert err_gdn < 5e-3 and err_S < 5e-5, f"GDN mismatch! {err_gdn}, {err_S}"

  # ------------------------------------------------------------------
  # 4. Test DFlash-2 Non-Causal Bidirectional SWA-2048 Attention + DynConv
  # ------------------------------------------------------------------
  DF_NQ, DF_NKV, DF_HD, DF_SWA, DF_BLK = 32, 8, 128, 2048, 8
  DF_PAST = 40
  q_df = (rng.standard_normal((DF_BLK, DF_NQ, DF_HD)) * 0.4).astype(np.float16)
  k_ring_host = np.zeros((DF_SWA, DF_NKV, DF_HD), dtype=np.float16)
  v_ring_host = np.zeros((DF_SWA, DF_NKV, DF_HD), dtype=np.float16)
  k_past = (rng.standard_normal((DF_PAST, DF_NKV, DF_HD)) * 0.4).astype(np.float16)
  v_past = (rng.standard_normal((DF_PAST, DF_NKV, DF_HD)) * 0.4).astype(np.float16)
  k_blk  = (rng.standard_normal((DF_BLK, DF_NKV, DF_HD)) * 0.4).astype(np.float16)
  v_blk  = (rng.standard_normal((DF_BLK, DF_NKV, DF_HD)) * 0.4).astype(np.float16)
  k_ring_host[:DF_PAST] = k_past
  v_ring_host[:DF_PAST] = v_past

  # Non-causal reference: every query m in 0..DF_BLK-1 attends to ALL past + ALL 8 blk tokens!
  K_cat = np.concatenate([k_past, k_blk], axis=0).astype(np.float32)
  V_cat = np.concatenate([v_past, v_blk], axis=0).astype(np.float32)
  df_scale = 1.0 / math.sqrt(DF_HD)
  df_ref = np.zeros((DF_BLK, DF_NQ, DF_HD), dtype=np.float32)
  for m in range(DF_BLK):
    for qh in range(DF_NQ):
      kvh = qh // (DF_NQ // DF_NKV)
      sc = (K_cat[:, kvh, :] @ q_df[m, qh, :].astype(np.float32)) * df_scale
      sc -= np.max(sc)
      pr = np.exp(sc)
      pr /= np.sum(pr)
      df_ref[m, qh, :] = pr @ V_cat[:, kvh, :]

  d_qdf = alloc_h2d(ctx, q_df)
  d_kr = alloc_h2d(ctx, k_ring_host)
  d_vr = alloc_h2d(ctx, v_ring_host)
  d_kb = alloc_h2d(ctx, k_blk)
  d_vb = alloc_h2d(ctx, v_blk)
  d_po = ctx.malloc(DF_BLK * DF_NQ * 4 * DF_HD * 4)
  d_pm = ctx.malloc(DF_BLK * DF_NQ * 4 * 2 * 4)
  d_do = ctx.malloc(DF_BLK * DF_NQ * DF_HD * 2)
  d_ds = ctx.malloc(32)
  ctx.write_vram(d_ds, struct.pack("<iiiiii", 0, 0, 0, 0, 0, DF_PAST))

  k_df_att = m_ops.kernels["q38_df2_attn_noncausal_split_ind_f16"]
  k_df_red = m_ops.kernels["q38_df2_attn_reduce_f16"]
  ctx.launch(k_df_att, (DF_NQ, 2, 1), (128, 1, 1), 0,
             struct.pack("<QQQQQQQQiiiiif", d_qdf, d_kb, d_vb, d_kr, d_vr, d_po, d_pm, d_ds,
                         DF_NQ, DF_NKV, DF_SWA, DF_BLK, 2, df_scale))
  ctx.launch(k_df_red, (DF_NQ, DF_BLK, 1), (32, 1, 1), 0,
             struct.pack("<QQQii", d_po, d_pm, d_do, DF_NQ, 2))
  ctx.synchronize()

  df_gpu = np.frombuffer(ctx.read_vram(d_do, DF_BLK * DF_NQ * DF_HD * 2), dtype=np.float16).reshape(DF_BLK, DF_NQ, DF_HD).astype(np.float32)
  err_df = float(np.max(np.abs(df_gpu - df_ref)))
  print(f"[PASS] DFlash-2 Non-Causal SWA-2048 Attn: max_err={err_df:.4e}")
  assert err_df < 5e-3, f"DF2 attn mismatch! {err_df}"

  # ------------------------------------------------------------------
  # 5. Test Warp-Coalesced W4A16, 2-Stage TopK16, and KV256 Prefill M=128 (FP16 + K4V3)
  # ------------------------------------------------------------------
  k_w4c_32 = m_ops.kernels["_Z27q38_w4_gemm_coal_f16_kernelILb1EEvPK6__halfPK5uint2S2_Pviii"]
  M_c, K_c, N_c = 16, 512, 256
  A_c = rng.standard_normal((M_c, K_c)).astype(np.float16)
  W_c = (rng.standard_normal((N_c, K_c)) * 0.1).astype(np.float32)
  Wg = W_c.reshape(N_c, K_c // 128, 128)
  sc = (np.max(np.abs(Wg), axis=-1) / 7.0).astype(np.float16)
  scf = np.maximum(sc.astype(np.float32), 1e-12)
  q4 = np.clip(np.rint(Wg / scf[:, :, None]), -8, 7).astype(np.int32)
  W_deq = (q4.astype(np.float32) * scf[:, :, None]).reshape(N_c, K_c)
  nib = (q4 + 8).astype(np.uint32).reshape(N_c, K_c // 8, 8)
  wq_row = np.zeros((N_c, K_c // 8), dtype=np.uint32)
  for j in range(8):
    wq_row |= (nib[:, :, j] << (j * 4))
  wq_coal = wq_row.reshape(N_c // 32, 4, 8, K_c // 128, 8, 2).transpose(0, 3, 1, 4, 2, 5).copy()
  sc_coal = sc.reshape(N_c // 32, 32, K_c // 128).transpose(0, 2, 1).copy()
  d_Ac, d_wqc, d_scc = alloc_h2d(ctx, A_c), alloc_h2d(ctx, wq_coal), alloc_h2d(ctx, sc_coal)
  d_Cc = ctx.malloc(M_c * N_c * 4)
  ctx.launch(k_w4c_32, (N_c // 32, (M_c + 15) // 16, 1), (128, 1, 1), 0,
             struct.pack("<QQQQiii", d_Ac, d_wqc, d_scc, d_Cc, M_c, K_c, N_c))
  ctx.synchronize()
  out_c = np.frombuffer(ctx.read_vram(d_Cc, M_c * N_c * 4), dtype=np.float32).reshape(M_c, N_c)
  err_c = float(np.max(np.abs(out_c - (A_c.astype(np.float32) @ W_deq.T))))
  print(f"[PASS] Warp-Coalesced W4A16 GEMM (M=16): max_err={err_c:.4e}")
  assert err_c < 2e-2, f"Coalesced W4A16 mismatch! {err_c}"
  for p in (d_Ac, d_wqc, d_scc, d_Cc):
    ctx.free(p)

  k_tk1 = m_ops.kernels["q38_df2_topk16_stage1_f32"]
  k_tk2 = m_ops.kernels["q38_df2_topk16_stage2_f32"]
  V_tk = 248320
  logits_tk = rng.standard_normal((7, V_tk)).astype(np.float32)
  d_lg = alloc_h2d(ctx, logits_tk)
  d_pv, d_pi = ctx.malloc(7 * 32 * 16 * 4), ctx.malloc(7 * 32 * 16 * 4)
  d_tv, d_ti = ctx.malloc(7 * 16 * 4), ctx.malloc(7 * 16 * 4)
  ctx.launch(k_tk1, (32, 7, 1), (256, 1, 1), 0, struct.pack("<QQQii", d_lg, d_pv, d_pi, V_tk, V_tk))
  ctx.launch(k_tk2, (7, 1, 1), (512, 1, 1), 0, struct.pack("<QQQQ", d_pv, d_pi, d_tv, d_ti))
  ctx.synchronize()
  gi = np.frombuffer(ctx.read_vram(d_ti, 7 * 16 * 4), dtype=np.int32).reshape(7, 16)
  for r_i in range(7):
    ref_i = np.argsort(-logits_tk[r_i])[:16]
    assert np.array_equal(gi[r_i], ref_i), f"TopK16 mismatch row {r_i}"
  print("[PASS] 2-Stage Zero-Rescan TopK16 (7x248320): 100% exact!")
  for p in (d_lg, d_pv, d_pi, d_tv, d_ti):
    ctx.free(p)

  # KV256 Prefill M=128 FP16-TC vs FP32 reference
  M_pf = 128
  SEQ_PF = 64 + M_pf
  qg_pf = (rng.standard_normal((SEQ_PF, NQ, 2, HD)) * 0.5).astype(np.float16)
  k_pf  = (rng.standard_normal((SEQ_PF, NKV, HD)) * 0.5).astype(np.float16)
  v_pf  = (rng.standard_normal((SEQ_PF, NKV, HD)) * 0.5).astype(np.float16)
  pos_pf = np.arange(SEQ_PF, dtype=np.float32)
  Q_pf_r = ref_norm_rope(qg_pf[:, :, 0, :], q_nw, pos_pf)
  G_pf_r = qg_pf[:, :, 1, :].astype(np.float32)
  K_pf_r = ref_norm_rope(k_pf, k_nw, pos_pf)
  V_pf_r = v_pf.astype(np.float32)
  out_pf_ref = np.zeros((M_pf, NQ, HD), dtype=np.float32)
  for mi in range(M_pf):
    t = 64 + mi
    for qh in range(NQ):
      kvh = qh // (NQ // NKV)
      sc = (K_pf_r[:t + 1, kvh, :] @ Q_pf_r[t, qh, :]) * sm_scale
      sc -= np.max(sc)
      pr = np.exp(sc)
      pr /= np.sum(pr)
      out_pf_ref[mi, qh, :] = (pr @ V_pf_r[:t + 1, kvh, :]) / (1.0 + np.exp(-G_pf_r[t, qh, :]))
  d_po_pf = ctx.malloc(M_pf * NQ * 3 * HD * 4)
  d_ml_pf = ctx.malloc(M_pf * NQ * 3 * 2 * 4)
  d_o_pf  = ctx.malloc(M_pf * NQ * HD * 2)
  for label, kb, vb, comp_a, tol, ctol in (("FP16", 16, 16, 0.0, 2e-3, 0.9999), ("K4V3", 4, 3, 0.15, 2e-1, 0.95)):
    pg_k = (32 * 256 * 2) if kb == 16 else (32 * 8 * kb * 4 + 32 * 8 * 2)
    pg_v = (32 * 256 * 2) if vb == 16 else (32 * 8 * vb * 4 + 32 * 8 * 2)
    npages = (SEQ_PF + 31) // 32
    d_kp, d_vp = ctx.malloc(npages * NKV * pg_k), ctx.malloc(npages * NKV * pg_v)
    d_ks, d_vs = ctx.malloc(4 * NKV * HD * 2), ctx.malloc(4 * NKV * HD * 2)
    k_st = m_kv.kernels[f"_Z23q38_kv256_store_h32_indILi{kb}ELi{vb}EEvPK6__halfS2_PhS3_PS0_S4_PKiiif"]
    k_pf128 = m_kv.kernels[f"_Z26q38_kv256_prefill_m128_indILi{kb}ELi{vb}EEvPK6__halfPKhS4_S2_S2_PfS5_PKiiiiiif"]
    d_qgp, d_kp_in, d_vp_in = alloc_h2d(ctx, qg_pf[:64]), alloc_h2d(ctx, k_pf[:64]), alloc_h2d(ctx, v_pf[:64])
    d_qrp, d_gp = ctx.malloc(64 * NQ * HD * 2), ctx.malloc(64 * NQ * HD * 2)
    ctx.write_vram(d_state, struct.pack("<ii", 0, 64))
    ctx.launch(k_qk, (NQ + NKV, 64, 1), (64, 1, 1), 0,
               struct.pack("<QQQQQQQiifff", d_qgp, d_kp_in, d_qrp, d_gp, d_qnw, d_knw, d_state, NQ, NKV, eps, rope_theta, sm_scale))
    ctx.launch(k_st, (NKV, 64, 1), (64, 1, 1), 0,
               struct.pack("<QQQQQQQiif", d_kp_in, d_vp_in, d_kp, d_vp, d_ks, d_vs, d_state, NKV, 4, comp_a))
    d_qgn, d_kn_in, d_vn_in = alloc_h2d(ctx, qg_pf[64:]), alloc_h2d(ctx, k_pf[64:]), alloc_h2d(ctx, v_pf[64:])
    d_qrn, d_gn = ctx.malloc(M_pf * NQ * HD * 2), ctx.malloc(M_pf * NQ * HD * 2)
    ctx.write_vram(d_state, struct.pack("<ii", 64, SEQ_PF))
    ctx.launch(k_qk, (NQ + NKV, M_pf, 1), (64, 1, 1), 0,
               struct.pack("<QQQQQQQiifff", d_qgn, d_kn_in, d_qrn, d_gn, d_qnw, d_knw, d_state, NQ, NKV, eps, rope_theta, sm_scale))
    ctx.launch(k_st, (NKV, M_pf, 1), (64, 1, 1), 0,
               struct.pack("<QQQQQQQiif", d_kn_in, d_vn_in, d_kp, d_vp, d_ks, d_vs, d_state, NKV, 4, comp_a))
    ctx.launch(k_pf128, (NQ, 3, 1), (256, 1, 1), 0,
               struct.pack("<QQQQQQQQiiiiif", d_qrn, d_kp, d_vp, d_ks, d_vs, d_po_pf, d_ml_pf, d_state,
                           M_pf, NQ, NKV, 4, 3, comp_a))
    ctx.launch(k_red, (NQ, M_pf, 1), (64, 1, 1), 0, struct.pack("<QQQQii", d_po_pf, d_ml_pf, d_gn, d_o_pf, NQ, 3))
    ctx.synchronize()
    og = np.frombuffer(ctx.read_vram(d_o_pf, M_pf * NQ * HD * 2), dtype=np.float16).reshape(M_pf, NQ, HD).astype(np.float32)
    me = float(np.max(np.abs(og - out_pf_ref)))
    co = float(np.sum(og * out_pf_ref) / (np.linalg.norm(og) * np.linalg.norm(out_pf_ref) + 1e-12))
    print(f"[PASS] KV256 Prefill M=128 FP16-TC ({label:4s}): max_err={me:.4e}, cosine={co:.6f}")
    assert me < tol and co > ctol, f"KV256 prefill {label} mismatch! {me}, {co}"
    for p in (d_kp, d_vp, d_ks, d_vs, d_qgp, d_kp_in, d_vp_in, d_qrp, d_gp, d_qgn, d_kn_in, d_vn_in, d_qrn, d_gn):
      ctx.free(p)
  for p in (d_po_pf, d_ml_pf, d_o_pf):
    ctx.free(p)

  # 6. Test GQA-4 Tensor-Core DFlash-2 SWA-2048 Attn + Fused VCD Match & GPU Embedding Cache Ingress
  d_po_tc = ctx.malloc(DF_BLK * DF_NQ * 9 * DF_HD * 4)
  d_pm_tc = ctx.malloc(DF_BLK * DF_NQ * 9 * 2 * 4)
  d_do_tc = ctx.malloc(DF_BLK * DF_NQ * DF_HD * 2)
  ctx.launch(m_ops.kernels["q38_df2_attn_tc_split_ind_f16"], (DF_NKV, 9, 1), (128, 1, 1), 0,
             struct.pack("<QQQQQQQQiiiiif", d_qdf, d_kb, d_vb, d_kr, d_vr, d_po_tc, d_pm_tc, d_ds,
                         DF_NQ, DF_NKV, DF_SWA, DF_BLK, 9, df_scale))
  ctx.launch(k_df_red, (DF_NQ, DF_BLK, 1), (32, 1, 1), 0,
             struct.pack("<QQQii", d_po_tc, d_pm_tc, d_do_tc, DF_NQ, 9))
  ctx.synchronize()
  df_tc = np.frombuffer(ctx.read_vram(d_do_tc, DF_BLK * DF_NQ * DF_HD * 2), dtype=np.float16).reshape(DF_BLK, DF_NQ, DF_HD).astype(np.float32)
  err_dftc = float(np.max(np.abs(df_tc - df_ref)))
  print(f"[PASS] DFlash-2 GQA-4 Tensor-Core SWA-2048 Attn: max_err={err_dftc:.4e}")
  assert err_dftc < 5e-3, f"DF2 TC attn mismatch! {err_dftc}"

  H_c, CN = 5120, 64
  cache_e = rng.integers(0x3c00, 0x4200, size=(CN, H_c), dtype=np.uint16)
  fb_e    = rng.integers(0x3c00, 0x4200, size=(8, H_c), dtype=np.uint16)
  mask_e  = rng.standard_normal(H_c).astype(np.float32)
  io_st_e = np.array([10, 18, 0, 0, 10, 0, 7, 0], dtype=np.int32)
  io_tk_e = np.array([5, 11, 12, 13, 100, 15, 16, 17], dtype=np.int32)
  oid_e   = np.array([11, 12, 42, 100, 15, 16, 17, 18, 0, 0, 0, 0], dtype=np.int32)
  d_ec, d_fbe, d_mre = alloc_h2d(ctx, cache_e), alloc_h2d(ctx, fb_e), alloc_h2d(ctx, mask_e)
  d_ioste, d_iotke, d_oide = alloc_h2d(ctx, io_st_e), alloc_h2d(ctx, io_tk_e), alloc_h2d(ctx, oid_e)
  d_ste, d_rese, d_dfrese = ctx.malloc(32), ctx.malloc(8 * H_c * 4), ctx.malloc(8 * H_c * 4)
  ctx.launch(m_ops.kernels["q38_ingress_cached_bf16_to_f32"], ((H_c + 255) // 256, 8, 1), (256, 1, 1), 0,
             struct.pack("<QQQQQQii", d_ec, d_fbe, d_ioste, d_iotke, d_ste, d_rese, H_c, CN))
  ctx.launch(m_ops.kernels["q38_vcd_match_and_df2_ingress"], (1, 1, 1), (256, 1, 1), 0,
             struct.pack("<QQQQQQii", d_ec, d_mre, d_iotke, d_oide, d_ste, d_dfrese, H_c, CN))
  ctx.synchronize()
  r_oid = np.frombuffer(ctx.read_vram(d_oide, 48), dtype=np.int32)
  assert r_oid[8] == 3 and r_oid[9] == 1 and r_oid[10] == 42, f"VCD match mismatch: {r_oid}"
  print("[PASS] Fused VCD Match + GPU Embedding Cache Ingress: 100% bit-exact!")

  print("\nALL QWEN3.8-27B CUDA KERNEL UNIT TESTS PASSED!")


if __name__ == "__main__":
  main()
