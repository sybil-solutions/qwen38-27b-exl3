// qwen38_kv256_tc_sm120.cu - Zero-Spill Blackwell sm_120 HD=256 (GQA <= 8)
// 32-Token Coalesced Paged Hadamard-32 Tensor-Core FlashDecoding (Q8/Q4/K4V3/K3V2/K2V2/FP16)
// + Lossless FP16 Attention Sinks + Fused Sigmoid Output Gate Reducer!
//
// Design highlights for Qwen3.8-27B (16 Full-Attn layers, NQ=24, NKV=4 -> GQA=6 <= 8, HD=256):
//  1. 32 tokens x 8 H32 subgroups = 256 subgroups = EXACTLY 1 subgroup per thread (256-thr CTA)!
//  2. Because GQA=6 <= 8, only the low 8 MMA rows (gid=0..7) are active -> cuts q_frag, softmax,
//     and o_frag register usage in HALF (0 bytes register spill, 2 blocks/SM)!
//  3. Single 17.4 KB union shared buffer: K[32][264] then V_T[256][34] with paired-slot shuffle
//     (zero scalar STS.16 bank conflicts) and V-page prefetch overlapped behind Q@K^T MMA!
//  4. Supports 262,144-token (256K) native context in 3.00 GiB (K3V2), 4.00 GiB (K4V3), or 4.50 GiB (Q4)!

#include <cuda_fp16.h>
#include <stdint.h>
#include <math.h>
#include "exllamav3_ext/cache/lmq.cuh"

__device__ __forceinline__ void had4_reg(float& v0, float& v1, float& v2, float& v3) {
  float s0 = v0 + v1, d0 = v0 - v1;
  float s1 = v2 + v3, d1 = v2 - v3;
  v0 = s0 + s1; v1 = d0 + d1; v2 = s0 - s1; v3 = d0 - d1;
}

__device__ __forceinline__ void had8_sub(float& v0, float& v1, float& v2, float& v3, int lane) {
  #pragma unroll
  for (int i = 1; i < 8; i <<= 1) {
    float o0 = __shfl_xor_sync(0xffffffffu, v0, i);
    float o1 = __shfl_xor_sync(0xffffffffu, v1, i);
    float o2 = __shfl_xor_sync(0xffffffffu, v2, i);
    float o3 = __shfl_xor_sync(0xffffffffu, v3, i);
    float sgn = (lane & i) ? -1.0f : 1.0f;
    v0 = fmaf(v0, sgn, o0);
    v1 = fmaf(v1, sgn, o1);
    v2 = fmaf(v2, sgn, o2);
    v3 = fmaf(v3, sgn, o3);
  }
}

__device__ __forceinline__ void had32_128(float& v0, float& v1, float& v2, float& v3, int lane) {
  constexpr float r32 = 0.17677669529663688110f;
  had4_reg(v0, v1, v2, v3);
  had8_sub(v0, v1, v2, v3, lane);
  v0 *= r32; v1 *= r32; v2 *= r32; v3 *= r32;
}

__device__ __forceinline__ void mma_m16n8k16_f32_f16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1)
{
  asm volatile(
    "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
    : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void mma_m16n8k16_f16_f16(
    uint32_t& d01, uint32_t& d23,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1)
{
  asm volatile(
    "mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 "
    "{%0, %1}, {%2, %3, %4, %5}, {%6, %7}, {%0, %1};\n"
    : "+r"(d01), "+r"(d23)
    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

template <int BITS>
__device__ __forceinline__ constexpr size_t page_bytes_256() {
  if constexpr (BITS == 16) return 32 * 256 * 2;               // 16384 B
  else return 32 * 8 * BITS * 4 + 32 * 8 * 2;                  // 1024*BITS + 512 B (256B aligned!)
}

template <int BITS>
__device__ __forceinline__ float decode_level(int q, float compand_a) {
  constexpr float inv_n = 1.0f / (float)(1 << BITS);
  float t = fmaf(2.0f * q + 1.0f, inv_n, -1.0f);
  if (compand_a > 0.0f) return t * fmaf(t * t, 1.0f - compand_a, compand_a);
  return t;
}

template <int BITS>
__device__ __forceinline__ void pack_h32_128(
    float v0, float v1, float v2, float v3,
    uint32_t* __restrict__ out_u32,
    half* __restrict__ out_scales,
    uint32_t* __restrict__ sh_pack,
    int lane, float compand_a)
{
  const int sg = lane >> 3;
  const int sl = lane & 7;
  if (lane < 4 * BITS) sh_pack[lane] = 0;
  __syncwarp();

  float s = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3))) + 1e-10f;
  #pragma unroll
  for (int o = 1; o < 8; o <<= 1) s = fmaxf(s, __shfl_xor_sync(0xffffffffu, s, o));
  float inv_s = 1.0f / s;

  uint32_t q0, q1, q2, q3;
  if (compand_a > 0.0f) {
    LMCubic<BITS> lm(compand_a);
    auto cl = [](float x) { return fmaxf(-1.0f, fminf(1.0f, x)); };
    q0 = lm.encode(cl(v0 * inv_s)); q1 = lm.encode(cl(v1 * inv_s));
    q2 = lm.encode(cl(v2 * inv_s)); q3 = lm.encode(cl(v3 * inv_s));
  } else {
    constexpr float mf = (float)(1 << (BITS - 1));
    constexpr int qmax = (1 << BITS) - 1;
    auto qf = [&](float v) -> uint32_t {
      int q = __float2int_rd(fmaf(v * inv_s, mf, mf));
      return (uint32_t)max(0, min(qmax, q));
    };
    q0 = qf(v0); q1 = qf(v1); q2 = qf(v2); q3 = qf(v3);
  }

  uint32_t packed = q0 | (q1 << BITS) | (q2 << (2 * BITS)) | (q3 << (3 * BITS));
  int bit_pos = sl * 4 * BITS;
  int widx = bit_pos >> 5;
  int boff = bit_pos & 31;
  uint32_t lo = packed << boff;
  uint32_t hi = (boff == 0) ? 0u : (packed >> (32 - boff));
  if (lo) atomicOr(&sh_pack[sg * BITS + widx], lo);
  if (hi && (widx + 1 < BITS)) atomicOr(&sh_pack[sg * BITS + widx + 1], hi);
  __syncwarp();

  if (lane < 4 * BITS) out_u32[lane] = sh_pack[lane];
  if (sl == 0) out_scales[sg] = __float2half_rn(s);
}

// Store M tokens of HD=256 K/V into 32-token coalesced paged H32 KV cache + FP16 Sinks!
// Grid: (num_kv_heads, M, 1), Block: (64, 1, 1) -> warp 0 handles dims 0..127, warp 1 handles dims 128..255!
template <int K_BITS, int V_BITS>
__global__ void q38_kv256_store_h32_ind(
    const half*    __restrict__ k_in,
    const half*    __restrict__ v_in,
    uint8_t*       __restrict__ k_pages,
    uint8_t*       __restrict__ v_pages,
    half*          __restrict__ k_sink,
    half*          __restrict__ v_sink,
    const int32_t* __restrict__ d_state,
    int num_kv_heads, int n_sinks, float compand_a)
{
  const int kvh = blockIdx.x;
  const int m = blockIdx.y;
  const int wid = threadIdx.x >> 5; // 0 or 1
  const int lane = threadIdx.x & 31;
  const int pos = d_state[0] + m;
  const int pg = pos >> 5;
  const int off = pos & 31;
  const size_t pg_idx = (size_t)pg * num_kv_heads + kvh;
  const size_t in_off = ((size_t)m * num_kv_heads + kvh) * 256 + wid * 128;

  __shared__ uint32_t sh_pack[2][32];

  // K half (128 dims per warp)
  half2 kx01 = ((const half2*)(k_in + in_off))[lane * 2];
  half2 kx23 = ((const half2*)(k_in + in_off))[lane * 2 + 1];
  float kv0 = __half2float(__low2half(kx01)), kv1 = __half2float(__high2half(kx01));
  float kv2 = __half2float(__low2half(kx23)), kv3 = __half2float(__high2half(kx23));
  had32_128(kv0, kv1, kv2, kv3, lane);

  if (pos < n_sinks && k_sink != nullptr) {
    half2* sp = (half2*)(k_sink + ((size_t)pos * num_kv_heads + kvh) * 256 + wid * 128);
    sp[lane * 2] = __floats2half2_rn(kv0, kv1);
    sp[lane * 2 + 1] = __floats2half2_rn(kv2, kv3);
  }
  uint8_t* kpg = k_pages + pg_idx * page_bytes_256<K_BITS>();
  if constexpr (K_BITS == 16) {
    half2* bp = (half2*)((half*)kpg + off * 256 + wid * 128);
    bp[lane * 2] = __floats2half2_rn(kv0, kv1);
    bp[lane * 2 + 1] = __floats2half2_rn(kv2, kv3);
  } else {
    uint32_t* kq = reinterpret_cast<uint32_t*>(kpg);
    half* ksc = reinterpret_cast<half*>(kpg + 32 * 8 * K_BITS * 4);
    pack_h32_128<K_BITS>(kv0, kv1, kv2, kv3,
                         kq + (off * 8 + wid * 4) * K_BITS,
                         ksc + off * 8 + wid * 4,
                         sh_pack[wid], lane, compand_a);
  }

  // V half (128 dims per warp)
  half2 vx01 = ((const half2*)(v_in + in_off))[lane * 2];
  half2 vx23 = ((const half2*)(v_in + in_off))[lane * 2 + 1];
  float vv0 = __half2float(__low2half(vx01)), vv1 = __half2float(__high2half(vx01));
  float vv2 = __half2float(__low2half(vx23)), vv3 = __half2float(__high2half(vx23));
  had32_128(vv0, vv1, vv2, vv3, lane);

  if (pos < n_sinks && v_sink != nullptr) {
    half2* sp = (half2*)(v_sink + ((size_t)pos * num_kv_heads + kvh) * 256 + wid * 128);
    sp[lane * 2] = __floats2half2_rn(vv0, vv1);
    sp[lane * 2 + 1] = __floats2half2_rn(vv2, vv3);
  }
  uint8_t* vpg = v_pages + pg_idx * page_bytes_256<V_BITS>();
  if constexpr (V_BITS == 16) {
    half2* bp = (half2*)((half*)vpg + off * 256 + wid * 128);
    bp[lane * 2] = __floats2half2_rn(vv0, vv1);
    bp[lane * 2 + 1] = __floats2half2_rn(vv2, vv3);
  } else {
    uint32_t* vq = reinterpret_cast<uint32_t*>(vpg);
    half* vsc = reinterpret_cast<half*>(vpg + 32 * 8 * V_BITS * 4);
    pack_h32_128<V_BITS>(vv0, vv1, vv2, vv3,
                         vq + (off * 8 + wid * 4) * V_BITS,
                         vsc + off * 8 + wid * 4,
                         sh_pack[wid], lane, compand_a);
  }
}

template <int BITS> struct RawSub256 { uint32_t w[1]; half sc; };
template <> struct RawSub256<2>  { uint2 d; half sc; };
template <> struct RawSub256<3>  { uint32_t w0, w1, w2; half sc; };
template <> struct RawSub256<4>  { uint4 d; half sc; };
template <> struct RawSub256<8>  { uint4 d0, d1; half sc; };
template <> struct RawSub256<16> { uint4 d0, d1, d2, d3; };

template <int BITS>
__device__ __forceinline__ RawSub256<BITS> load_sub256_reg(const uint8_t* __restrict__ pg_ptr, int tid) {
  RawSub256<BITS> r;
  if constexpr (BITS == 16) {
    const uint4* src = reinterpret_cast<const uint4*>(pg_ptr);
    r.d0 = __ldg(&src[tid]);
    r.d1 = __ldg(&src[tid + 256]);
    r.d2 = __ldg(&src[tid + 512]);
    r.d3 = __ldg(&src[tid + 768]);
  } else if constexpr (BITS == 8) {
    const uint4* q = reinterpret_cast<const uint4*>(pg_ptr);
    const half* sc = reinterpret_cast<const half*>(pg_ptr + 32 * 8 * 8 * 4);
    r.d0 = __ldg(&q[tid * 2]);
    r.d1 = __ldg(&q[tid * 2 + 1]);
    r.sc = __ldg(&sc[tid]);
  } else if constexpr (BITS == 4) {
    const uint4* q = reinterpret_cast<const uint4*>(pg_ptr);
    const half* sc = reinterpret_cast<const half*>(pg_ptr + 32 * 8 * 4 * 4);
    r.d = __ldg(&q[tid]);
    r.sc = __ldg(&sc[tid]);
  } else if constexpr (BITS == 3) {
    const uint32_t* q = reinterpret_cast<const uint32_t*>(pg_ptr);
    const half* sc = reinterpret_cast<const half*>(pg_ptr + 32 * 8 * 3 * 4);
    r.w0 = __ldg(&q[tid * 3 + 0]);
    r.w1 = __ldg(&q[tid * 3 + 1]);
    r.w2 = __ldg(&q[tid * 3 + 2]);
    r.sc = __ldg(&sc[tid]);
  } else if constexpr (BITS == 2) {
    const uint2* q = reinterpret_cast<const uint2*>(pg_ptr);
    const half* sc = reinterpret_cast<const half*>(pg_ptr + 32 * 8 * 2 * 4);
    r.d = __ldg(&q[tid]);
    r.sc = __ldg(&sc[tid]);
  }
  return r;
}

template <int BITS>
__device__ __forceinline__ void decode_sub256_16h2(
    const RawSub256<BITS>& r,
    const half2* __restrict__ lut,
    half2 out[16])
{
  if constexpr (BITS == 4) {
    half2 s2 = __half2half2(r.sc);
    uint32_t ws[4] = {r.d.x, r.d.y, r.d.z, r.d.w};
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
      uint32_t w = ws[i];
      out[i*4 + 0] = __hmul2(lut[w & 0xffu], s2);
      out[i*4 + 1] = __hmul2(lut[(w >> 8) & 0xffu], s2);
      out[i*4 + 2] = __hmul2(lut[(w >> 16) & 0xffu], s2);
      out[i*4 + 3] = __hmul2(lut[w >> 24], s2);
    }
  } else if constexpr (BITS == 2) {
    half2 s2 = __half2half2(r.sc);
    uint32_t ws[2] = {r.d.x, r.d.y};
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
      uint32_t w = ws[i];
      #pragma unroll
      for (int j = 0; j < 8; ++j) out[i*8 + j] = __hmul2(lut[(w >> (j * 4)) & 0xfu], s2);
    }
  } else if constexpr (BITS == 3) {
    half2 s2 = __half2half2(r.sc);
    uint32_t w0 = r.w0, w1 = r.w1, w2 = r.w2;
    out[ 0] = __hmul2(lut[(w0      ) & 63u], s2);
    out[ 1] = __hmul2(lut[(w0 >>  6) & 63u], s2);
    out[ 2] = __hmul2(lut[(w0 >> 12) & 63u], s2);
    out[ 3] = __hmul2(lut[(w0 >> 18) & 63u], s2);
    out[ 4] = __hmul2(lut[(w0 >> 24) & 63u], s2);
    out[ 5] = __hmul2(lut[((w0 >> 30) | ((w1 & 15u) << 2)) & 63u], s2);
    out[ 6] = __hmul2(lut[(w1 >>  4) & 63u], s2);
    out[ 7] = __hmul2(lut[(w1 >> 10) & 63u], s2);
    out[ 8] = __hmul2(lut[(w1 >> 16) & 63u], s2);
    out[ 9] = __hmul2(lut[(w1 >> 22) & 63u], s2);
    out[10] = __hmul2(lut[((w1 >> 28) | ((w2 &  3u) << 4)) & 63u], s2);
    out[11] = __hmul2(lut[(w2 >>  2) & 63u], s2);
    out[12] = __hmul2(lut[(w2 >>  8) & 63u], s2);
    out[13] = __hmul2(lut[(w2 >> 14) & 63u], s2);
    out[14] = __hmul2(lut[(w2 >> 20) & 63u], s2);
    out[15] = __hmul2(lut[(w2 >> 26) & 63u], s2);
  } else if constexpr (BITS == 8) {
    const half* lut1 = reinterpret_cast<const half*>(lut);
    half2 s2 = __half2half2(r.sc);
    uint32_t ws[8] = {r.d0.x, r.d0.y, r.d0.z, r.d0.w, r.d1.x, r.d1.y, r.d1.z, r.d1.w};
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
      uint32_t w = ws[i];
      out[i*2 + 0] = __hmul2(__halves2half2(lut1[w & 0xffu], lut1[(w >> 8) & 0xffu]), s2);
      out[i*2 + 1] = __hmul2(__halves2half2(lut1[(w >> 16) & 0xffu], lut1[w >> 24]), s2);
    }
  }
}

template <int BITS>
__device__ __forceinline__ void init_lut256(half2* sh_lut, int tid, float compand_a) {
  if constexpr (BITS == 4) {
    if (tid < 256) sh_lut[tid] = __floats2half2_rn(decode_level<4>(tid & 15, compand_a), decode_level<4>(tid >> 4, compand_a));
  } else if constexpr (BITS == 2) {
    if (tid < 16) sh_lut[tid] = __floats2half2_rn(decode_level<2>(tid & 3, compand_a), decode_level<2>((tid >> 2) & 3, compand_a));
  } else if constexpr (BITS == 3) {
    if (tid < 64) sh_lut[tid] = __floats2half2_rn(decode_level<3>(tid & 7, compand_a), decode_level<3>(tid >> 3, compand_a));
  } else if constexpr (BITS == 8) {
    half* lut1 = reinterpret_cast<half*>(sh_lut);
    if (tid < 256) lut1[tid] = __float2half_rn(decode_level<8>(tid, compand_a));
  }
}

template <int BITS> __device__ __forceinline__ constexpr int lut_h2_elems() {
  if constexpr (BITS == 2) return 16;
  else if constexpr (BITS == 4) return 256;
  else if constexpr (BITS == 8) return 128;
  else if constexpr (BITS == 3) return 64;
  else return 2;
}

// ============================================================================
// HD=256, GQA<=8 WARP8 TENSOR-CORE PAGED FLASHDECODING (M=1, M=8, M=128!)
// Grid: (num_kv_heads=4, num_splits, ceil(M / 8)), Block: (256, 1, 1)
// ============================================================================
template <int K_BITS, int V_BITS>
__global__ __launch_bounds__(256, 1)
void q38_kv256_attn_w8_ind(
    const half*    __restrict__ q_rot,   // [M, NQ, 256] (already H32 * sm_scale * LOG2E!)
    const uint8_t* __restrict__ k_pages,
    const uint8_t* __restrict__ v_pages,
    const half*    __restrict__ k_sink,
    const half*    __restrict__ v_sink,
    float*         __restrict__ part_o,  // [M, NQ, num_splits, 256]
    float*         __restrict__ part_ml, // [M, NQ, num_splits, 2]
    const int32_t* __restrict__ d_state,
    int M_total, int num_q_heads, int num_kv_heads,
    int n_sinks, int num_splits, float compand_a)
{
  const int kvh   = blockIdx.x, split = blockIdx.y, m_blk = blockIdx.z;
  const int tid   = threadIdx.x, wid = tid >> 5, lane = tid & 31;
  const int gid   = lane >> 2, t4 = lane & 3;
  const int gqa   = num_q_heads / num_kv_heads; // 6 <= 8!
  const int pos0  = d_state[0], total_seqlen = d_state[1];
  const int m     = m_blk * 8 + wid;
  const int max_eff_len = min(total_seqlen, pos0 + min(M_total, (m_blk + 1) * 8));
  const int num_pages = (max_eff_len + 31) >> 5;

  int p_chunk = (num_pages + num_splits - 1) / num_splits;
  int pg0 = split * p_chunk, pg1 = min(num_pages, pg0 + p_chunk);
  if (pg0 >= pg1) {
    if (m < M_total && lane < gqa) {
      int qh = kvh * gqa + lane;
      size_t ml_idx = (((size_t)m * num_q_heads + qh) * num_splits + split) * 2;
      part_ml[ml_idx] = -1e30f; part_ml[ml_idx + 1] = 0.0f;
    }
    return;
  }

  __shared__ union {
    half k[32][264];    // 16,896 B
    half vt[256][34];   // 17,408 B
  } sh_kv;
  __shared__ half  sh_q[8][6][264]; // 25,344 B (zero bank conflicts across gid=0..5, frees 32 Q regs -> 0 spill!)
  __shared__ half2 sh_klut[lut_h2_elems<K_BITS>()];
  __shared__ half2 sh_vlut[lut_h2_elems<V_BITS>()];

  init_lut256<K_BITS>(sh_klut, tid, compand_a);
  if constexpr (V_BITS != K_BITS) init_lut256<V_BITS>(sh_vlut, tid, compand_a);
  const half2* vlut_ptr = (V_BITS == K_BITS) ? sh_klut : sh_vlut;

  // Stage this warp's Q[gqa<=6, 256] into sh_q[wid] ONCE (vectorized uint4 loads, 8 threads/row -> 32 threads = 4 rows/iter)
  #pragma unroll
  for (int h = 0; h < 6; ++h) {
    uint4* dst_q = reinterpret_cast<uint4*>(sh_q[wid][h]);
    if (m < M_total && h < gqa) {
      const uint4* src_q = reinterpret_cast<const uint4*>(
          q_rot + ((size_t)m * num_q_heads + (kvh * gqa + h)) * 256);
      dst_q[lane] = __ldg(&src_q[lane]);
    } else {
      dst_q[lane] = make_uint4(0u, 0u, 0u, 0u);
    }
  }

  float o_frag[32][2] = {};
  float m_lo = -1e30f, l_lo = 0.0f;
  const int cur_len = min(total_seqlen, pos0 + m + 1);
  const int my_slot = tid >> 3;  // 0..31
  const int my_sg   = tid & 7;   // 0..7 (32 dims each -> 256 dims!)

  RawSub256<K_BITS> k_reg = load_sub256_reg<K_BITS>(
      k_pages + ((size_t)pg0 * num_kv_heads + kvh) * page_bytes_256<K_BITS>(), tid);
  __syncthreads();

  for (int pg = pg0; pg < pg1; ++pg) {
    const int base = pg << 5;
    const int pg_lim = min(32, max_eff_len - base);
    const size_t pg_idx = (size_t)pg * num_kv_heads + kvh;

    // 1. Decode K page (all 256 threads = 32 tokens x 8 subgroups) into sh_kv.k!
    if constexpr (K_BITS == 16) {
      uint4 z4 = make_uint4(0, 0, 0, 0);
      int i0 = tid, i1 = tid + 256, i2 = tid + 512, i3 = tid + 768;
      reinterpret_cast<uint4*>(sh_kv.k[i0 >> 5])[i0 & 31] = ((i0 >> 5) < pg_lim) ? k_reg.d0 : z4;
      reinterpret_cast<uint4*>(sh_kv.k[i1 >> 5])[i1 & 31] = ((i1 >> 5) < pg_lim) ? k_reg.d1 : z4;
      reinterpret_cast<uint4*>(sh_kv.k[i2 >> 5])[i2 & 31] = ((i2 >> 5) < pg_lim) ? k_reg.d2 : z4;
      reinterpret_cast<uint4*>(sh_kv.k[i3 >> 5])[i3 & 31] = ((i3 >> 5) < pg_lim) ? k_reg.d3 : z4;
    } else {
      uint4* dst = reinterpret_cast<uint4*>(sh_kv.k[my_slot] + my_sg * 32);
      if (my_slot < pg_lim) {
        half2 kh[16];
        decode_sub256_16h2<K_BITS>(k_reg, sh_klut, kh);
        dst[0] = *reinterpret_cast<uint4*>(&kh[0]); dst[1] = *reinterpret_cast<uint4*>(&kh[4]);
        dst[2] = *reinterpret_cast<uint4*>(&kh[8]); dst[3] = *reinterpret_cast<uint4*>(&kh[12]);
      } else {
        uint4 z4 = make_uint4(0, 0, 0, 0);
        dst[0] = z4; dst[1] = z4; dst[2] = z4; dst[3] = z4;
      }
    }
    if (base < n_sinks && k_sink != nullptr) {
      int p = base + my_slot;
      if (p < n_sinks && my_slot < pg_lim) {
        const uint4* s4 = reinterpret_cast<const uint4*>(k_sink + ((size_t)p * num_kv_heads + kvh) * 256 + my_sg * 32);
        uint4* d4 = reinterpret_cast<uint4*>(sh_kv.k[my_slot] + my_sg * 32);
        d4[0] = s4[0]; d4[1] = s4[1]; d4[2] = s4[2]; d4[3] = s4[3];
      }
    }
    __syncthreads();

    // 2. Prefetch V page into registers BEFORE Q@K^T MMA to hide GDDR7 latency!
    RawSub256<V_BITS> v_reg = load_sub256_reg<V_BITS>(
        v_pages + pg_idx * page_bytes_256<V_BITS>(), tid);

    // 3. Q @ K^T (16 k-steps x 4 n-tiles) + register softmax (lo rows only!)
    const int lim = (m < M_total) ? max(0, min(32, cur_len - base)) : 0;
    uint32_t pa_lo[4] = {0u, 0u, 0u, 0u};
    if (lim > 0) {
      float s0[4] = {}, s1[4] = {};
      const half* q_row = (gid < gqa) ? sh_q[wid][gid] : sh_q[wid][0];
      #pragma unroll
      for (int ks = 0; ks < 16; ++ks) {
        int c0 = ks * 16 + t4 * 2;
        uint32_t a0 = (gid < gqa) ? *reinterpret_cast<const uint32_t*>(q_row + c0) : 0u;
        uint32_t a2 = (gid < gqa) ? *reinterpret_cast<const uint32_t*>(q_row + c0 + 8) : 0u;
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
          int kr = nt * 8 + gid;
          uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sh_kv.k[kr][c0]);
          uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sh_kv.k[kr][c0 + 8]);
          float d2 = 0.0f, d3 = 0.0f;
          mma_m16n8k16_f32_f16(s0[nt], s1[nt], d2, d3, a0, 0u, a2, 0u, b0, b1);
        }
      }
      float rmax = -1e30f;
      #pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        int col0 = nt * 8 + t4 * 2;
        if (col0 >= lim)     s0[nt] = -1e30f;
        if (col0 + 1 >= lim) s1[nt] = -1e30f;
        rmax = fmaxf(rmax, fmaxf(s0[nt], s1[nt]));
      }
      rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffffu, rmax, 1));
      rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffffu, rmax, 2));

      float m_new = fmaxf(m_lo, rmax);
      float alpha = exp2f(m_lo - m_new);
      float lsum = 0.0f;
      #pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        int col0 = nt * 8 + t4 * 2;
        float p0 = (col0     < lim) ? exp2f(s0[nt] - m_new) : 0.0f;
        float p1 = (col0 + 1 < lim) ? exp2f(s1[nt] - m_new) : 0.0f;
        lsum += p0 + p1;
        half2 h01 = __floats2half2_rn(p0, p1);
        pa_lo[nt] = *reinterpret_cast<const uint32_t*>(&h01);
      }
      lsum += __shfl_xor_sync(0xffffffffu, lsum, 1);
      lsum += __shfl_xor_sync(0xffffffffu, lsum, 2);
      m_lo = m_new;
      l_lo = fmaf(l_lo, alpha, lsum);

      #pragma unroll
      for (int nt = 0; nt < 32; ++nt) {
        o_frag[nt][0] *= alpha;
        o_frag[nt][1] *= alpha;
      }
    }
    __syncthreads();

    // 4. Decode V page into sh_kv.vt[256][34] using paired-slot shuffle (tid^8 -> same my_sg, adjacent slot!)
    if constexpr (V_BITS == 16) {
      auto scatter_u4 = [&](int idx, uint4 u) {
        int slot = idx >> 5, d0 = (idx & 31) * 8;
        if (slot >= pg_lim) u = make_uint4(0, 0, 0, 0);
        const half* hp = reinterpret_cast<const half*>(&u);
        #pragma unroll
        for (int j = 0; j < 8; ++j) sh_kv.vt[d0 + j][slot] = hp[j];
      };
      scatter_u4(tid, v_reg.d0); scatter_u4(tid + 256, v_reg.d1);
      scatter_u4(tid + 512, v_reg.d2); scatter_u4(tid + 768, v_reg.d3);
    } else {
      half2 vh[16];
      if (my_slot < pg_lim) decode_sub256_16h2<V_BITS>(v_reg, vlut_ptr, vh);
      else {
        #pragma unroll
        for (int j = 0; j < 16; ++j) vh[j] = __floats2half2_rn(0.0f, 0.0f);
      }
      const uint32_t* vu = reinterpret_cast<const uint32_t*>(vh);
      int d0 = my_sg * 32, slot_even = my_slot & ~1;
      bool is_odd = (my_slot & 1) != 0;
      #pragma unroll
      for (int j = 0; j < 16; ++j) {
        uint32_t mine = vu[j], peer = __shfl_xor_sync(0xffffffffu, mine, 8);
        uint32_t lo = is_odd ? (peer >> 16) : (mine & 0xffffu);
        uint32_t hi = is_odd ? (mine & 0xffff0000u) : ((peer & 0xffffu) << 16);
        *reinterpret_cast<uint32_t*>(&sh_kv.vt[d0 + j * 2 + (is_odd ? 1 : 0)][slot_even]) = lo | hi;
      }
    }
    if (base < n_sinks && v_sink != nullptr) {
      int p = base + my_slot;
      if (p < n_sinks && my_slot < pg_lim) {
        const half* src_v = v_sink + ((size_t)p * num_kv_heads + kvh) * 256 + my_sg * 32;
        int d0 = my_sg * 32;
        #pragma unroll
        for (int j = 0; j < 32; ++j) sh_kv.vt[d0 + j][my_slot] = src_v[j];
      }
    }
    __syncthreads();

    // 5. Prefetch NEXT page K into registers while computing P @ V!
    if (pg + 1 < pg1) {
      k_reg = load_sub256_reg<K_BITS>(
          k_pages + ((size_t)(pg + 1) * num_kv_heads + kvh) * page_bytes_256<K_BITS>(), tid);
    }

    if (lim > 0) {
      #pragma unroll
      for (int kt = 0; kt < 2; ++kt) {
        uint32_t pa0 = pa_lo[kt * 2 + 0];
        uint32_t pa2 = pa_lo[kt * 2 + 1];
        int kbase = kt * 16 + t4 * 2;
        #pragma unroll
        for (int nt = 0; nt < 32; ++nt) {
          int col = nt * 8 + gid;
          uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sh_kv.vt[col][kbase]);
          uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sh_kv.vt[col][kbase + 8]);
          float d2 = 0.0f, d3 = 0.0f;
          mma_m16n8k16_f32_f16(o_frag[nt][0], o_frag[nt][1], d2, d3, pa0, 0u, pa2, 0u, b0, b1);
        }
      }
    }
    __syncthreads();
  }

  constexpr float LN2 = 0.6931471805599453f;
  if (m < M_total && gid < gqa) {
    size_t base_r0 = (((size_t)m * num_q_heads + (kvh * gqa + gid)) * num_splits + split) * 256;
    #pragma unroll
    for (int nt = 0; nt < 32; ++nt) {
      int c = nt * 8 + t4 * 2;
      part_o[base_r0 + c]     = o_frag[nt][0];
      part_o[base_r0 + c + 1] = o_frag[nt][1];
    }
    if (t4 == 0) {
      size_t ml_idx = (((size_t)m * num_q_heads + (kvh * gqa + gid)) * num_splits + split) * 2;
      part_ml[ml_idx + 0] = m_lo * LN2;
      part_ml[ml_idx + 1] = l_lo;
    }
  }
}

// Final split-K reduction + inverse H32 (per 128-dim half) + fused * sigmoid(gate) -> FP16 [M, NQ, 256]!
// Grid: (num_q_heads=24, M, 1), Block: (64, 1, 1) -> warp 0 handles dims 0..127, warp 1 handles dims 128..255!
extern "C" __global__ void q38_kv256_reduce_gate_f16(
    const float* __restrict__ part_o,
    const float* __restrict__ part_ml,
    const half*  __restrict__ g_in,   // [M, NQ, 256] FP16 (or nullptr)
    half*        __restrict__ out,    // [M, NQ, 256] FP16
    int num_q_heads, int num_splits)
{
  const int qh = blockIdx.x;
  const int m = blockIdx.y;
  const int wid = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const size_t base_ml = ((size_t)m * num_q_heads + qh) * num_splits * 2;
  const size_t base_o  = ((size_t)m * num_q_heads + qh) * num_splits * 256;

  float m_all = -1e30f;
  for (int s = 0; s < num_splits; ++s) m_all = fmaxf(m_all, part_ml[base_ml + s * 2]);
  float l_all = 0.0f;
  float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
  const int d_off = wid * 128 + lane * 4;
  for (int s = 0; s < num_splits; ++s) {
    float ms = part_ml[base_ml + s * 2];
    float ls = part_ml[base_ml + s * 2 + 1];
    if (ls > 0.0f) {
      float w = expf(ms - m_all);
      l_all = fmaf(ls, w, l_all);
      const float* po = part_o + base_o + s * 256 + d_off;
      o0 = fmaf(po[0], w, o0); o1 = fmaf(po[1], w, o1);
      o2 = fmaf(po[2], w, o2); o3 = fmaf(po[3], w, o3);
    }
  }
  float inv_l = 1.0f / fmaxf(l_all, 1e-30f);
  o0 *= inv_l; o1 *= inv_l; o2 *= inv_l; o3 *= inv_l;
  had32_128(o0, o1, o2, o3, lane);

  if (g_in != nullptr) {
    const half* gp = g_in + ((size_t)m * num_q_heads + qh) * 256 + d_off;
    auto sig = [](float x) { return 1.0f / (1.0f + expf(-x)); };
    o0 *= sig(__half2float(gp[0])); o1 *= sig(__half2float(gp[1]));
    o2 *= sig(__half2float(gp[2])); o3 *= sig(__half2float(gp[3]));
  }

  half* op = out + ((size_t)m * num_q_heads + qh) * 256 + d_off;
  op[0] = __float2half_rn(o0); op[1] = __float2half_rn(o1);
  op[2] = __float2half_rn(o2); op[3] = __float2half_rn(o3);
}

// ============================================================================
// HD=256 PREFILL FLASH-ATTENTION KERNEL (M >= 32: 128 query tokens/CTA, 100% 16x8x16 TC!)
// Eliminates 16x KV cache re-reads during long-context prefill (critical for >1,000 tok/s @ 256K!).
// Grid: (num_q_heads=24, num_splits, ceil(M / 128)), Block: (256, 1, 1) -> 8 warps x 16 queries/warp!
// ============================================================================
template <int K_BITS, int V_BITS>
__global__ __launch_bounds__(256, 1)
void q38_kv256_prefill_m128_ind(
    const half*    __restrict__ q_rot,   // [M, NQ, 256] (H32 * sm_scale * LOG2E)
    const uint8_t* __restrict__ k_pages,
    const uint8_t* __restrict__ v_pages,
    const half*    __restrict__ k_sink,
    const half*    __restrict__ v_sink,
    float*         __restrict__ part_o,  // [M, NQ, num_splits, 256]
    float*         __restrict__ part_ml, // [M, NQ, num_splits, 2]
    const int32_t* __restrict__ d_state,
    int M_total, int num_q_heads, int num_kv_heads,
    int n_sinks, int num_splits, float compand_a)
{
  const int qh    = blockIdx.x;
  const int split = blockIdx.y;
  const int m_blk = blockIdx.z;
  const int gqa   = num_q_heads / num_kv_heads;
  const int kvh   = qh / gqa;
  const int tid   = threadIdx.x, wid = tid >> 5, lane = tid & 31;
  const int gid   = lane >> 2, t4 = lane & 3;
  const int pos0  = d_state[0], total_seqlen = d_state[1];

  const int m_warp = m_blk * 128 + wid * 16;
  const int m_lo   = m_warp + gid;
  const int m_hi   = m_warp + gid + 8;
  const int max_eff_len = min(total_seqlen, pos0 + min(M_total, (m_blk + 1) * 128));
  const int num_pages = (max_eff_len + 31) >> 5;

  int p_chunk = (num_pages + num_splits - 1) / num_splits;
  int pg0 = split * p_chunk, pg1 = min(num_pages, pg0 + p_chunk);
  if (pg0 >= pg1) {
    if (lane < 16) {
      int mm = m_warp + lane;
      if (mm < M_total) {
        size_t ml_idx = (((size_t)mm * num_q_heads + qh) * num_splits + split) * 2;
        part_ml[ml_idx] = -1e30f; part_ml[ml_idx + 1] = 0.0f;
      }
    }
    return;
  }

  __shared__ union {
    half k[32][264];    // 16,896 B
    half vt[256][34];   // 17,408 B
  } sh_kv;
  __shared__ half2 sh_klut[lut_h2_elems<K_BITS>()];
  __shared__ half2 sh_vlut[lut_h2_elems<V_BITS>()];

  init_lut256<K_BITS>(sh_klut, tid, compand_a);
  if constexpr (V_BITS != K_BITS) init_lut256<V_BITS>(sh_vlut, tid, compand_a);
  const half2* vlut_ptr = (V_BITS == K_BITS) ? sh_klut : sh_vlut;

  const half* q_ptr_lo = (m_lo < M_total) ? (q_rot + ((size_t)m_lo * num_q_heads + qh) * 256) : nullptr;
  const half* q_ptr_hi = (m_hi < M_total) ? (q_rot + ((size_t)m_hi * num_q_heads + qh) * 256) : nullptr;

  float o_frag[32][4] = {};
  float max_lo = -1e30f, l_lo = 0.0f;
  float max_hi = -1e30f, l_hi = 0.0f;

  const int cur_len_lo = (m_lo < M_total) ? min(total_seqlen, pos0 + m_lo + 1) : 0;
  const int cur_len_hi = (m_hi < M_total) ? min(total_seqlen, pos0 + m_hi + 1) : 0;
  const int cur_len_warp = min(total_seqlen, pos0 + min(M_total, m_warp + 16));
  const int my_slot = tid >> 3;
  const int my_sg   = tid & 7;

  RawSub256<K_BITS> k_reg = load_sub256_reg<K_BITS>(
      k_pages + ((size_t)pg0 * num_kv_heads + kvh) * page_bytes_256<K_BITS>(), tid);
  __syncthreads();

  for (int pg = pg0; pg < pg1; ++pg) {
    const int base = pg << 5;
    const int pg_lim = min(32, max_eff_len - base);
    const size_t pg_idx = (size_t)pg * num_kv_heads + kvh;

    // 1. Decode K page into sh_kv.k[32][264]
    if constexpr (K_BITS == 16) {
      uint4 z4 = make_uint4(0, 0, 0, 0);
      int i0 = tid, i1 = tid + 256, i2 = tid + 512, i3 = tid + 768;
      reinterpret_cast<uint4*>(sh_kv.k[i0 >> 5])[i0 & 31] = ((i0 >> 5) < pg_lim) ? k_reg.d0 : z4;
      reinterpret_cast<uint4*>(sh_kv.k[i1 >> 5])[i1 & 31] = ((i1 >> 5) < pg_lim) ? k_reg.d1 : z4;
      reinterpret_cast<uint4*>(sh_kv.k[i2 >> 5])[i2 & 31] = ((i2 >> 5) < pg_lim) ? k_reg.d2 : z4;
      reinterpret_cast<uint4*>(sh_kv.k[i3 >> 5])[i3 & 31] = ((i3 >> 5) < pg_lim) ? k_reg.d3 : z4;
    } else {
      uint4* dst = reinterpret_cast<uint4*>(sh_kv.k[my_slot] + my_sg * 32);
      if (my_slot < pg_lim) {
        half2 kh[16];
        decode_sub256_16h2<K_BITS>(k_reg, sh_klut, kh);
        dst[0] = *reinterpret_cast<uint4*>(&kh[0]); dst[1] = *reinterpret_cast<uint4*>(&kh[4]);
        dst[2] = *reinterpret_cast<uint4*>(&kh[8]); dst[3] = *reinterpret_cast<uint4*>(&kh[12]);
      } else {
        uint4 z4 = make_uint4(0, 0, 0, 0);
        dst[0] = z4; dst[1] = z4; dst[2] = z4; dst[3] = z4;
      }
    }
    if (base < n_sinks && k_sink != nullptr) {
      int p = base + my_slot;
      if (p < n_sinks && my_slot < pg_lim) {
        const uint4* s4 = reinterpret_cast<const uint4*>(k_sink + ((size_t)p * num_kv_heads + kvh) * 256 + my_sg * 32);
        uint4* d4 = reinterpret_cast<uint4*>(sh_kv.k[my_slot] + my_sg * 32);
        d4[0] = s4[0]; d4[1] = s4[1]; d4[2] = s4[2]; d4[3] = s4[3];
      }
    }
    __syncthreads();

    // 2. Prefetch V page into registers BEFORE Q@K^T
    RawSub256<V_BITS> v_reg = load_sub256_reg<V_BITS>(
        v_pages + pg_idx * page_bytes_256<V_BITS>(), tid);

    // 3. Full 16-row Q @ K^T using 2x-rate FP16-acc Tensor Cores + FP32 causal online softmax!
    const bool warp_active = (m_warp < M_total) && (base < cur_len_warp);
    uint32_t pa_lo[4] = {0u, 0u, 0u, 0u};
    uint32_t pa_hi[4] = {0u, 0u, 0u, 0u};
    if (warp_active) {
      uint32_t sh01[4] = {}, sh23[4] = {};
      #pragma unroll
      for (int ks = 0; ks < 16; ++ks) {
        int c0 = ks * 16 + t4 * 2;
        uint32_t a0 = q_ptr_lo ? __ldg(reinterpret_cast<const uint32_t*>(q_ptr_lo + c0))     : 0u;
        uint32_t a2 = q_ptr_lo ? __ldg(reinterpret_cast<const uint32_t*>(q_ptr_lo + c0 + 8)) : 0u;
        uint32_t a1 = q_ptr_hi ? __ldg(reinterpret_cast<const uint32_t*>(q_ptr_hi + c0))     : 0u;
        uint32_t a3 = q_ptr_hi ? __ldg(reinterpret_cast<const uint32_t*>(q_ptr_hi + c0 + 8)) : 0u;
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
          int kr = nt * 8 + gid;
          uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sh_kv.k[kr][c0]);
          uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sh_kv.k[kr][c0 + 8]);
          mma_m16n8k16_f16_f16(sh01[nt], sh23[nt], a0, a1, a2, a3, b0, b1);
        }
      }
      float s0[4], s1[4], s2[4], s3[4];
      #pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        float2 f01 = __half22float2(*reinterpret_cast<const half2*>(&sh01[nt]));
        float2 f23 = __half22float2(*reinterpret_cast<const half2*>(&sh23[nt]));
        s0[nt] = f01.x; s1[nt] = f01.y; s2[nt] = f23.x; s3[nt] = f23.y;
      }
      const int lim_lo = max(0, min(32, cur_len_lo - base));
      const int lim_hi = max(0, min(32, cur_len_hi - base));

      // Row lo (m_lo)
      if (lim_lo > 0) {
        float rmax = -1e30f;
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
          int col0 = nt * 8 + t4 * 2;
          if (col0     >= lim_lo) s0[nt] = -1e30f;
          if (col0 + 1 >= lim_lo) s1[nt] = -1e30f;
          rmax = fmaxf(rmax, fmaxf(s0[nt], s1[nt]));
        }
        rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffffu, rmax, 1));
        rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffffu, rmax, 2));
        float m_new = fmaxf(max_lo, rmax);
        float alpha = exp2f(max_lo - m_new);
        float lsum = 0.0f;
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
          int col0 = nt * 8 + t4 * 2;
          float p0 = (col0     < lim_lo) ? exp2f(s0[nt] - m_new) : 0.0f;
          float p1 = (col0 + 1 < lim_lo) ? exp2f(s1[nt] - m_new) : 0.0f;
          lsum += p0 + p1;
          half2 h01 = __floats2half2_rn(p0, p1);
          pa_lo[nt] = *reinterpret_cast<const uint32_t*>(&h01);
        }
        lsum += __shfl_xor_sync(0xffffffffu, lsum, 1);
        lsum += __shfl_xor_sync(0xffffffffu, lsum, 2);
        if (m_new > max_lo) {
          #pragma unroll
          for (int nt = 0; nt < 32; ++nt) { o_frag[nt][0] *= alpha; o_frag[nt][1] *= alpha; }
        }
        max_lo = m_new;
        l_lo = fmaf(l_lo, alpha, lsum);
      }

      // Row hi (m_hi)
      if (lim_hi > 0) {
        float rmax = -1e30f;
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
          int col0 = nt * 8 + t4 * 2;
          if (col0     >= lim_hi) s2[nt] = -1e30f;
          if (col0 + 1 >= lim_hi) s3[nt] = -1e30f;
          rmax = fmaxf(rmax, fmaxf(s2[nt], s3[nt]));
        }
        rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffffu, rmax, 1));
        rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffffu, rmax, 2));
        float m_new = fmaxf(max_hi, rmax);
        float alpha = exp2f(max_hi - m_new);
        float lsum = 0.0f;
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
          int col0 = nt * 8 + t4 * 2;
          float p0 = (col0     < lim_hi) ? exp2f(s2[nt] - m_new) : 0.0f;
          float p1 = (col0 + 1 < lim_hi) ? exp2f(s3[nt] - m_new) : 0.0f;
          lsum += p0 + p1;
          half2 h01 = __floats2half2_rn(p0, p1);
          pa_hi[nt] = *reinterpret_cast<const uint32_t*>(&h01);
        }
        lsum += __shfl_xor_sync(0xffffffffu, lsum, 1);
        lsum += __shfl_xor_sync(0xffffffffu, lsum, 2);
        if (m_new > max_hi) {
          #pragma unroll
          for (int nt = 0; nt < 32; ++nt) { o_frag[nt][2] *= alpha; o_frag[nt][3] *= alpha; }
        }
        max_hi = m_new;
        l_hi = fmaf(l_hi, alpha, lsum);
      }
    }
    __syncthreads();

    // 4. Decode V page into sh_kv.vt[256][34]
    if constexpr (V_BITS == 16) {
      auto scatter_u4 = [&](int idx, uint4 u) {
        int slot = idx >> 5, d0 = (idx & 31) * 8;
        if (slot >= pg_lim) u = make_uint4(0, 0, 0, 0);
        const half* hp = reinterpret_cast<const half*>(&u);
        #pragma unroll
        for (int j = 0; j < 8; ++j) sh_kv.vt[d0 + j][slot] = hp[j];
      };
      scatter_u4(tid, v_reg.d0); scatter_u4(tid + 256, v_reg.d1);
      scatter_u4(tid + 512, v_reg.d2); scatter_u4(tid + 768, v_reg.d3);
    } else {
      half2 vh[16];
      if (my_slot < pg_lim) decode_sub256_16h2<V_BITS>(v_reg, vlut_ptr, vh);
      else {
        #pragma unroll
        for (int j = 0; j < 16; ++j) vh[j] = __floats2half2_rn(0.0f, 0.0f);
      }
      const uint32_t* vu = reinterpret_cast<const uint32_t*>(vh);
      int d0 = my_sg * 32, slot_even = my_slot & ~1;
      bool is_odd = (my_slot & 1) != 0;
      #pragma unroll
      for (int j = 0; j < 16; ++j) {
        uint32_t mine = vu[j], peer = __shfl_xor_sync(0xffffffffu, mine, 8);
        uint32_t lo = is_odd ? (peer >> 16) : (mine & 0xffffu);
        uint32_t hi = is_odd ? (mine & 0xffff0000u) : ((peer & 0xffffu) << 16);
        *reinterpret_cast<uint32_t*>(&sh_kv.vt[d0 + j * 2 + (is_odd ? 1 : 0)][slot_even]) = lo | hi;
      }
    }
    if (base < n_sinks && v_sink != nullptr) {
      int p = base + my_slot;
      if (p < n_sinks && my_slot < pg_lim) {
        const half* src_v = v_sink + ((size_t)p * num_kv_heads + kvh) * 256 + my_sg * 32;
        int d0 = my_sg * 32;
        #pragma unroll
        for (int j = 0; j < 32; ++j) sh_kv.vt[d0 + j][my_slot] = src_v[j];
      }
    }
    __syncthreads();

    // 5. Prefetch NEXT page K while computing full 16-row P @ V!
    if (pg + 1 < pg1) {
      k_reg = load_sub256_reg<K_BITS>(
          k_pages + ((size_t)(pg + 1) * num_kv_heads + kvh) * page_bytes_256<K_BITS>(), tid);
    }
    if (warp_active) {
      // 2x-rate FP16-acc P @ V per 32-token page, folded into FP32 o_frag across pages (zero drift!)
      uint32_t pa0_0 = pa_lo[0], pa2_0 = pa_lo[1], pa1_0 = pa_hi[0], pa3_0 = pa_hi[1];
      uint32_t pa0_1 = pa_lo[2], pa2_1 = pa_lo[3], pa1_1 = pa_hi[2], pa3_1 = pa_hi[3];
      int kb0 = t4 * 2, kb1 = 16 + t4 * 2;
      #pragma unroll
      for (int nt = 0; nt < 32; ++nt) {
        int col = nt * 8 + gid;
        uint32_t d01 = 0u, d23 = 0u;
        uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sh_kv.vt[col][kb0]);
        uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sh_kv.vt[col][kb0 + 8]);
        mma_m16n8k16_f16_f16(d01, d23, pa0_0, pa1_0, pa2_0, pa3_0, b0, b1);
        uint32_t b2 = *reinterpret_cast<const uint32_t*>(&sh_kv.vt[col][kb1]);
        uint32_t b3 = *reinterpret_cast<const uint32_t*>(&sh_kv.vt[col][kb1 + 8]);
        mma_m16n8k16_f16_f16(d01, d23, pa0_1, pa1_1, pa2_1, pa3_1, b2, b3);
        float2 f01 = __half22float2(*reinterpret_cast<const half2*>(&d01));
        float2 f23 = __half22float2(*reinterpret_cast<const half2*>(&d23));
        o_frag[nt][0] += f01.x; o_frag[nt][1] += f01.y;
        o_frag[nt][2] += f23.x; o_frag[nt][3] += f23.y;
      }
    }
    __syncthreads();
  }

  constexpr float LN2 = 0.6931471805599453f;
  if (m_lo < M_total) {
    size_t base_r0 = (((size_t)m_lo * num_q_heads + qh) * num_splits + split) * 256;
    #pragma unroll
    for (int nt = 0; nt < 32; ++nt) {
      int c = nt * 8 + t4 * 2;
      part_o[base_r0 + c]     = o_frag[nt][0];
      part_o[base_r0 + c + 1] = o_frag[nt][1];
    }
    if (t4 == 0) {
      size_t ml_idx = (((size_t)m_lo * num_q_heads + qh) * num_splits + split) * 2;
      part_ml[ml_idx + 0] = max_lo * LN2;
      part_ml[ml_idx + 1] = l_lo;
    }
  }
  if (m_hi < M_total) {
    size_t base_r1 = (((size_t)m_hi * num_q_heads + qh) * num_splits + split) * 256;
    #pragma unroll
    for (int nt = 0; nt < 32; ++nt) {
      int c = nt * 8 + t4 * 2;
      part_o[base_r1 + c]     = o_frag[nt][2];
      part_o[base_r1 + c + 1] = o_frag[nt][3];
    }
    if (t4 == 0) {
      size_t ml_idx = (((size_t)m_hi * num_q_heads + qh) * num_splits + split) * 2;
      part_ml[ml_idx + 0] = max_hi * LN2;
      part_ml[ml_idx + 1] = l_hi;
    }
  }
}

#define INST_Q38_KV(KB, VB) \
  template __global__ void q38_kv256_store_h32_ind<KB, VB>(const half*, const half*, uint8_t*, uint8_t*, half*, half*, const int32_t*, int, int, float); \
  template __global__ void q38_kv256_attn_w8_ind<KB, VB>(const half*, const uint8_t*, const uint8_t*, const half*, const half*, float*, float*, const int32_t*, int, int, int, int, int, float); \
  template __global__ void q38_kv256_prefill_m128_ind<KB, VB>(const half*, const uint8_t*, const uint8_t*, const half*, const half*, float*, float*, const int32_t*, int, int, int, int, int, float);

INST_Q38_KV(16, 16)
INST_Q38_KV(8, 8)
INST_Q38_KV(4, 4)
INST_Q38_KV(4, 3)
INST_Q38_KV(3, 2)
INST_Q38_KV(2, 2)
