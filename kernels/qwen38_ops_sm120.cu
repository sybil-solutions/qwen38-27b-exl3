// qwen38_ops_sm120.cu - Blackwell sm_120 kernels for Qwen/Qwen3.8-27B
// (64L Dense Hybrid: 48 Gated DeltaNet + 16 GQA Full Attention HD=256 + SwiGLU MLP + DFlash-2 BLK=8)
// Compile: nvcc -arch=sm_120 -cubin -O3 --use_fast_math -o qwen38_ops_sm120.cubin qwen38_ops_sm120.cu

#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <math.h>

static constexpr int Q38_H       = 5120;
static constexpr int Q38_GDN_NK  = 16;
static constexpr int Q38_GDN_NV  = 48;
static constexpr int Q38_GDN_HD  = 128;
static constexpr int Q38_GDN_QKV = 10240; // 2048 + 2048 + 6144
static constexpr int Q38_GDN_V   = 6144;  // 48 * 128
static constexpr float Q38_GDN_RSCALE = 0.08838834764831845f; // 1/sqrt(128)

__device__ __forceinline__ float wsum32(float v) {
  #pragma unroll
  for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  return v;
}

__device__ __forceinline__ float bsum256(float v, float* sm) {
  int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
  v = wsum32(v);
  if (lane == 0) sm[wid] = v;
  __syncthreads();
  if (wid == 0) {
    v = (lane < (blockDim.x >> 5)) ? sm[lane] : 0.0f;
    v = wsum32(v);
    if (lane == 0) sm[0] = v;
  }
  __syncthreads();
  return sm[0];
}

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
    v0 = fmaf(v0, sgn, o0); v1 = fmaf(v1, sgn, o1);
    v2 = fmaf(v2, sgn, o2); v3 = fmaf(v3, sgn, o3);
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

// ============================================================================
// 1. Zero-H2D Mapped State + BF16 Embedding Ingress, RMSNorm (1+w & plain), Utils
// ============================================================================

// Copy 8-int d_io_state -> VRAM d_state AND convert [M, H] BF16 embeddings -> FP32 resid!
// Grid: (ceil(H / 256), M, 1), Block: (256, 1, 1)
extern "C" __global__ void q38_ingress_bf16_to_f32(
    const uint16_t* __restrict__ src_bf16, // [M, H] BF16 (in mapped pinned memory or VRAM!)
    const int32_t*  __restrict__ io_state, // [8] int32 (mapped pinned)
    int32_t*        __restrict__ d_state,  // [8] int32 (VRAM)
    float*          __restrict__ dst_f32,  // [M, H] FP32 (VRAM)
    int H)
{
  const int c = blockIdx.x * 256 + threadIdx.x;
  const int m = blockIdx.y;
  if (blockIdx.x == 0 && m == 0 && threadIdx.x < 8 && io_state != nullptr && d_state != nullptr) {
    d_state[threadIdx.x] = io_state[threadIdx.x];
  }
  if (c < H && src_bf16 != nullptr && dst_f32 != nullptr) {
    uint32_t u = (uint32_t)src_bf16[(size_t)m * H + c] << 16;
    dst_f32[(size_t)m * H + c] = __uint_as_float(u);
  }
}

// Wave 4: GPU-Cached Token Embedding Ingress (zero H2D on cache hit!)
// io_state[0..7] = state, io_toks[0..M-1] = token IDs; falls back to emb_fallback[m] if tok >= cache_n!
extern "C" __global__ void q38_ingress_cached_bf16_to_f32(
    const uint16_t* __restrict__ embed_cache,  // [cache_n, H] BF16 in VRAM
    const uint16_t* __restrict__ emb_fallback, // [M, H] BF16 fallback in VRAM
    const int32_t*  __restrict__ io_state,     // 8 int32
    const int32_t*  __restrict__ io_toks,      // M int32
    int32_t*        __restrict__ d_state,
    float*          __restrict__ resid,
    int H, int cache_n)
{
  const int c = blockIdx.x * 256 + threadIdx.x;
  const int m = blockIdx.y;
  if (blockIdx.x == 0 && m == 0 && threadIdx.x < 8 && io_state != nullptr && d_state != nullptr) {
    d_state[threadIdx.x] = io_state[threadIdx.x];
  }
  if (c < H) {
    int tok = io_toks[m];
    const uint16_t* src = (tok >= 0 && tok < cache_n)
        ? (embed_cache + (size_t)tok * H)
        : (emb_fallback + (size_t)m * H);
    uint32_t bits = (uint32_t)src[c] << 16;
    resid[(size_t)m * H + c] = __uint_as_float(bits);
  }
}

// Wave 4: Fused Greedy Verify Match + State Update + Cached Anchor Ingress + DF2 Mask Fill!
// Grid: (1, 1, 1), Block: (256, 1, 1) -> ~0.006 ms, eliminates the host roundtrip between verify & commit_draft!
extern "C" __global__ void q38_vcd_match_and_df2_ingress(
    const uint16_t* __restrict__ embed_cache, // [cache_n, H] BF16 in VRAM
    const float*    __restrict__ mask_row,    // [H] FP32
    const int32_t*  __restrict__ io_toks,     // [8] = [prev_anchor, draft_0..draft_6]
    int32_t*        __restrict__ d_out_ids,   // [16]: [0..7]=target argmax, [8]=n_acc, [9]=cache_hit, [10]=anchor
    int32_t*        __restrict__ d_state,     // updated in place for GDN commit + DF2 ctx_append + DF2 draft!
    float*          __restrict__ df2_res,     // [8, H] FP32
    int H, int cache_n)
{
  __shared__ int sh_anchor;
  const int tid = threadIdx.x;
  if (tid == 0) {
    int k = d_state[6];
    int n_acc = 1;
    for (int j = 0; j < k; ++j) {
      if (d_out_ids[j] == io_toks[j + 1]) n_acc++;
      else break;
    }
    int anchor = d_out_ids[n_acc - 1];
    bool stop = false;
    for (int j = 0; j < n_acc; ++j) {
      int t = d_out_ids[j];
      if (t == 248046 || t == 248044) { stop = true; break; }
    }
    int cache_hit = (!stop && anchor >= 0 && anchor < cache_n) ? 1 : 0;
    int ctx_after = d_state[4] + n_acc;
    d_state[0] = ctx_after;   // DF2 draft pos0
    d_state[1] = ctx_after;
    d_state[3] = n_acc;       // GDN commit + DF2 ring write count
    d_state[5] = ctx_after;   // DF2 ctx_len after append
    d_state[6] = cache_hit;
    d_state[7] = anchor;
    d_out_ids[8]  = n_acc;
    d_out_ids[9]  = cache_hit;
    d_out_ids[10] = anchor;
    sh_anchor = cache_hit ? anchor : 0;
  }
  __syncthreads();
  const uint16_t* src = embed_cache + (size_t)sh_anchor * H;
  for (int col = tid; col < H; col += 256) {
    uint32_t bits = (uint32_t)src[col] << 16;
    df2_res[col] = __uint_as_float(bits);
    float mv = mask_row[col];
    #pragma unroll
    for (int r = 1; r < 8; ++r) df2_res[(size_t)r * H + col] = mv;
  }
}

// Qwen3.5/3.8 Zero-Centered RMSNorm: y = x * rsqrt(mean(x^2) + eps) * (1.0 + w)
// Grid: (M, 1, 1), Block: (256, 1, 1)
extern "C" __global__ void q38_rmsnorm_1p_f32_to_f16(
    const float* __restrict__ x, const float* __restrict__ w, half* __restrict__ out,
    int H, float eps)
{
  int row = blockIdx.x;
  const float* xr = x + (size_t)row * H;
  half* yr = out + (size_t)row * H;
  float ss = 0.0f;
  for (int i = threadIdx.x; i < H; i += 256) { float v = xr[i]; ss = fmaf(v, v, ss); }
  __shared__ float sm[16];
  float inv = rsqrtf(bsum256(ss, sm) / (float)H + eps);
  for (int i = threadIdx.x; i < H; i += 256) yr[i] = __float2half_rn(xr[i] * inv * (1.0f + w[i]));
}

// Fused resid += y_sub + Zero-Centered RMSNorm (1.0 + w)!
extern "C" __global__ void q38_add_rmsnorm_1p_f32_to_f16(
    float*       __restrict__ resid, const float* __restrict__ y_sub,
    const float* __restrict__ w,     half*        __restrict__ out,
    int H, float eps)
{
  int row = blockIdx.x;
  float* rr = resid + (size_t)row * H;
  const float* yr = y_sub + (size_t)row * H;
  half* orow = out + (size_t)row * H;
  float ss = 0.0f;
  for (int i = threadIdx.x; i < H; i += 256) { float v = rr[i] + yr[i]; rr[i] = v; ss = fmaf(v, v, ss); }
  __shared__ float sm[16];
  float inv = rsqrtf(bsum256(ss, sm) / (float)H + eps);
  for (int i = threadIdx.x; i < H; i += 256) orow[i] = __float2half_rn(rr[i] * inv * (1.0f + w[i]));
}

// Plain RMSNorm (NO +1.0 — used by DFlash-2!)
extern "C" __global__ void q38_rmsnorm_plain_f32_to_f16(
    const float* __restrict__ x, const float* __restrict__ w, half* __restrict__ out,
    int H, float eps)
{
  int row = blockIdx.x;
  const float* xr = x + (size_t)row * H;
  half* yr = out + (size_t)row * H;
  float ss = 0.0f;
  for (int i = threadIdx.x; i < H; i += 256) { float v = xr[i]; ss = fmaf(v, v, ss); }
  __shared__ float sm[16];
  float inv = rsqrtf(bsum256(ss, sm) / (float)H + eps);
  for (int i = threadIdx.x; i < H; i += 256) yr[i] = __float2half_rn(xr[i] * inv * w[i]);
}

extern "C" __global__ void q38_rmsnorm_plain_f16_to_f16(
    const half* __restrict__ x, const float* __restrict__ w, half* __restrict__ out,
    int H, float eps)
{
  int row = blockIdx.x;
  const half* xr = x + (size_t)row * H;
  half* yr = out + (size_t)row * H;
  float ss = 0.0f;
  for (int i = threadIdx.x; i < H; i += 256) { float v = __half2float(xr[i]); ss = fmaf(v, v, ss); }
  __shared__ float sm[16];
  float inv = rsqrtf(bsum256(ss, sm) / (float)H + eps);
  for (int i = threadIdx.x; i < H; i += 256) yr[i] = __float2half_rn(__half2float(xr[i]) * inv * w[i]);
}

extern "C" __global__ void q38_add_f32(float* __restrict__ dst, const float* __restrict__ src, int n) {
  int i = blockIdx.x * 256 + threadIdx.x;
  if (i < n) dst[i] += src[i];
}

extern "C" __global__ void q38_swiglu_f16(const half* __restrict__ g, const half* __restrict__ u, half* __restrict__ o, int n) {
  int i = blockIdx.x * 256 + threadIdx.x;
  if (i < n) {
    float gv = __half2float(g[i]);
    float uv = __half2float(u[i]);
    o[i] = __float2half_rn((gv / (1.0f + expf(-gv))) * uv);
  }
}

extern "C" __global__ void q38_zero_u32(uint32_t* __restrict__ dst, int n) {
  int i = blockIdx.x * 256 + threadIdx.x;
  if (i < n) dst[i] = 0u;
}

extern "C" __global__ void q38_argmax_f32(const float* __restrict__ logits, int32_t* __restrict__ out_ids, int vocab, int stride) {
  int row = blockIdx.x;
  const float* x = logits + (size_t)row * stride;
  int tid = threadIdx.x;
  float bv = -1e30f; int bi = 0;
  for (int i = tid; i < vocab; i += 512) {
    float v = x[i];
    if (v > bv) { bv = v; bi = i; }
  }
  __shared__ float sv[512];
  __shared__ int   si[512];
  sv[tid] = bv; si[tid] = bi;
  __syncthreads();
  for (int s = 256; s > 0; s >>= 1) {
    if (tid < s && sv[tid + s] > sv[tid]) { sv[tid] = sv[tid + s]; si[tid] = si[tid + s]; }
    __syncthreads();
  }
  if (tid == 0) out_ids[row] = si[0];
}

// ============================================================================
// 2. Gated DeltaNet Linear Attention (48 Layers, NK=16, NV=48, HD=128, swish gate!)
// ============================================================================

// Fused a_proj [48, 5120] + b_proj [48, 5120] -> a_out [M, 48], b_out [M, 48]
// Grid: (96, ceil(M / 8), 1), Block: (128, 1, 1)
extern "C" __global__ void q38_gdn_ab_f16(
    const half* __restrict__ W_a,
    const half* __restrict__ W_b,
    const half* __restrict__ X,
    float*      __restrict__ a_out,
    float*      __restrict__ b_out,
    int M)
{
  const int row = blockIdx.x;
  const int m0 = blockIdx.y * 8;
  const int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
  const int mb = min(8, M - m0);
  if (row >= 96 || mb <= 0) return;
  const bool is_b = (row >= 48);
  const int r = is_b ? (row - 48) : row;
  const half2* wp = reinterpret_cast<const half2*>((is_b ? W_b : W_a) + (size_t)r * Q38_H);
  float acc[8] = {};
  for (int i = tid; i < (Q38_H >> 1); i += 128) {
    half2 wv = __ldg(&wp[i]);
    float w0 = __half2float(__low2half(wv)), w1 = __half2float(__high2half(wv));
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
      if (j < mb) {
        half2 xv = __ldg(&reinterpret_cast<const half2*>(X + (size_t)(m0 + j) * Q38_H)[i]);
        acc[j] = fmaf(__half2float(__low2half(xv)), w0, fmaf(__half2float(__high2half(xv)), w1, acc[j]));
      }
    }
  }
  __shared__ float sm[4][8];
  #pragma unroll
  for (int j = 0; j < 8; ++j) {
    if (j < mb) { float s = wsum32(acc[j]); if (lane == 0) sm[wid][j] = s; }
  }
  __syncthreads();
  if (tid < mb) {
    float v = sm[0][tid] + sm[1][tid] + sm[2][tid] + sm[3][tid];
    (is_b ? b_out : a_out)[(size_t)(m0 + tid) * Q38_GDN_NV + r] = v;
  }
}

// Causal Conv1d (k=4, 10240 ch, BF16 weights) + SiLU + optional FP32 staging!
// Grid: (10240 / 256 = 40, 1, 1), Block: (256, 1, 1)
extern "C" __global__ void q38_gdn_conv_silu_f32(
    const float*         __restrict__ qkv_in,
    float*               __restrict__ conv_state, // [3, 10240]
    const __nv_bfloat16* __restrict__ conv_w,     // [10240, 4]
    float*               __restrict__ qkv_out,
    float*               __restrict__ rep_raw,    // NULL or [M, 10240]
    float*               __restrict__ rep_silu,   // NULL or [M, 10240]
    int M, int write_cs)
{
  const int c = blockIdx.x * 256 + threadIdx.x;
  if (c >= Q38_GDN_QKV) return;
  const __nv_bfloat16* w = conv_w + c * 4;
  float w0 = __bfloat162float(w[0]), w1 = __bfloat162float(w[1]);
  float w2 = __bfloat162float(w[2]), w3 = __bfloat162float(w[3]);
  float s0 = conv_state[0 * Q38_GDN_QKV + c];
  float s1 = conv_state[1 * Q38_GDN_QKV + c];
  float s2 = conv_state[2 * Q38_GDN_QKV + c];
  for (int m = 0; m < M; ++m) {
    size_t idx = (size_t)m * Q38_GDN_QKV + c;
    float s3 = qkv_in[idx];
    if (rep_raw != nullptr) rep_raw[idx] = s3;
    float y = fmaf(s0, w0, fmaf(s1, w1, fmaf(s2, w2, s3 * w3)));
    float sy = y / (1.0f + expf(-y));
    qkv_out[idx] = sy;
    if (rep_silu != nullptr) rep_silu[idx] = sy;
    s0 = s1; s1 = s2; s2 = s3;
  }
  if (write_cs) {
    conv_state[0 * Q38_GDN_QKV + c] = s0;
    conv_state[1 * Q38_GDN_QKV + c] = s1;
    conv_state[2 * Q38_GDN_QKV + c] = s2;
  }
}

// Register-resident FP32-state GDN DeltaNet scan (kh = vh / 3, 48 value heads x 4 col-blocks = 192 CTAs!)
// Grid: (48, 4, 1), Block: (128, 1, 1) -> 32 FP32 state regs/thr, 0 spill!
extern "C" __global__ __launch_bounds__(128, 4)
void q38_gdn_delta_scan_f32(
    const float* __restrict__ qkv_m,     // [M, 10240] (post conv+silu)
    const float* __restrict__ b_in_m,    // [M, 48]
    const float* __restrict__ a_in_m,    // [M, 48]
    const float* __restrict__ dt_bias,   // [48] FP32
    const float* __restrict__ exp_a_log, // [48] FP32 (precomputed exp(A_log)!)
    float*       __restrict__ S_all,     // [48, 128, 128] FP32
    float*       __restrict__ out_raw_m, // [M, 6144] FP32
    int M, int write_s)
{
  const int vh = blockIdx.x;
  const int cb = blockIdx.y;
  const int kh = vh / 3; // 48 value heads / 16 key heads = 3!
  const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
  const int j = cb * 32 + lane;
  const int r0 = wid * 32;

  float* Sp = S_all + (size_t)vh * 16384ULL;
  float s_reg[32];
  #pragma unroll
  for (int r = 0; r < 32; ++r) s_reg[r] = Sp[(r0 + r) * 128 + j];

  const float dt_b = dt_bias[vh];
  const float ea   = exp_a_log[vh];

  __shared__ float sh_q[128], sh_k[128];
  __shared__ float sh_pred[4][32], sh_out[4][32];

  for (int m = 0; m < M; ++m) {
    const float* qkv = qkv_m + (size_t)m * Q38_GDN_QKV;
    if (wid == 0) {
      float4 qv = *reinterpret_cast<const float4*>(qkv + kh * 128 + lane * 4);
      float inv = rsqrtf(wsum32(qv.x*qv.x + qv.y*qv.y + qv.z*qv.z + qv.w*qv.w) + 1e-6f);
      *reinterpret_cast<float4*>(sh_q + lane * 4) = make_float4(qv.x*inv, qv.y*inv, qv.z*inv, qv.w*inv);
    } else if (wid == 1) {
      float4 kv = *reinterpret_cast<const float4*>(qkv + 2048 + kh * 128 + lane * 4);
      float inv = rsqrtf(wsum32(kv.x*kv.x + kv.y*kv.y + kv.z*kv.z + kv.w*kv.w) + 1e-6f);
      *reinterpret_cast<float4*>(sh_k + lane * 4) = make_float4(kv.x*inv, kv.y*inv, kv.z*inv, kv.w*inv);
    }
    __syncthreads();

    float beta_h = 1.0f / (1.0f + expf(-b_in_m[(size_t)m * Q38_GDN_NV + vh]));
    float av = a_in_m[(size_t)m * Q38_GDN_NV + vh] + dt_b;
    float sp = (av > 20.0f) ? av : log1pf(expf(av));
    float g_h = expf(-sp * ea);

    float pred = 0.0f;
    #pragma unroll
    for (int r = 0; r < 32; ++r) pred = fmaf(sh_k[r0 + r], s_reg[r], pred);
    sh_pred[wid][lane] = pred;
    __syncthreads();

    float pred_tot = sh_pred[0][lane] + sh_pred[1][lane] + sh_pred[2][lane] + sh_pred[3][lane];
    float vv = qkv[4096 + vh * 128 + j];
    float v_delta = (vv - pred_tot * g_h) * beta_h;

    float out_p = 0.0f;
    #pragma unroll
    for (int r = 0; r < 32; ++r) {
      float s_new = fmaf(s_reg[r], g_h, sh_k[r0 + r] * v_delta);
      s_reg[r] = s_new;
      out_p = fmaf(sh_q[r0 + r], s_new, out_p);
    }
    sh_out[wid][lane] = out_p;
    __syncthreads();
    if (wid == 0) {
      float out_tot = sh_out[0][lane] + sh_out[1][lane] + sh_out[2][lane] + sh_out[3][lane];
      out_raw_m[(size_t)m * Q38_GDN_V + vh * 128 + j] = out_tot * Q38_GDN_RSCALE;
    }
    __syncthreads();
  }

  if (write_s) {
    #pragma unroll
    for (int r = 0; r < 32; ++r) Sp[(r0 + r) * 128 + j] = s_reg[r];
  }
}

// Fused ALL-48-LAYER GDN Conv Commit in 1 kernel launch! Grid: (40, 48, 1), Block: (256, 1, 1)
extern "C" __global__ void q38_gdn_conv_commit_all48(
    float* const*       __restrict__ cs_ptrs,
    const float* const* __restrict__ raw_ptrs,
    const int32_t*      __restrict__ d_state)
{
  const int n_acc = d_state[3];
  if (n_acc <= 0) return;
  const int c = blockIdx.x * 256 + threadIdx.x;
  const int li = blockIdx.y;
  if (c >= Q38_GDN_QKV) return;
  float* cs = cs_ptrs[li];
  const float* raw = raw_ptrs[li];
  float s0 = cs[0 * Q38_GDN_QKV + c];
  float s1 = cs[1 * Q38_GDN_QKV + c];
  float s2 = cs[2 * Q38_GDN_QKV + c];
  for (int m = 0; m < n_acc; ++m) {
    s0 = s1; s1 = s2; s2 = raw[(size_t)m * Q38_GDN_QKV + c];
  }
  cs[0 * Q38_GDN_QKV + c] = s0;
  cs[1 * Q38_GDN_QKV + c] = s1;
  cs[2 * Q38_GDN_QKV + c] = s2;
}

// Fused ALL-48-LAYER GDN DeltaNet State Commit in 1 kernel launch! Grid: (48, 4, 48), Block: (128, 1, 1)
extern "C" __global__ __launch_bounds__(128, 4)
void q38_gdn_delta_commit_all48(
    const float* const* __restrict__ silu_ptrs,
    const float* const* __restrict__ b_ptrs,
    const float* const* __restrict__ a_ptrs,
    const float* const* __restrict__ dtb_ptrs,
    const float* const* __restrict__ ea_ptrs,
    float* const*       __restrict__ ssm_ptrs,
    const int32_t*      __restrict__ d_state)
{
  const int n_acc = d_state[3];
  if (n_acc <= 0) return;
  const int vh = blockIdx.x, cb = blockIdx.y, li = blockIdx.z;
  const int kh = vh / 3;
  const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
  const int j = cb * 32 + lane, r0 = wid * 32;

  const float* qkv_m = silu_ptrs[li];
  const float* b_in  = b_ptrs[li];
  const float* a_in  = a_ptrs[li];
  const float dt_b   = dtb_ptrs[li][vh];
  const float ea     = ea_ptrs[li][vh];
  float* Sp          = ssm_ptrs[li] + (size_t)vh * 16384ULL;

  float s_reg[32];
  #pragma unroll
  for (int r = 0; r < 32; ++r) s_reg[r] = Sp[(r0 + r) * 128 + j];

  __shared__ float sh_k[128], sh_pred[4][32];
  for (int m = 0; m < n_acc; ++m) {
    const float* qkv = qkv_m + (size_t)m * Q38_GDN_QKV;
    if (wid == 0) {
      float4 kv = *reinterpret_cast<const float4*>(qkv + 2048 + kh * 128 + lane * 4);
      float inv = rsqrtf(wsum32(kv.x*kv.x + kv.y*kv.y + kv.z*kv.z + kv.w*kv.w) + 1e-6f);
      *reinterpret_cast<float4*>(sh_k + lane * 4) = make_float4(kv.x*inv, kv.y*inv, kv.z*inv, kv.w*inv);
    }
    __syncthreads();
    float beta_h = 1.0f / (1.0f + expf(-b_in[(size_t)m * Q38_GDN_NV + vh]));
    float av = a_in[(size_t)m * Q38_GDN_NV + vh] + dt_b;
    float sp = (av > 20.0f) ? av : log1pf(expf(av));
    float g_h = expf(-sp * ea);

    float pred = 0.0f;
    #pragma unroll
    for (int r = 0; r < 32; ++r) pred = fmaf(sh_k[r0 + r], s_reg[r], pred);
    sh_pred[wid][lane] = pred;
    __syncthreads();
    float pred_tot = sh_pred[0][lane] + sh_pred[1][lane] + sh_pred[2][lane] + sh_pred[3][lane];
    float v_delta = (qkv[4096 + vh * 128 + j] - pred_tot * g_h) * beta_h;
    #pragma unroll
    for (int r = 0; r < 32; ++r) s_reg[r] = fmaf(s_reg[r], g_h, sh_k[r0 + r] * v_delta);
    __syncthreads();
  }
  #pragma unroll
  for (int r = 0; r < 32; ++r) Sp[(r0 + r) * 128 + j] = s_reg[r];
}

// GDN Output Plain RMSNorm (NO +1.0) * SiLU(z) (output_gate_type="swish"!) -> FP16 [M, 6144]
// Grid: (48, M, 1), Block: (32, 1, 1)
extern "C" __global__ void q38_gdn_rmsnorm_silu_gate(
    const float* __restrict__ out_raw_m,
    const float* __restrict__ z_in_m,
    const float* __restrict__ norm_w, // [128] FP32 plain weight!
    half*        __restrict__ out_fp16_m,
    int M, float eps)
{
  int lane = threadIdx.x, vh = blockIdx.x, m = blockIdx.y;
  if (m >= M) return;
  size_t off = (size_t)m * Q38_GDN_V + vh * 128 + lane * 4;
  float4 v = *reinterpret_cast<const float4*>(out_raw_m + off);
  float rstd = rsqrtf(wsum32(v.x*v.x + v.y*v.y + v.z*v.z + v.w*v.w) * (1.0f / 128.0f) + eps);
  float4 zv = *reinterpret_cast<const float4*>(z_in_m + off);
  auto silu = [](float x) { return x / (1.0f + expf(-x)); };
  float w0 = norm_w[lane*4 + 0], w1 = norm_w[lane*4 + 1], w2 = norm_w[lane*4 + 2], w3 = norm_w[lane*4 + 3];
  half* dst = out_fp16_m + off;
  *reinterpret_cast<half2*>(dst)     = __floats2half2_rn(v.x * rstd * w0 * silu(zv.x), v.y * rstd * w1 * silu(zv.y));
  *reinterpret_cast<half2*>(dst + 2) = __floats2half2_rn(v.z * rstd * w2 * silu(zv.z), v.w * rstd * w3 * silu(zv.w));
}

// ============================================================================
// 3. Full GQA Attention Fused Q/Gate Deinterleave + (1+w) QK-Norm + 64-dim NeoX Partial RoPE + H32 Q-Rot!
// Grid: (NQ + NKV = 28, M, 1), Block: (64, 1, 1) -> warp 0: dims 0..127, warp 1: dims 128..255
// ============================================================================
extern "C" __global__ void q38_qk_deinterleave_norm_rope_h32_ind(
    const half*    __restrict__ qg_in,   // [M, NQ, 2, 256] interleaved [Q_h, G_h]
    half*          __restrict__ k_inout, // [M, NKV, 256] in-place norm + partial RoPE
    half*          __restrict__ q_rot,   // [M, NQ, 256] H32-rotated * sm_scale * LOG2E
    half*          __restrict__ g_out,   // [M, NQ, 256] extracted gate
    const float*   __restrict__ q_norm_w,// [256] FP32 (zero-centered -> 1+w!)
    const float*   __restrict__ k_norm_w,// [256] FP32 (zero-centered -> 1+w!)
    const int32_t* __restrict__ d_state, // d_state[0] = pos0
    int NQ, int NKV, float eps, float rope_theta, float sm_scale)
{
  const int h = blockIdx.x, m = blockIdx.y;
  const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
  const bool is_q = (h < NQ);
  const int pos = d_state[0] + m;
  constexpr float LOG2E = 1.4426950408889634f;

  // Load 4 elements per thread (64 threads * 4 = 256 dims!)
  const int d0 = wid * 128 + lane * 4;
  const half* src;
  const float* nw;
  if (is_q) {
    src = qg_in + ((size_t)m * NQ + h) * 512;
    nw  = q_norm_w;
    // Copy Gate half [256..511] straight to g_out!
    const half2* gsrc = reinterpret_cast<const half2*>(src + 256 + d0);
    half2* gdst = reinterpret_cast<half2*>(g_out + ((size_t)m * NQ + h) * 256 + d0);
    gdst[0] = gsrc[0]; gdst[1] = gsrc[1];
  } else {
    int kh = h - NQ;
    src = k_inout + ((size_t)m * NKV + kh) * 256;
    nw  = k_norm_w;
  }

  const half2* sp = reinterpret_cast<const half2*>(src + d0);
  half2 h01 = sp[0], h23 = sp[1];
  float v0 = __half2float(__low2half(h01)), v1 = __half2float(__high2half(h01));
  float v2 = __half2float(__low2half(h23)), v3 = __half2float(__high2half(h23));

  // RMSNorm across all 256 dims (2 warps)
  float ss = wsum32(v0*v0 + v1*v1 + v2*v2 + v3*v3);
  __shared__ float sh_ss[2];
  __shared__ float sh_v[256];
  if (lane == 0) sh_ss[wid] = ss;
  __syncthreads();
  float inv = rsqrtf((sh_ss[0] + sh_ss[1]) * (1.0f / 256.0f) + eps);

  sh_v[d0 + 0] = v0 * inv * (1.0f + nw[d0 + 0]);
  sh_v[d0 + 1] = v1 * inv * (1.0f + nw[d0 + 1]);
  sh_v[d0 + 2] = v2 * inv * (1.0f + nw[d0 + 2]);
  sh_v[d0 + 3] = v3 * inv * (1.0f + nw[d0 + 3]);
  __syncthreads();

  // Partial NeoX RoPE on first 64 dims (pairs (i, i+32) for i in 0..31)!
  if (wid == 0) {
    int i = lane; // 0..31
    float freq = powf(rope_theta, -2.0f * (float)i / 64.0f);
    float ang = (float)pos * freq;
    float s_a, c_a;
    __sincosf(ang, &s_a, &c_a);
    float x0 = sh_v[i], x1 = sh_v[i + 32];
    sh_v[i]      = fmaf(x0, c_a, -x1 * s_a);
    sh_v[i + 32] = fmaf(x0, s_a,  x1 * c_a);
  }
  __syncthreads();

  v0 = sh_v[d0 + 0]; v1 = sh_v[d0 + 1]; v2 = sh_v[d0 + 2]; v3 = sh_v[d0 + 3];
  if (is_q) {
    // Pre-rotate Q by H32 * sm_scale * LOG2E (independent 128-dim halves!)
    had32_128(v0, v1, v2, v3, lane);
    float qs = sm_scale * LOG2E;
    half2* qd = reinterpret_cast<half2*>(q_rot + ((size_t)m * NQ + h) * 256 + d0);
    qd[0] = __floats2half2_rn(v0 * qs, v1 * qs);
    qd[1] = __floats2half2_rn(v2 * qs, v3 * qs);
  } else {
    int kh = h - NQ;
    half2* kd = reinterpret_cast<half2*>(k_inout + ((size_t)m * NKV + kh) * 256 + d0);
    kd[0] = __floats2half2_rn(v0, v1);
    kd[1] = __floats2half2_rn(v2, v3);
  }
}

// ============================================================================
// 4. DFlash-2 Fast Blackwell W4A16 (Group-128 INT4) & W8A16 (Per-Channel INT8) GEMMs!
//    Designed for M=1..128 (hot path M=8 draft pass -> >350 GB/s, 0 spill!).
//    Grid: (N / 32, ceil(M / 8), 1), Block: (128, 1, 1) -> 4 warps x 8 out-cols = 32 cols/CTA!
// ============================================================================

// W4A16 Group-128 Symmetric INT4 GEMM: W_q [N, K/8] uint32 (nibble = q + 8 in 0..15), W_sc [N, K/128] FP16
// Each warp computes 8 output columns x up to 8 rows using Tensor Core m16n8k16!
template <bool FP32_OUT>
__global__ __launch_bounds__(128, 4)
void q38_w4_gemm_f16_kernel(
    const half*     __restrict__ A,    // [M, K] FP16
    const uint32_t* __restrict__ W_q,  // [N, K/8] uint32 (8 nibbles/word, biased by +8)
    const half*     __restrict__ W_sc, // [N, K/128] FP16
    void*           __restrict__ C,    // [M, N] FP16 or FP32
    int M, int K, int N)
{
  const int n0 = blockIdx.x * 32;
  const int m0 = blockIdx.y * 8;
  const int mb = min(8, M - m0);
  if (n0 >= N || mb <= 0) return;

  const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
  const int gid = lane >> 2, t4 = lane & 3; // gid=0..7 (rows/cols), t4=0..3 (k-pair)
  const int my_n = n0 + wid * 8 + gid;      // 1 weight column per gid for B!
  const int num_g = K >> 7;                 // K / 128 groups!

  __shared__ half sh_a[8][136]; // 2176 B -> 8 rows x 128 k-chunk!
  float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;

  const uint32_t* wq_row = W_q  + (size_t)my_n * (K >> 3);
  const half*     ws_row = W_sc + (size_t)my_n * num_g;

  for (int g = 0; g < num_g; ++g) {
    // Cooperatively load A[m0..m0+mb-1, g*128..g*128+127] (8*128 = 1024 halves = 128 uint4 -> 1 uint4/thr!)
    int r = tid >> 4;         // 0..7
    int c8 = (tid & 15) * 8;  // 0,8,..,120
    uint4 av = (r < mb)
        ? __ldg(reinterpret_cast<const uint4*>(A + (size_t)(m0 + r) * K + g * 128 + c8))
        : make_uint4(0u, 0u, 0u, 0u);
    *reinterpret_cast<uint4*>(&sh_a[r][c8]) = av;
    __syncthreads();

    float sc = (my_n < N) ? __half2float(__ldg(&ws_row[g])) : 0.0f;
    // Load 16 uint32 (= 128 nibbles) across 4 t4 lanes -> 4 uint32 per lane!
    // Wait: mma m16n8k16 expects B frag (b0, b1):
    //   b0 = (col=gid, k=t4*2, t4*2+1), b1 = (col=gid, k=t4*2+8, t4*2+9)!
    // Each ks in 0..7 covers 16 k-values: k_base = ks * 16!
    // Within each ks, lane (gid, t4) needs 4 weights: k = k_base + t4*2 + {0,1,8,9}.
    // Since 1 uint32 holds 8 consecutive nibbles (k0..k0+7):
    //   w_lo = wq_row[g*16 + ks*2 + 0] holds k = k_base + 0..7 -> extract nibble (t4*2) and (t4*2+1)!
    //   w_hi = wq_row[g*16 + ks*2 + 1] holds k = k_base + 8..15 -> extract nibble (t4*2) and (t4*2+1)!
    const int sh_nib = t4 * 8; // 0, 8, 16, 24 bits!
    #pragma unroll
    for (int ks = 0; ks < 8; ++ks) {
      int k_off = ks * 16 + t4 * 2;
      uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sh_a[gid][k_off]);
      uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sh_a[gid][k_off + 8]);
      uint32_t w_lo = (my_n < N) ? __ldg(&wq_row[g * 16 + ks * 2 + 0]) : 0x88888888u;
      uint32_t w_hi = (my_n < N) ? __ldg(&wq_row[g * 16 + ks * 2 + 1]) : 0x88888888u;
      int q0 = (int)((w_lo >> sh_nib) & 0xfu) - 8;
      int q1 = (int)((w_lo >> (sh_nib + 4)) & 0xfu) - 8;
      int q2 = (int)((w_hi >> sh_nib) & 0xfu) - 8;
      int q3 = (int)((w_hi >> (sh_nib + 4)) & 0xfu) - 8;
      half2 hb0 = __floats2half2_rn((float)q0 * sc, (float)q1 * sc);
      half2 hb1 = __floats2half2_rn((float)q2 * sc, (float)q3 * sc);
      uint32_t b0 = *reinterpret_cast<const uint32_t*>(&hb0);
      uint32_t b1 = *reinterpret_cast<const uint32_t*>(&hb1);
      mma_m16n8k16_f32_f16(d0, d1, d2, d3, a0, 0u, a2, 0u, b0, b1);
    }
    __syncthreads();
  }

  // Write results: row = m0 + gid, cols = n0 + wid*8 + t4*2 + {0, 1}!
  if (gid < mb) {
    int c0 = n0 + wid * 8 + t4 * 2;
    if (c0 + 1 < N) {
      if constexpr (FP32_OUT) {
        float* out = reinterpret_cast<float*>(C) + (size_t)(m0 + gid) * N + c0;
        out[0] = d0; out[1] = d1;
      } else {
        half* out = reinterpret_cast<half*>(C) + (size_t)(m0 + gid) * N + c0;
        *reinterpret_cast<half2*>(out) = __floats2half2_rn(d0, d1);
      }
    }
  }
}

template __global__ void q38_w4_gemm_f16_kernel<false>(const half*, const uint32_t*, const half*, void*, int, int, int);
template __global__ void q38_w4_gemm_f16_kernel<true>(const half*, const uint32_t*, const half*, void*, int, int, int);

// Warp-Coalesced W4A16 Group-128 INT4 GEMM (M_TILE=16, N_TILE=32, 100% coalesced 128B sectors!)
// W_q layout: [N/32, K/128, 4, 8, 8] uint2; W_sc layout: [N/32, K/128, 32] FP16
// Grid: (N / 32, ceil(M / 16), 1), Block: (128, 1, 1)
template <bool FP32_OUT>
__global__ __launch_bounds__(128, 4)
void q38_w4_gemm_coal_f16_kernel(
    const half*  __restrict__ A,
    const uint2* __restrict__ W_q,
    const half*  __restrict__ W_sc,
    void*        __restrict__ C,
    int M, int K, int N)
{
  const int nb = blockIdx.x;
  const int n0 = nb * 32;
  const int m0 = blockIdx.y * 16;
  const int mb = min(16, M - m0);
  if (n0 >= N || mb <= 0) return;

  const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
  const int gid = lane >> 2, t4 = lane & 3;
  const int num_g = K >> 7;
  const int sh_nib = t4 * 8;

  __shared__ half sh_a[16][136]; // 4,352 B -> 16 rows x 128 k-chunk!
  float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;

  const uint2* wq_blk = W_q  + ((size_t)nb * num_g) * 256; // 4*8*8 = 256 uint2 per group
  const half*  ws_blk = W_sc + ((size_t)nb * num_g) * 32;
  const int r0 = tid >> 4;
  const int r1 = r0 + 8;
  const int c8 = (tid & 15) * 8;

  for (int g = 0; g < num_g; ++g) {
    uint4 av0 = (r0 < mb)
        ? __ldg(reinterpret_cast<const uint4*>(A + (size_t)(m0 + r0) * K + g * 128 + c8))
        : make_uint4(0u, 0u, 0u, 0u);
    uint4 av1 = (r1 < mb)
        ? __ldg(reinterpret_cast<const uint4*>(A + (size_t)(m0 + r1) * K + g * 128 + c8))
        : make_uint4(0u, 0u, 0u, 0u);
    *reinterpret_cast<uint4*>(&sh_a[r0][c8]) = av0;
    *reinterpret_cast<uint4*>(&sh_a[r1][c8]) = av1;
    __syncthreads();

    half sc_h = __ldg(&ws_blk[g * 32 + wid * 8 + gid]);
    half2 sc_h2 = __half2half2(sc_h);
    const half2 bias_h2 = __float2half2_rn(1032.0f);
    const uint2* wq_wg = wq_blk + g * 256 + wid * 64;
    #pragma unroll
    for (int ks = 0; ks < 8; ++ks) {
      int k_off = ks * 16 + t4 * 2;
      uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sh_a[gid][k_off]);
      uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sh_a[gid][k_off + 8]);
      uint32_t a1 = (mb > 8) ? *reinterpret_cast<const uint32_t*>(&sh_a[gid + 8][k_off]) : 0u;
      uint32_t a3 = (mb > 8) ? *reinterpret_cast<const uint32_t*>(&sh_a[gid + 8][k_off + 8]) : 0u;
      uint2 w2 = __ldg(&wq_wg[ks * 8 + gid]);
      uint32_t ux = w2.x >> sh_nib;
      uint32_t uy = w2.y >> sh_nib;
      uint32_t p0 = (ux & 0x000Fu) | ((ux & 0x00F0u) << 12) | 0x64006400u;
      uint32_t p1 = (uy & 0x000Fu) | ((uy & 0x00F0u) << 12) | 0x64006400u;
      half2 hb0 = __hmul2(__hsub2(*reinterpret_cast<const half2*>(&p0), bias_h2), sc_h2);
      half2 hb1 = __hmul2(__hsub2(*reinterpret_cast<const half2*>(&p1), bias_h2), sc_h2);
      uint32_t b0 = *reinterpret_cast<const uint32_t*>(&hb0);
      uint32_t b1 = *reinterpret_cast<const uint32_t*>(&hb1);
      mma_m16n8k16_f32_f16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
    }
    __syncthreads();
  }

  int c0 = n0 + wid * 8 + t4 * 2;
  if (c0 + 1 < N) {
    if (gid < mb) {
      if constexpr (FP32_OUT) {
        float* out = reinterpret_cast<float*>(C) + (size_t)(m0 + gid) * N + c0;
        out[0] = d0; out[1] = d1;
      } else {
        half* out = reinterpret_cast<half*>(C) + (size_t)(m0 + gid) * N + c0;
        *reinterpret_cast<half2*>(out) = __floats2half2_rn(d0, d1);
      }
    }
    if (gid + 8 < mb) {
      if constexpr (FP32_OUT) {
        float* out = reinterpret_cast<float*>(C) + (size_t)(m0 + gid + 8) * N + c0;
        out[0] = d2; out[1] = d3;
      } else {
        half* out = reinterpret_cast<half*>(C) + (size_t)(m0 + gid + 8) * N + c0;
        *reinterpret_cast<half2*>(out) = __floats2half2_rn(d2, d3);
      }
    }
  }
}

template __global__ void q38_w4_gemm_coal_f16_kernel<false>(const half*, const uint2*, const half*, void*, int, int, int);
template __global__ void q38_w4_gemm_coal_f16_kernel<true>(const half*, const uint2*, const half*, void*, int, int, int);

// W8A16 Per-Channel INT8 GEMM: W_q [N, K] int8, W_sc [N] FP32
template <bool FP32_OUT>
__global__ __launch_bounds__(128, 4)
void q38_w8_gemm_f16_kernel(
    const half*   __restrict__ A,
    const int8_t* __restrict__ W_q,
    const float*  __restrict__ W_sc,
    void*         __restrict__ C,
    int M, int K, int N)
{
  const int n0 = blockIdx.x * 32;
  const int m0 = blockIdx.y * 8;
  const int mb = min(8, M - m0);
  if (n0 >= N || mb <= 0) return;

  const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
  const int gid = lane >> 2, t4 = lane & 3;
  const int my_n = n0 + wid * 8 + gid;

  __shared__ half sh_a[8][136];
  float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;

  const int8_t* wq_row = W_q + (size_t)my_n * K;
  const float sc = (my_n < N) ? __ldg(&W_sc[my_n]) : 0.0f;

  for (int k0 = 0; k0 < K; k0 += 128) {
    int r = tid >> 4, c8 = (tid & 15) * 8;
    uint4 av = (r < mb)
        ? __ldg(reinterpret_cast<const uint4*>(A + (size_t)(m0 + r) * K + k0 + c8))
        : make_uint4(0u, 0u, 0u, 0u);
    *reinterpret_cast<uint4*>(&sh_a[r][c8]) = av;
    __syncthreads();

    #pragma unroll
    for (int ks = 0; ks < 8; ++ks) {
      int k_off = ks * 16 + t4 * 2;
      uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sh_a[gid][k_off]);
      uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sh_a[gid][k_off + 8]);
      int8_t q0 = 0, q1 = 0, q2 = 0, q3 = 0;
      if (my_n < N) {
        q0 = __ldg(&wq_row[k0 + k_off + 0]); q1 = __ldg(&wq_row[k0 + k_off + 1]);
        q2 = __ldg(&wq_row[k0 + k_off + 8]); q3 = __ldg(&wq_row[k0 + k_off + 9]);
      }
      half2 hb0 = __floats2half2_rn((float)q0 * sc, (float)q1 * sc);
      half2 hb1 = __floats2half2_rn((float)q2 * sc, (float)q3 * sc);
      uint32_t b0 = *reinterpret_cast<const uint32_t*>(&hb0);
      uint32_t b1 = *reinterpret_cast<const uint32_t*>(&hb1);
      mma_m16n8k16_f32_f16(d0, d1, d2, d3, a0, 0u, a2, 0u, b0, b1);
    }
    __syncthreads();
  }

  if (gid < mb) {
    int c0 = n0 + wid * 8 + t4 * 2;
    if (c0 + 1 < N) {
      if constexpr (FP32_OUT) {
        float* out = reinterpret_cast<float*>(C) + (size_t)(m0 + gid) * N + c0;
        out[0] = d0; out[1] = d1;
      } else {
        half* out = reinterpret_cast<half*>(C) + (size_t)(m0 + gid) * N + c0;
        *reinterpret_cast<half2*>(out) = __floats2half2_rn(d0, d1);
      }
    }
  }
}

template __global__ void q38_w8_gemm_f16_kernel<false>(const half*, const int8_t*, const float*, void*, int, int, int);
template __global__ void q38_w8_gemm_f16_kernel<true>(const half*, const int8_t*, const float*, void*, int, int, int);

// ============================================================================
// 5. DFlash-2 Ops (Tap capture, Mask fill, DynConv, Head RMSNorm+RoPE, SWA-2048 Non-Causal TC Attn, TopK16, Pack)
// ============================================================================

extern "C" __global__ void q38_df2_capture_tap_f32_to_f16(
    const float* __restrict__ resid, half* __restrict__ taps,
    int M, int H, int tap_idx, int n_taps)
{
  int idx = blockIdx.x * 256 + threadIdx.x;
  if (idx >= M * H) return;
  int m = idx / H, c = idx - m * H;
  taps[((size_t)m * n_taps + tap_idx) * H + c] = __float2half_rn(resid[idx]);
}

extern "C" __global__ void q38_df2_fill_mask_rows_f32(
    float* __restrict__ res, const float* __restrict__ mask_row, int rows, int H)
{
  int idx = blockIdx.x * 256 + threadIdx.x;
  if (idx >= rows * H) return;
  int r = idx / H, c = idx - r * H;
  res[(size_t)(r + 1) * H + c] = mask_row[c];
}

extern "C" __global__ void q38_df2_dynconv_prep_f16(
    const half*  __restrict__ x, const half* __restrict__ dyn,
    const float* __restrict__ base, half* __restrict__ out,
    int M, int H, int group_size, int dyn_stride)
{
  int c = blockIdx.x * 256 + threadIdx.x;
  int t = blockIdx.y;
  if (c >= H || t >= M) return;
  int G = H / group_size, g = c / group_size;
  const half* dt = dyn + (size_t)t * dyn_stride;
  float acc = (base[c] + __half2float(dt[g])) * __half2float(x[(size_t)t * H + c]);
  if (t > 0) acc += (base[H + c] + __half2float(dt[G + g])) * __half2float(x[(size_t)(t - 1) * H + c]);
  out[(size_t)t * H + c] = __float2half_rn(acc);
}

extern "C" __global__ void q38_df2_dynconv_fin_add_f32(
    const float* __restrict__ x, const half* __restrict__ dyn,
    const float* __restrict__ base, float* __restrict__ resid,
    int M, int H, int group_size, int dyn_stride)
{
  int c = blockIdx.x * 256 + threadIdx.x;
  int t = blockIdx.y;
  if (c >= H || t >= M) return;
  int G = H / group_size, g = c / group_size;
  const half* dt = dyn + (size_t)t * dyn_stride;
  float acc = (base[2 * H + c] + __half2float(dt[2 * G + g])) * x[(size_t)t * H + c];
  if (t > 0) acc += (base[3 * H + c] + __half2float(dt[3 * G + g])) * x[(size_t)(t - 1) * H + c];
  resid[(size_t)t * H + c] += acc;
}

// DFlash-2 Plain Head RMSNorm (HD=128) + Full NeoX RoPE (indirect pos0 = d_state[pos_slot])
// Grid: (num_heads, M, 1), Block: (64, 1, 1)
extern "C" __global__ void q38_df2_head_rmsnorm_rope_ind_f16(
    half*          __restrict__ x, const float* __restrict__ w,
    const int32_t* __restrict__ d_state, int pos_slot,
    int num_heads, float eps, float rope_theta)
{
  int h = blockIdx.x, m = blockIdx.y, tid = threadIdx.x;
  int pos = d_state[pos_slot] + m;
  half* xh = x + ((size_t)m * num_heads + h) * 128;
  float v0 = __half2float(xh[tid]), v1 = __half2float(xh[tid + 64]);
  float ss = v0 * v0 + v1 * v1;
  __shared__ float sm[2];
  int wid = tid >> 5, lane = tid & 31;
  ss = wsum32(ss);
  if (lane == 0) sm[wid] = ss;
  __syncthreads();
  float inv = rsqrtf((sm[0] + sm[1]) * (1.0f / 128.0f) + eps);
  v0 *= inv * w[tid];
  v1 *= inv * w[tid + 64];
  float freq = powf(rope_theta, -2.0f * (float)tid / 128.0f);
  float ang = (float)pos * freq;
  float s_a, c_a;
  __sincosf(ang, &s_a, &c_a);
  xh[tid]      = __float2half_rn(fmaf(v0, c_a, -v1 * s_a));
  xh[tid + 64] = __float2half_rn(fmaf(v0, s_a,  v1 * c_a));
}

// Write n_acc = d_state[3] rows from src_k/v into SWA-2048 ring at pos0 = d_state[4]
// Grid: (NKV=8, M_max=8, 1), Block: (128, 1, 1)
extern "C" __global__ void q38_df2_kv_ring_write_ind_f16(
    const half*    __restrict__ k_in, const half* __restrict__ v_in,
    half*          __restrict__ k_ring, half* __restrict__ v_ring,
    const int32_t* __restrict__ d_state, int nkv, int swa_win)
{
  int h = blockIdx.x, m = blockIdx.y, d = threadIdx.x;
  int n_acc = d_state[3];
  if (m >= n_acc) return;
  int pos = d_state[4] + m;
  int slot = pos % swa_win;
  size_t s_off = ((size_t)m * nkv + h) * 128 + d;
  size_t d_off = ((size_t)slot * nkv + h) * 128 + d;
  k_ring[d_off] = k_in[s_off];
  v_ring[d_off] = v_in[s_off];
}

// DFlash-2 NON-CAUSAL (bidirectional 8-token block!) SWA-2048 Split-K Attention (HD=128)
// Grid: (NQ=32, num_splits=4, 1), Block: (128, 1, 1) -> 4 warps = 4 keys in parallel or split across ctx+block!
extern "C" __global__ void q38_df2_attn_noncausal_split_ind_f16(
    const half*    __restrict__ q_blk,   // [M=8, NQ, 128]
    const half*    __restrict__ k_blk,   // [M=8, NKV, 128]
    const half*    __restrict__ v_blk,   // [M=8, NKV, 128]
    const half*    __restrict__ k_ring,  // [SWA, NKV, 128]
    const half*    __restrict__ v_ring,  // [SWA, NKV, 128]
    float*         __restrict__ part_o,  // [M, NQ, splits, 128]
    float*         __restrict__ part_ml, // [M, NQ, splits, 2]
    const int32_t* __restrict__ d_state, // d_state[5] = ctx_len
    int NQ, int NKV, int swa_win, int M, int num_splits, float sm_scale)
{
  const int qh = blockIdx.x, split = blockIdx.y;
  const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
  const int kvh = qh / (NQ / NKV);
  const int ctx_len = d_state[5];
  const int eff_ctx = min(ctx_len, swa_win);
  const int ctx_start = ctx_len - eff_ctx;
  const int total_keys = eff_ctx + M; // ctx [0..eff_ctx-1] + NON-CAUSAL ALL M block tokens!

  int chunk = (total_keys + num_splits - 1) / num_splits;
  int k0 = split * chunk, k1 = min(total_keys, k0 + chunk);

  if (k0 >= k1) {
    if (tid < M) {
      size_t ml_idx = (((size_t)tid * NQ + qh) * num_splits + split) * 2;
      part_ml[ml_idx] = -1e30f; part_ml[ml_idx + 1] = 0.0f;
    }
    return;
  }

  // Load all M<=8 queries for this head into shared memory: sh_q[8][128] (4 KB)
  __shared__ float sh_q[8][128];
  for (int m = 0; m < M; ++m) {
    sh_q[m][tid] = __half2float(q_blk[((size_t)m * NQ + qh) * 128 + tid]) * sm_scale;
  }
  __syncthreads();

  // Each of 4 warps processes 2 query rows (m = wid*2, wid*2+1)!
  // Each lane owns 4 dims of the 128-dim head!
  const int m0 = wid * 2;
  const int m1 = m0 + 1;
  float q0[4], q1[4];
  #pragma unroll
  for (int i = 0; i < 4; ++i) {
    q0[i] = (m0 < M) ? sh_q[m0][lane * 4 + i] : 0.0f;
    q1[i] = (m1 < M) ? sh_q[m1][lane * 4 + i] : 0.0f;
  }

  float o0[4] = {}, o1[4] = {};
  float max0 = -1e30f, l0 = 0.0f, max1 = -1e30f, l1 = 0.0f;

  for (int ki = k0; ki < k1; ++ki) {
    const half* kp;
    const half* vp;
    if (ki < eff_ctx) {
      int slot = (ctx_start + ki) % swa_win;
      kp = k_ring + ((size_t)slot * NKV + kvh) * 128 + lane * 4;
      vp = v_ring + ((size_t)slot * NKV + kvh) * 128 + lane * 4;
    } else {
      int bm = ki - eff_ctx;
      kp = k_blk + ((size_t)bm * NKV + kvh) * 128 + lane * 4;
      vp = v_blk + ((size_t)bm * NKV + kvh) * 128 + lane * 4;
    }
    half2 kh0 = *reinterpret_cast<const half2*>(kp);
    half2 kh1 = *reinterpret_cast<const half2*>(kp + 2);
    float k0v = __half2float(__low2half(kh0)), k1v = __half2float(__high2half(kh0));
    float k2v = __half2float(__low2half(kh1)), k3v = __half2float(__high2half(kh1));

    float s0 = wsum32(fmaf(q0[0], k0v, fmaf(q0[1], k1v, fmaf(q0[2], k2v, q0[3] * k3v))));
    float s1 = wsum32(fmaf(q1[0], k0v, fmaf(q1[1], k1v, fmaf(q1[2], k2v, q1[3] * k3v))));

    half2 vh0 = *reinterpret_cast<const half2*>(vp);
    half2 vh1 = *reinterpret_cast<const half2*>(vp + 2);
    float v0v = __half2float(__low2half(vh0)), v1v = __half2float(__high2half(vh0));
    float v2v = __half2float(__low2half(vh1)), v3v = __half2float(__high2half(vh1));

    if (m0 < M) {
      float mn = fmaxf(max0, s0);
      float a = expf(max0 - mn), p = expf(s0 - mn);
      o0[0] = fmaf(o0[0], a, p * v0v); o0[1] = fmaf(o0[1], a, p * v1v);
      o0[2] = fmaf(o0[2], a, p * v2v); o0[3] = fmaf(o0[3], a, p * v3v);
      l0 = fmaf(l0, a, p); max0 = mn;
    }
    if (m1 < M) {
      float mn = fmaxf(max1, s1);
      float a = expf(max1 - mn), p = expf(s1 - mn);
      o1[0] = fmaf(o1[0], a, p * v0v); o1[1] = fmaf(o1[1], a, p * v1v);
      o1[2] = fmaf(o1[2], a, p * v2v); o1[3] = fmaf(o1[3], a, p * v3v);
      l1 = fmaf(l1, a, p); max1 = mn;
    }
  }

  if (m0 < M) {
    float* po = part_o + (((size_t)m0 * NQ + qh) * num_splits + split) * 128 + lane * 4;
    po[0] = o0[0]; po[1] = o0[1]; po[2] = o0[2]; po[3] = o0[3];
    if (lane == 0) {
      size_t ml = (((size_t)m0 * NQ + qh) * num_splits + split) * 2;
      part_ml[ml] = max0; part_ml[ml + 1] = l0;
    }
  }
  if (m1 < M) {
    float* po = part_o + (((size_t)m1 * NQ + qh) * num_splits + split) * 128 + lane * 4;
    po[0] = o1[0]; po[1] = o1[1]; po[2] = o1[2]; po[3] = o1[3];
    if (lane == 0) {
      size_t ml = (((size_t)m1 * NQ + qh) * num_splits + split) * 2;
      part_ml[ml] = max1; part_ml[ml + 1] = l1;
    }
  }
}

extern "C" __global__ void q38_df2_attn_reduce_f16(
    const float* __restrict__ part_o, const float* __restrict__ part_ml,
    half* __restrict__ out, int NQ, int num_splits)
{
  int qh = blockIdx.x, m = blockIdx.y, lane = threadIdx.x;
  size_t bml = ((size_t)m * NQ + qh) * num_splits * 2;
  size_t bo  = ((size_t)m * NQ + qh) * num_splits * 128;
  float ma = -1e30f;
  for (int s = 0; s < num_splits; ++s) ma = fmaxf(ma, part_ml[bml + s * 2]);
  float la = 0.0f, o0 = 0, o1 = 0, o2 = 0, o3 = 0;
  for (int s = 0; s < num_splits; ++s) {
    float ls = part_ml[bml + s * 2 + 1];
    if (ls > 0.0f) {
      float w = expf(part_ml[bml + s * 2] - ma);
      la = fmaf(ls, w, la);
      const float* po = part_o + bo + s * 128 + lane * 4;
      o0 = fmaf(po[0], w, o0); o1 = fmaf(po[1], w, o1);
      o2 = fmaf(po[2], w, o2); o3 = fmaf(po[3], w, o3);
    }
  }
  float inv = 1.0f / fmaxf(la, 1e-30f);
  half* dst = out + ((size_t)m * NQ + qh) * 128 + lane * 4;
  dst[0] = __float2half_rn(o0 * inv); dst[1] = __float2half_rn(o1 * inv);
  dst[2] = __float2half_rn(o2 * inv); dst[3] = __float2half_rn(o3 * inv);
}

// Small FP16 linear [M<=8, H] x [N, H]^T -> [M, N] FP16 (candidate_selector.hidden_projection [256, 5120])
// Vectorized uint4 (8-half) loads -> ~12x faster (~0.06ms)!
// Grid: (N / 4, 1, 1), Block: (128, 1, 1) -> 4 warps x 1 out-col each!
extern "C" __global__ void q38_df2_linear_f16(
    const half* __restrict__ X, const half* __restrict__ W, half* __restrict__ Y,
    int M, int K, int N)
{
  int wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
  int col = blockIdx.x * 4 + wid;
  if (col >= N) return;
  const uint4* wp = reinterpret_cast<const uint4*>(W + (size_t)col * K);
  const int k8 = K >> 3;
  float acc[8] = {};
  for (int i = lane; i < k8; i += 32) {
    uint4 w4 = __ldg(&wp[i]);
    const half2* wh = reinterpret_cast<const half2*>(&w4);
    float w0 = __half2float(__low2half(wh[0])), w1 = __half2float(__high2half(wh[0]));
    float w2 = __half2float(__low2half(wh[1])), w3 = __half2float(__high2half(wh[1]));
    float w4f = __half2float(__low2half(wh[2])), w5 = __half2float(__high2half(wh[2]));
    float w6 = __half2float(__low2half(wh[3])), w7 = __half2float(__high2half(wh[3]));
    #pragma unroll
    for (int m = 0; m < 8; ++m) {
      if (m < M) {
        uint4 x4 = __ldg(&reinterpret_cast<const uint4*>(X + (size_t)m * K)[i]);
        const half2* xh = reinterpret_cast<const half2*>(&x4);
        acc[m] = fmaf(__half2float(__low2half(xh[0])), w0,
                 fmaf(__half2float(__high2half(xh[0])), w1,
                 fmaf(__half2float(__low2half(xh[1])), w2,
                 fmaf(__half2float(__high2half(xh[1])), w3,
                 fmaf(__half2float(__low2half(xh[2])), w4f,
                 fmaf(__half2float(__high2half(xh[2])), w5,
                 fmaf(__half2float(__low2half(xh[3])), w6,
                 fmaf(__half2float(__high2half(xh[3])), w7, acc[m]))))))));
      }
    }
  }
  for (int m = 0; m < M; ++m) {
    float s = wsum32(acc[m]);
    if (lane == 0) Y[(size_t)m * N + col] = __float2half_rn(s);
  }
}

// Fast 2-Stage Zero-Rescan Top-16 Logits (~25x faster than single-block rescan: 3.02ms -> 0.12ms!)
// Stage 1: Grid (32, K_draft=7, 1), Block (256, 1, 1) -> each CTA scans vocab/32 floats ONCE with register top-4!
extern "C" __global__ void q38_df2_topk16_stage1_f32(
    const float* __restrict__ logits,
    float*       __restrict__ part_v, // [K_draft, 32, 16]
    int32_t*     __restrict__ part_i, // [K_draft, 32, 16]
    int vocab, int stride)
{
  const int blk = blockIdx.x, row = blockIdx.y, tid = threadIdx.x;
  const int chunk = (vocab + 31) >> 5;
  const int i0 = blk * chunk;
  const int i1 = min(vocab, i0 + chunk);
  const float* x = logits + (size_t)row * stride;

  // Keep per-thread top-4 in registers -> ZERO global memory re-scans!
  float v0 = -1e30f, v1 = -1e30f, v2 = -1e30f, v3 = -1e30f;
  int   k0 = -1,     k1 = -1,     k2 = -1,     k3 = -1;
  for (int i = i0 + tid; i < i1; i += 256) {
    float v = x[i];
    if (v > v3) {
      if (v > v0) { v3 = v2; k3 = k2; v2 = v1; k2 = k1; v1 = v0; k1 = k0; v0 = v; k0 = i; }
      else if (v > v1) { v3 = v2; k3 = k2; v2 = v1; k2 = k1; v1 = v; k1 = i; }
      else if (v > v2) { v3 = v2; k3 = k2; v2 = v; k2 = i; }
      else { v3 = v; k3 = i; }
    }
  }

  __shared__ float sv[256];
  __shared__ int   si[256];
  __shared__ float out_v[16];
  __shared__ int   out_i[16];
  int ptr = 0;

  for (int k = 0; k < 16; ++k) {
    float cur_v = (ptr == 0) ? v0 : (ptr == 1) ? v1 : (ptr == 2) ? v2 : (ptr == 3) ? v3 : -1e30f;
    int   cur_i = (ptr == 0) ? k0 : (ptr == 1) ? k1 : (ptr == 2) ? k2 : (ptr == 3) ? k3 : -1;
    sv[tid] = cur_v; si[tid] = cur_i;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
      if (tid < s && sv[tid + s] > sv[tid]) { sv[tid] = sv[tid + s]; si[tid] = si[tid + s]; }
      __syncthreads();
    }
    if (tid == 0) { out_v[k] = sv[0]; out_i[k] = si[0]; }
    __syncthreads();
    if (cur_i == out_i[k] && cur_i >= 0) ptr++;
  }
  if (tid < 16) {
    int off = (row * 32 + blk) * 16 + tid;
    part_v[off] = out_v[tid];
    part_i[off] = out_i[tid];
  }
}

// Stage 2: Grid (K_draft=7, 1, 1), Block (512, 1, 1) -> merges 32*16 = 512 exact candidates into global top-16!
extern "C" __global__ void q38_df2_topk16_stage2_f32(
    const float*   __restrict__ part_v,
    const int32_t* __restrict__ part_i,
    float*         __restrict__ top_v,
    int32_t*       __restrict__ top_i)
{
  const int row = blockIdx.x, tid = threadIdx.x;
  float my_v = part_v[row * 512 + tid];
  int   my_i = part_i[row * 512 + tid];
  __shared__ float sv[512];
  __shared__ int   si[512];
  __shared__ float out_v[16];
  __shared__ int   out_i[16];
  for (int k = 0; k < 16; ++k) {
    sv[tid] = my_v; si[tid] = my_i;
    __syncthreads();
    for (int s = 256; s > 0; s >>= 1) {
      if (tid < s && sv[tid + s] > sv[tid]) { sv[tid] = sv[tid + s]; si[tid] = si[tid + s]; }
      __syncthreads();
    }
    if (tid == 0) { out_v[k] = sv[0]; out_i[k] = si[0]; }
    __syncthreads();
    if (my_i == out_i[k]) { my_v = -1e30f; my_i = -1; }
  }
  if (tid < 16) {
    top_v[row * 16 + tid] = out_v[tid];
    top_i[row * 16 + tid] = out_i[tid];
  }
}

// Legacy single-stage Top-16 kept for compatibility
extern "C" __global__ void q38_df2_topk16_f32(
    const float* __restrict__ logits, float* __restrict__ top_v, int32_t* __restrict__ top_i,
    int vocab, int stride)
{
  const int row = blockIdx.x, tid = threadIdx.x;
  const float* x = logits + (size_t)row * stride;
  __shared__ float sv[512];
  __shared__ int   si[512];
  __shared__ float out_v[16];
  __shared__ int   out_i[16];

  float local_v = -1e30f; int local_i = -1;
  for (int i = tid; i < vocab; i += 512) {
    float v = x[i];
    if (v > local_v) { local_v = v; local_i = i; }
  }
  for (int k = 0; k < 16; ++k) {
    sv[tid] = local_v; si[tid] = local_i;
    __syncthreads();
    for (int s = 256; s > 0; s >>= 1) {
      if (tid < s && sv[tid + s] > sv[tid]) { sv[tid] = sv[tid + s]; si[tid] = si[tid + s]; }
      __syncthreads();
    }
    if (tid == 0) { out_v[k] = sv[0]; out_i[k] = si[0]; }
    __syncthreads();
    if (local_i == out_i[k]) {
      // Refind this thread's next best excluding already picked
      local_v = -1e30f; local_i = -1;
      for (int i = tid; i < vocab; i += 512) {
        bool used = false;
        for (int p = 0; p <= k; ++p) if (i == out_i[p]) { used = true; break; }
        if (!used) { float v = x[i]; if (v > local_v) { local_v = v; local_i = i; } }
      }
    }
  }
  if (tid < 16) {
    top_v[row * 16 + tid] = out_v[tid];
    top_i[row * 16 + tid] = out_i[tid];
  }
}

// Wave 4: GQA-4 Fused Tensor-Core DFlash-2 Non-Causal SWA-2048 Attention (16 keys/iter via m16n8k16!)
// Grid: (NKV=8, num_splits, 1), Block: (128, 1, 1) -> 4 warps = 4 GQA heads sharing 1 KV ring load!
extern "C" __global__ __launch_bounds__(128, 4)
void q38_df2_attn_tc_split_ind_f16(
    const half*    __restrict__ q_blk,   // [M<=8, NQ=32, 128]
    const half*    __restrict__ k_blk,   // [M<=8, NKV=8, 128]
    const half*    __restrict__ v_blk,   // [M<=8, NKV=8, 128]
    const half*    __restrict__ k_ring,  // [SWA, NKV=8, 128]
    const half*    __restrict__ v_ring,  // [SWA, NKV=8, 128]
    float*         __restrict__ part_o,  // [M, NQ, splits, 128]
    float*         __restrict__ part_ml, // [M, NQ, splits, 2]
    const int32_t* __restrict__ d_state, // d_state[5] = ctx_len
    int NQ, int NKV, int swa_win, int M, int num_splits, float sm_scale)
{
  const int kvh   = blockIdx.x;
  const int split = blockIdx.y;
  const int tid   = threadIdx.x, wid = tid >> 5, lane = tid & 31;
  const int gid   = lane >> 2, t4 = lane & 3;
  const int qh    = kvh * 4 + wid;
  const int ctx_len = d_state[5];
  const int eff_ctx = min(ctx_len, swa_win);
  const int ctx_start = ctx_len - eff_ctx;
  const int total_keys = eff_ctx + M;

  const int num_tiles = (total_keys + 15) >> 4;
  const int t_chunk = (num_tiles + num_splits - 1) / num_splits;
  const int t0 = split * t_chunk;
  const int t1 = min(num_tiles, t0 + t_chunk);

  if (t0 >= t1) {
    if (lane < M) {
      size_t ml = (((size_t)lane * NQ + qh) * num_splits + split) * 2;
      part_ml[ml] = -1e30f; part_ml[ml + 1] = 0.0f;
    }
    return;
  }

  constexpr float LOG2E = 1.4426950408889634f;
  const float qscale = sm_scale * LOG2E;

  __shared__ half sh_q[4][8][136]; // 8,704 B
  __shared__ half sh_k[16][136];   // 4,352 B
  __shared__ half sh_vt[128][18];  // 4,608 B

  for (int m = 0; m < M; ++m) {
    const half* qp = q_blk + ((size_t)m * NQ + qh) * 128 + lane * 4;
    half2 h01 = *reinterpret_cast<const half2*>(qp);
    half2 h23 = *reinterpret_cast<const half2*>(qp + 2);
    *reinterpret_cast<half2*>(&sh_q[wid][m][lane * 4 + 0]) =
        __floats2half2_rn(__half2float(__low2half(h01)) * qscale, __half2float(__high2half(h01)) * qscale);
    *reinterpret_cast<half2*>(&sh_q[wid][m][lane * 4 + 2]) =
        __floats2half2_rn(__half2float(__low2half(h23)) * qscale, __half2float(__high2half(h23)) * qscale);
  }
  __syncthreads();

  float o_frag[16][2] = {};
  float max_lo = -1e30f, l_lo = 0.0f;

  const int r_a = tid >> 4, c8_a = (tid & 15) * 8;
  const int r_b = r_a + 8;

  for (int ti = t0; ti < t1; ++ti) {
    const int base = ti << 4;
    const int lim = min(16, total_keys - base);

    auto load_kv_row = [&](int r) {
      int ki = base + r;
      uint4 kv4 = make_uint4(0, 0, 0, 0), vv4 = make_uint4(0, 0, 0, 0);
      if (r < lim) {
        if (ki < eff_ctx) {
          int slot = (ctx_start + ki) % swa_win;
          kv4 = __ldg(reinterpret_cast<const uint4*>(k_ring + ((size_t)slot * NKV + kvh) * 128 + c8_a));
          vv4 = __ldg(reinterpret_cast<const uint4*>(v_ring + ((size_t)slot * NKV + kvh) * 128 + c8_a));
        } else {
          int bm = ki - eff_ctx;
          kv4 = __ldg(reinterpret_cast<const uint4*>(k_blk + ((size_t)bm * NKV + kvh) * 128 + c8_a));
          vv4 = __ldg(reinterpret_cast<const uint4*>(v_blk + ((size_t)bm * NKV + kvh) * 128 + c8_a));
        }
      }
      *reinterpret_cast<uint4*>(&sh_k[r][c8_a]) = kv4;
      const half* vp = reinterpret_cast<const half*>(&vv4);
      #pragma unroll
      for (int j = 0; j < 8; ++j) sh_vt[c8_a + j][r] = vp[j];
    };
    load_kv_row(r_a);
    load_kv_row(r_b);
    __syncthreads();

    float s0[2] = {}, s1[2] = {};
    #pragma unroll
    for (int ks = 0; ks < 8; ++ks) {
      int c0 = ks * 16 + t4 * 2;
      uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sh_q[wid][gid][c0]);
      uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sh_q[wid][gid][c0 + 8]);
      #pragma unroll
      for (int nt = 0; nt < 2; ++nt) {
        int kr = nt * 8 + gid;
        uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sh_k[kr][c0]);
        uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sh_k[kr][c0 + 8]);
        float d2 = 0.0f, d3 = 0.0f;
        mma_m16n8k16_f32_f16(s0[nt], s1[nt], d2, d3, a0, 0u, a2, 0u, b0, b1);
      }
    }

    float rmax = -1e30f;
    #pragma unroll
    for (int nt = 0; nt < 2; ++nt) {
      int col0 = nt * 8 + t4 * 2;
      if (col0     >= lim) s0[nt] = -1e30f;
      if (col0 + 1 >= lim) s1[nt] = -1e30f;
      rmax = fmaxf(rmax, fmaxf(s0[nt], s1[nt]));
    }
    rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffffu, rmax, 1));
    rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffffu, rmax, 2));
    float m_new = fmaxf(max_lo, rmax);
    float alpha = exp2f(max_lo - m_new);
    float lsum = 0.0f;
    uint32_t pa0 = 0u, pa2 = 0u;
    #pragma unroll
    for (int nt = 0; nt < 2; ++nt) {
      int col0 = nt * 8 + t4 * 2;
      float p0 = (col0     < lim) ? exp2f(s0[nt] - m_new) : 0.0f;
      float p1 = (col0 + 1 < lim) ? exp2f(s1[nt] - m_new) : 0.0f;
      lsum += p0 + p1;
      half2 h01 = __floats2half2_rn(p0, p1);
      uint32_t u = *reinterpret_cast<const uint32_t*>(&h01);
      if (nt == 0) pa0 = u; else pa2 = u;
    }
    lsum += __shfl_xor_sync(0xffffffffu, lsum, 1);
    lsum += __shfl_xor_sync(0xffffffffu, lsum, 2);
    if (m_new > max_lo) {
      #pragma unroll
      for (int nt = 0; nt < 16; ++nt) { o_frag[nt][0] *= alpha; o_frag[nt][1] *= alpha; }
    }
    l_lo = fmaf(l_lo, alpha, lsum);
    max_lo = m_new;

    int kb = t4 * 2;
    #pragma unroll
    for (int nt = 0; nt < 16; ++nt) {
      int col = nt * 8 + gid;
      uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sh_vt[col][kb]);
      uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sh_vt[col][kb + 8]);
      float d2 = 0.0f, d3 = 0.0f;
      mma_m16n8k16_f32_f16(o_frag[nt][0], o_frag[nt][1], d2, d3, pa0, 0u, pa2, 0u, b0, b1);
    }
    __syncthreads();
  }

  constexpr float LN2 = 0.6931471805599453f;
  if (gid < M) {
    size_t bo = (((size_t)gid * NQ + qh) * num_splits + split) * 128;
    #pragma unroll
    for (int nt = 0; nt < 16; ++nt) {
      int c = nt * 8 + t4 * 2;
      part_o[bo + c]     = o_frag[nt][0];
      part_o[bo + c + 1] = o_frag[nt][1];
    }
    if (t4 == 0) {
      size_t ml = (((size_t)gid * NQ + qh) * num_splits + split) * 2;
      part_ml[ml]     = max_lo * LN2;
      part_ml[ml + 1] = l_lo;
    }
  }
}

// Pack top_v [7*16 f32] + top_i [7*16 i32] + gate [7*256 f16] + optional out_ids [12 i32] into contiguous buffer!
extern "C" __global__ void q38_df2_pack_bar1(
    const float*    __restrict__ top_v,
    const int32_t*  __restrict__ top_i,
    const uint16_t* __restrict__ gate,
    const int32_t*  __restrict__ out_ids,
    uint8_t*        __restrict__ dst,
    int K_draft, int rank)
{
  int tid = threadIdx.x;
  int n_top = K_draft * 16;
  int n_gate = K_draft * rank;
  float*   dv = reinterpret_cast<float*>(dst);
  int32_t* di = reinterpret_cast<int32_t*>(dst + n_top * 4);
  uint16_t* dg = reinterpret_cast<uint16_t*>(dst + n_top * 8);
  int32_t* doid = reinterpret_cast<int32_t*>(dst + n_top * 8 + n_gate * 2);
  for (int i = tid; i < n_top; i += 256) { dv[i] = top_v[i]; di[i] = top_i[i]; }
  for (int i = tid; i < n_gate; i += 256) dg[i] = gate[i];
  if (out_ids != nullptr && tid < 12) doid[tid] = out_ids[tid];
}
