/*************************************************************************
 * VRAMShare fork: the compressed all-reduce over CUDA P2P (NCCL_VRAMSHARE_INT8=1, opt-in: lossy), device side. Host
 * side, setup and the conditions: misc/vramshare_int8.cc.
 *
 * Each rank owns one contiguous stretch of the vector (units of 128 values). One kernel per call, three phases:
 *   push    the stretches other ranks own, compressed (int8 + one fp16 scale, absmax / 127, per 32 values: 1.06 bytes
 *           per value) into their staging, slot of this rank; the grid's last block raises a flag at every other rank
 *   reduce  after every other rank's flag: this rank's stretch, its own part exact and the others' decoded, added in
 *           f32, compressed once; the decoded sum is written here and the compressed one into every other rank's sum
 *           area; the last block raises a second flag at every other rank
 *   gather  after every owner's second flag: their stretches decoded into the output
 * Options: NCCL_VRAMSHARE_INT8_BITS 6 or 4 packs fewer bits per value (same blocks and scales);
 * NCCL_VRAMSHARE_INT8_ROTATE (1, the default; 0 off) rotates each 32-value block (signs + Walsh-Hadamard) before
 * coding, so an outlier no longer sets its block's scale (vsRotate); NCCL_VRAMSHARE_INT8_ORDER: 2 (the default) gives
 * each block a piece of every destination in the push, 1 each block one contiguous stretch, 0 deals units to warps
 * across the grid;
 * NCCL_VRAMSHARE_INT8_INLINE=1 stores each unit's scales right
 * after its data (vsRec); NCCL_VRAMSHARE_INT8_READ=1 (CUDA P2P; 2: also the direct lane) pulls instead of pushing: each rank codes into
 * its own memory, owners read the others' parts across the link and keep their sums, every rank reads the sums it
 * does not own (pairs whose reads beat their writes, as two cards on an AMD CPU's lanes). The same flags order it: a
 * rank overwrites its outbox or its sums in call k + 1 only after every rank's call k has read them. Every rank ends with the same decoded sums. Flags carry the call number, kept in each rank's buffer and advanced
 * by the gather's last block, so CUDA graphs replay correctly. The blocks of one kernel wait only for other ranks;
 * the grid is at most one block per SM, so all blocks are resident and every phase-1 block finishes.
 *
 * Buffer layout (vsInt8Layout): [0, 4096) control (call counter, three last-block counters, flags), then the staging
 * (nRanks slots of cap int8), its scales, the sums (cap int8) and their scales.
 *************************************************************************/

#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <stdint.h>
#include <type_traits>

#include "vramshare_int8.h"  // vsInt8Args: every rank's buffer mapped here, this rank, the ranks, the slot size, ownership

#define VSI8_NT 256

// Control words (32-bit) at the start of every buffer.
#define VSI8_CTR 0        // calls done
#define VSI8_CNT 1        // 1..3: last-block counters of the three phases
#define VSI8_RS 64        // 64 + src: "src's part of my stretch is here"
#define VSI8_AG 128       // 128 + owner: "owner's sums are here"

__device__ __forceinline__ unsigned* vsCtl(char* b) { return reinterpret_cast<unsigned*>(b); }
__device__ __forceinline__ int8_t* vsStg(const vsInt8Args& a, int r, int src) {
  return reinterpret_cast<int8_t*>(a.buf[r] + 4096) + (size_t)src * a.cap;
}
__device__ __forceinline__ __half* vsSStg(const vsInt8Args& a, int r, int src) {
  return reinterpret_cast<__half*>(a.buf[r] + 4096 + (size_t)a.n * a.cap) + (size_t)src * (a.cap / 32);
}
__device__ __forceinline__ int8_t* vsSum(const vsInt8Args& a, int r) {
  return reinterpret_cast<int8_t*>(a.buf[r] + 4096 + (size_t)a.n * a.cap + (size_t)a.n * (a.cap / 32) * 2);
}
__device__ __forceinline__ __half* vsSSum(const vsInt8Args& a, int r) {
  return reinterpret_cast<__half*>(a.buf[r] + 4096 + (size_t)a.n * a.cap + (size_t)a.n * (a.cap / 32) * 2 + a.cap);
}
// Unit u's data and its 32 scales. NCCL_VRAMSHARE_INT8_INLINE=1: one record per unit, the scales right after the data
// (UB + 64 bytes: a warp writes one contiguous run); the same bytes per slot (cap + cap / 16) as the split layout.
template <int UB> __device__ __forceinline__ int8_t* vsRec(const vsInt8Args& a, int r, int slot, long long u) {
  return reinterpret_cast<int8_t*>(a.buf[r] + 4096) + (size_t)slot * (a.cap + a.cap / 16) + (size_t)u * (UB + 64);
}
template <int UB> __device__ __forceinline__ int8_t* vsStgU(const vsInt8Args& a, int r, int src, long long u) {
  return a.inl ? vsRec<UB>(a, r, src, u) : vsStg(a, r, src) + u * UB;
}
template <int UB> __device__ __forceinline__ __half* vsSStgU(const vsInt8Args& a, int r, int src, long long u) {
  return a.inl ? reinterpret_cast<__half*>(vsRec<UB>(a, r, src, u) + UB) : vsSStg(a, r, src) + u * 32;
}
template <int UB> __device__ __forceinline__ int8_t* vsSumU(const vsInt8Args& a, int r, long long u) {
  return a.inl ? vsRec<UB>(a, r, a.n, u) : vsSum(a, r) + u * UB;
}
template <int UB> __device__ __forceinline__ __half* vsSSumU(const vsInt8Args& a, int r, long long u) {
  return a.inl ? reinterpret_cast<__half*>(vsRec<UB>(a, r, a.n, u) + UB) : vsSSum(a, r) + u * 32;
}

// Below sm_70 PTX has no .acquire / .release (the CUDA 12 build's sm_50-sm_61): a volatile access and a system fence on
// the other side of it give the same order.
__device__ __forceinline__ unsigned vsLdAcquire(const unsigned* p) {
  unsigned v;
#if __CUDA_ARCH__ >= 700
  asm volatile("ld.acquire.sys.global.u32 %0, [%1];\n" : "=r"(v) : "l"(p) : "memory");
#else
  v = *reinterpret_cast<const volatile unsigned*>(p);
  __threadfence_system();
#endif
  return v;
}
__device__ __forceinline__ void vsStRelease(unsigned* p, unsigned v) {
#if __CUDA_ARCH__ >= 700
  asm volatile("st.release.sys.global.u32 [%0], %1;\n" ::"l"(p), "r"(v) : "memory");
#else
  __threadfence_system();
  *reinterpret_cast<volatile unsigned*>(p) = v;
#endif
}
__device__ __forceinline__ int vsOwner(const vsInt8Args& a, long long u) {
  int r = a.n - 1;
  while (r > 0 && u < a.ownb[r]) r--;
  return r;
}

template <typename T> __device__ __forceinline__ void vsLoad4(const T* p, float v[4]);
template <> __device__ __forceinline__ void vsLoad4<float>(const float* p, float v[4]) {
  const float4 f = *reinterpret_cast<const float4*>(p);
  v[0] = f.x; v[1] = f.y; v[2] = f.z; v[3] = f.w;
}
template <> __device__ __forceinline__ void vsLoad4<__nv_bfloat16>(const __nv_bfloat16* p, float v[4]) {
  const uint2 u = *reinterpret_cast<const uint2*>(p);
  const float2 a = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.x));
  const float2 b = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.y));
  v[0] = a.x; v[1] = a.y; v[2] = b.x; v[3] = b.y;
}
template <> __device__ __forceinline__ void vsLoad4<__half>(const __half* p, float v[4]) {
  const uint2 u = *reinterpret_cast<const uint2*>(p);
  const float2 a = __half22float2(*reinterpret_cast<const __half2*>(&u.x));
  const float2 b = __half22float2(*reinterpret_cast<const __half2*>(&u.y));
  v[0] = a.x; v[1] = a.y; v[2] = b.x; v[3] = b.y;
}
template <typename T> __device__ __forceinline__ void vsStore4(T* p, const float v[4]);
template <> __device__ __forceinline__ void vsStore4<float>(float* p, const float v[4]) {
  *reinterpret_cast<float4*>(p) = make_float4(v[0], v[1], v[2], v[3]);
}
template <> __device__ __forceinline__ void vsStore4<__nv_bfloat16>(__nv_bfloat16* p, const float v[4]) {
  uint2 u;
  *reinterpret_cast<__nv_bfloat162*>(&u.x) = __floats2bfloat162_rn(v[0], v[1]);
  *reinterpret_cast<__nv_bfloat162*>(&u.y) = __floats2bfloat162_rn(v[2], v[3]);
  *reinterpret_cast<uint2*>(p) = u;
}
template <> __device__ __forceinline__ void vsStore4<__half>(__half* p, const float v[4]) {
  uint2 u;
  *reinterpret_cast<__half2*>(&u.x) = __floats2half2_rn(v[0], v[1]);
  *reinterpret_cast<__half2*>(&u.y) = __floats2half2_rn(v[2], v[3]);
  *reinterpret_cast<uint2*>(p) = u;
}

// 4 values of this lane, a 32-value block over 8 lanes: one scale per block.
__device__ __forceinline__ void vsEncode(const float v[4], char4& q, __half& sc) {
  float m = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
  m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 1));
  m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 2));
  m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 4));
  sc = __float2half(m / 127.f);
  const float s = __half2float(sc), inv = s > 0.f ? 1.f / s : 0.f;
  q.x = (signed char)max(-127, min(127, __float2int_rn(v[0] * inv)));
  q.y = (signed char)max(-127, min(127, __float2int_rn(v[1] * inv)));
  q.z = (signed char)max(-127, min(127, __float2int_rn(v[2] * inv)));
  q.w = (signed char)max(-127, min(127, __float2int_rn(v[3] * inv)));
}
__device__ __forceinline__ void vsDecode(const int8_t* q, const __half* sc, float v[4]) {
  const char4 c = __ldcg(reinterpret_cast<const char4*>(q));
  const float s = __half2float(__ldcg(sc));
  v[0] = c.x * s; v[1] = c.y * s; v[2] = c.z * s; v[3] = c.w * s;
}

// The last block to get here runs f with thread 0. Ordering as NCCL's own P2P protocol does it, extended across
// blocks: every thread's writes, then the block barrier, then thread 0 fences at system scope (cumulative: it covers
// the block's writes) before its atomic (a release); the last block's thread 0 fences again after its atomic (an
// acquire) before f raises a flag. (The first version fenced in every thread before the barrier and not after it: a
// receiving rank then sometimes read its staging before the data had landed, 2026-12-02.)
template <typename F> __device__ __forceinline__ void vsLastBlock(unsigned* counter, F f) {
  __syncthreads();
  if (threadIdx.x == 0) {
    __threadfence_system();
    if (atomicAdd(counter, 1u) == gridDim.x - 1) {
      __threadfence_system();
      *counter = 0;
      f();
    }
  }
  __syncthreads();
}

// A unit is 1024 values; lane l of a warp owns one scale block of 32: the 16 values at 16 l and the 16 at 512 + 16 l.
// So each of a warp's two 16-byte store instructions writes 512 contiguous bytes, and its 32 scales go out as one
// contiguous 64-byte write (the first version wrote 128-byte runs plus separate 8-byte scale writes: many small PCIe
// packets, about 13.5 GB/s across the fabric where NCCL's ring moves 20).
#define VSI8_UNIT 1024

template <typename T> __device__ __forceinline__ void vsLoad16(const T* p, float v[16]);
template <> __device__ __forceinline__ void vsLoad16<float>(const float* p, float v[16]) {
#pragma unroll
  for (int k = 0; k < 4; k++) {
    const float4 f = reinterpret_cast<const float4*>(p)[k];
    v[4 * k] = f.x; v[4 * k + 1] = f.y; v[4 * k + 2] = f.z; v[4 * k + 3] = f.w;
  }
}
template <typename H2, typename T> __device__ __forceinline__ void vsLoad16h(const T* p, float v[16]) {
#pragma unroll
  for (int k = 0; k < 2; k++) {
    const uint4 u = reinterpret_cast<const uint4*>(p)[k];
    const H2* h = reinterpret_cast<const H2*>(&u);
#pragma unroll
    for (int j = 0; j < 4; j++) {
      float2 f;
      if constexpr (sizeof(T) == 2 && std::is_same<T, __nv_bfloat16>::value) f = __bfloat1622float2(h[j]);
      else f = __half22float2(h[j]);
      v[8 * k + 2 * j] = f.x; v[8 * k + 2 * j + 1] = f.y;
    }
  }
}
template <> __device__ __forceinline__ void vsLoad16<__nv_bfloat16>(const __nv_bfloat16* p, float v[16]) {
  vsLoad16h<__nv_bfloat162>(p, v);
}
template <> __device__ __forceinline__ void vsLoad16<__half>(const __half* p, float v[16]) { vsLoad16h<__half2>(p, v); }

template <typename T> __device__ __forceinline__ void vsStore16(T* p, const float v[16]);
template <> __device__ __forceinline__ void vsStore16<float>(float* p, const float v[16]) {
#pragma unroll
  for (int k = 0; k < 4; k++)
    reinterpret_cast<float4*>(p)[k] = make_float4(v[4 * k], v[4 * k + 1], v[4 * k + 2], v[4 * k + 3]);
}
template <> __device__ __forceinline__ void vsStore16<__nv_bfloat16>(__nv_bfloat16* p, const float v[16]) {
#pragma unroll
  for (int k = 0; k < 2; k++) {
    uint4 u;
    __nv_bfloat162* h = reinterpret_cast<__nv_bfloat162*>(&u);
#pragma unroll
    for (int j = 0; j < 4; j++) h[j] = __floats2bfloat162_rn(v[8 * k + 2 * j], v[8 * k + 2 * j + 1]);
    reinterpret_cast<uint4*>(p)[k] = u;
  }
}
template <> __device__ __forceinline__ void vsStore16<__half>(__half* p, const float v[16]) {
#pragma unroll
  for (int k = 0; k < 2; k++) {
    uint4 u;
    __half2* h = reinterpret_cast<__half2*>(&u);
#pragma unroll
    for (int j = 0; j < 4; j++) h[j] = __floats2half2_rn(v[8 * k + 2 * j], v[8 * k + 2 * j + 1]);
    reinterpret_cast<uint4*>(p)[k] = u;
  }
}
// The last unit may be partial (count not a multiple of 1024): loads past count read zeros, stores past it are
// dropped; element by element there, with the vector path's rounding (round to nearest), so every card stays identical.
template <typename T> __device__ __forceinline__ float vsToF(T x);
template <> __device__ __forceinline__ float vsToF<float>(float x) { return x; }
template <> __device__ __forceinline__ float vsToF<__nv_bfloat16>(__nv_bfloat16 x) { return __bfloat162float(x); }
template <> __device__ __forceinline__ float vsToF<__half>(__half x) { return __half2float(x); }
template <typename T> __device__ __forceinline__ T vsFromF(float x);
template <> __device__ __forceinline__ float vsFromF<float>(float x) { return x; }
template <> __device__ __forceinline__ __nv_bfloat16 vsFromF<__nv_bfloat16>(float x) { return __float2bfloat16_rn(x); }
template <> __device__ __forceinline__ __half vsFromF<__half>(float x) { return __float2half_rn(x); }
// The vector path needs 16-byte aligned addresses; the caller's buffers may be aligned to their element only (the
// decision to take this kernel depends on the count alone, the same on every rank), so others go element by element.
template <typename T>
__device__ __forceinline__ void vsLoad16g(const T* p, long long i, long long count, float v[16]) {
  if (i + 16 <= count && (reinterpret_cast<uintptr_t>(p + i) & 15) == 0) {
    vsLoad16<T>(p + i, v);
    return;
  }
#pragma unroll
  for (int k = 0; k < 16; k++) v[k] = i + k < count ? vsToF<T>(p[i + k]) : 0.f;
}
template <typename T>
__device__ __forceinline__ void vsStore16g(T* p, long long i, long long count, const float v[16]) {
  if (i + 16 <= count && (reinterpret_cast<uintptr_t>(p + i) & 15) == 0) {
    vsStore16<T>(p + i, v);
    return;
  }
#pragma unroll
  for (int k = 0; k < 16; k++)
    if (i + k < count) p[i + k] = vsFromF<T>(v[k]);
}
// 32 values (this lane's block) -> two 16-byte runs of int8 and one scale.
__device__ __forceinline__ void vsEnc32(const float v[32], uint4& q0, uint4& q1, __half& sc) {
  float m = 0.f;
#pragma unroll
  for (int i = 0; i < 32; i++) m = fmaxf(m, fabsf(v[i]));
  sc = __float2half(m / 127.f);
  const float s = __half2float(sc), inv = s > 0.f ? 1.f / s : 0.f;
  signed char q[32];
#pragma unroll
  for (int i = 0; i < 32; i++) q[i] = (signed char)max(-127, min(127, __float2int_rn(v[i] * inv)));
  q0 = *reinterpret_cast<const uint4*>(q);
  q1 = *reinterpret_cast<const uint4*>(q + 16);
}

// Fewer bits (NCCL_VRAMSHARE_INT8_BITS = 6 or 4): the same 32-value blocks, symmetric (-31..31 or -7..7, one fp16
// scale absmax / 31 or / 7), packed: 6 bits in 24 bytes per lane (16 at 16 l, 8 at 512 + 8 l), 4 bits in 16 (at 16 l).
template <int BITS> __device__ __forceinline__ void vsEncB(const float v[32], uint4& q0, uint4& q1, __half& sc) {
  if constexpr (BITS == 8) {
    vsEnc32(v, q0, q1, sc);
  } else {
  constexpr int QM = (1 << (BITS - 1)) - 1;
  float m = 0.f;
#pragma unroll
  for (int i = 0; i < 32; i++) m = fmaxf(m, fabsf(v[i]));
  sc = __float2half(m / (float)QM);
  const float s = __half2float(sc), inv = s > 0.f ? 1.f / s : 0.f;
  unsigned long long w[3] = {0, 0, 0};
#pragma unroll
  for (int i = 0; i < 32; i++) {
    const unsigned long long u = (unsigned long long)(max(-QM, min(QM, __float2int_rn(v[i] * inv))) & ((1 << BITS) - 1));
    const int pos = BITS * i, lo = pos >> 6, off = pos & 63;
    w[lo] |= u << off;
    if (off > 64 - BITS) w[lo + 1] |= u >> (64 - off);
  }
  q0 = make_uint4((unsigned)w[0], (unsigned)(w[0] >> 32), (unsigned)w[1], (unsigned)(w[1] >> 32));
  q1 = make_uint4((unsigned)w[2], (unsigned)(w[2] >> 32), 0u, 0u);
  }
}
// A lane's 32 values as the integers they were coded to (exact in f32).
template <int BITS> __device__ __forceinline__ void vsDecQ(uint4 q0, uint4 q1, float v[32]) {
  if constexpr (BITS == 8) {
    const signed char* a = reinterpret_cast<const signed char*>(&q0);
    const signed char* b = reinterpret_cast<const signed char*>(&q1);
#pragma unroll
    for (int i = 0; i < 16; i++) { v[i] = a[i]; v[16 + i] = b[i]; }
  } else {
    const unsigned long long w[3] = {(unsigned long long)q0.x | ((unsigned long long)q0.y << 32),
                                     (unsigned long long)q0.z | ((unsigned long long)q0.w << 32),
                                     (unsigned long long)q1.x | ((unsigned long long)q1.y << 32)};
#pragma unroll
    for (int i = 0; i < 32; i++) {
      const int pos = BITS * i, lo = pos >> 6, off = pos & 63;
      unsigned long long x = w[lo] >> off;
      if (off > 64 - BITS) x |= w[lo + 1] << (64 - off);
      v[i] = (float)(((int)(x & ((1 << BITS) - 1)) ^ (1 << (BITS - 1))) - (1 << (BITS - 1)));  // sign-extend
    }
  }
}
template <int BITS> __device__ __forceinline__ void vsDecB(uint4 q0, uint4 q1, __half sch, float v[32]) {
  vsDecQ<BITS>(q0, q1, v);
  const float s = __half2float(sch);
#pragma unroll
  for (int i = 0; i < 32; i++) v[i] *= s;
}
// The rotation (NCCL_VRAMSHARE_INT8_ROTATE=1): a lane's 32 values get fixed signs, then the 32-point Walsh-Hadamard
// transform, scaled to be orthonormal (R = H D / sqrt(32)). A sum commutes with it, so the owner adds rotated values
// and the result is rotated back once (D H / sqrt(32)). It spreads an outlier over its block: the block's scale no
// longer follows the outlier, and the other 31 values keep their precision. The signs keep a smooth block from
// collapsing into one coefficient.
#define VSI8_SIGNS 0x6a09e667u
__device__ __forceinline__ void vsWht32(float v[32]) {
#pragma unroll
  for (int h = 1; h < 32; h <<= 1)
#pragma unroll
    for (int i = 0; i < 32; i++)
      if ((i & h) == 0) {
        const float x = v[i], y = v[i + h];
        v[i] = x + y;
        v[i + h] = x - y;
      }
}
__device__ __forceinline__ void vsRotate(float v[32]) {
#pragma unroll
  for (int i = 0; i < 32; i++)
    if ((VSI8_SIGNS >> i) & 1) v[i] = -v[i];
  vsWht32(v);
#pragma unroll
  for (int i = 0; i < 32; i++) v[i] *= 0.17677669529663687f;
}
// Decoded and rotated back. The transform runs on the integers (exact: |sum| <= 32 * 127), then one multiply per
// value: the owner's own copy and every other rank's come out bit-identical.
template <int BITS, bool ROT> __device__ __forceinline__ void vsDecOut(uint4 q0, uint4 q1, __half sch, float v[32]) {
  if constexpr (!ROT) {
    vsDecB<BITS>(q0, q1, sch, v);
  } else {
    vsDecQ<BITS>(q0, q1, v);
    vsWht32(v);
    const float c = __half2float(sch) * 0.17677669529663687f;
#pragma unroll
    for (int i = 0; i < 32; i++) v[i] *= ((VSI8_SIGNS >> i) & 1) ? -c : c;
  }
}
// A unit's bytes and this lane's places in it.
template <int BITS> __device__ __forceinline__ void vsPutB(int8_t* unit, int lane, uint4 q0, uint4 q1) {
  if (BITS == 8) {
    *reinterpret_cast<uint4*>(unit + 16 * lane) = q0;
    *reinterpret_cast<uint4*>(unit + 512 + 16 * lane) = q1;
  } else if (BITS == 6) {
    *reinterpret_cast<uint4*>(unit + 16 * lane) = q0;
    *reinterpret_cast<uint2*>(unit + 512 + 8 * lane) = make_uint2(q1.x, q1.y);
  } else {
    *reinterpret_cast<uint4*>(unit + 16 * lane) = q0;
  }
}
template <int BITS> __device__ __forceinline__ void vsGetB(const int8_t* unit, int lane, uint4& q0, uint4& q1) {
  q0 = __ldcg(reinterpret_cast<const uint4*>(unit + 16 * lane));
  if (BITS == 8) q1 = __ldcg(reinterpret_cast<const uint4*>(unit + 512 + 16 * lane));
  else if (BITS == 6) { const uint2 t = __ldcg(reinterpret_cast<const uint2*>(unit + 512 + 8 * lane)); q1 = make_uint4(t.x, t.y, 0u, 0u); }
  else q1 = make_uint4(0u, 0u, 0u, 0u);
}

template <typename T, int BITS, bool ROT>
__global__ void __launch_bounds__(VSI8_NT) vsInt8AllReduce(const T* in, T* out, long long nu, long long count,
                                                           vsInt8Args a) {
  constexpr int UB = VSI8_UNIT * BITS / 8;  // bytes per unit
  unsigned* ctl = vsCtl(a.buf[a.me]);
  const unsigned e = *reinterpret_cast<volatile unsigned*>(ctl + VSI8_CTR) + 1;
  const int lane = threadIdx.x & 31, me = a.me, n = a.n;
  const long long w0 = (long long)blockIdx.x * (VSI8_NT / 32) + (threadIdx.x >> 5);
  const long long nw = (long long)gridDim.x * (VSI8_NT / 32);
  const int o0 = 16 * lane, o1 = 512 + 16 * lane;  // this lane's two runs within a unit
  const long long mb = a.ownb[me], mn = a.ownb[me + 1] - a.ownb[me];  // this rank's stretch: first unit, units
  // This warp's items among cnt: dealt across the grid by warp (order 0), or each block one contiguous stretch with its
  // warps side by side (order 1: a block writes one long run, as NCCL's channels do).
  auto span = [&](long long cnt, long long& j0, long long& j1, long long& js) {
    if (a.order == 1) {
      const long long per = (cnt + gridDim.x - 1) / gridDim.x, b0 = (long long)blockIdx.x * per;
      j0 = b0 + (threadIdx.x >> 5);
      j1 = b0 + per < cnt ? b0 + per : cnt;
      js = VSI8_NT / 32;
    } else {
      j0 = w0;
      j1 = cnt;
      js = nw;
    }
  };
  long long j0, j1, js;
  // push: the units other ranks own
  auto pushUnit = [&](long long u, int o) {
    float v[32];
    vsLoad16g<T>(in, u * VSI8_UNIT + o0, count, v);
    vsLoad16g<T>(in, u * VSI8_UNIT + o1, count, v + 16);
    if constexpr (ROT) vsRotate(v);
    uint4 q0, q1;
    __half sc;
    vsEncB<BITS>(v, q0, q1, sc);
    const int d = a.pull ? me : o;  // pull: into this rank's own outbox (its slot in its own buffer)
    vsPutB<BITS>(vsStgU<UB>(a, d, me, u), lane, q0, q1);
    vsSStgU<UB>(a, d, me, u)[lane] = sc;
  };
  if (a.order == 2) {
    // Order 2: each block takes a contiguous piece of every other owner's stretch and alternates between them, warp
    // step by warp step: every block writes one long run per destination, and every destination is fed by every block
    // (order 1 gave each destination half the blocks, so the slow link's half set the time).
    for (long long k = (a.skip & 1) ? (1ll << 62) : (threadIdx.x >> 5);; k += VSI8_NT / 32) {
      bool any = false;
      for (int o = 0; o < n; o++) {
        if (o == me) continue;
        const long long lo = a.ownb[o], len = a.ownb[o + 1] - lo, per = (len + gridDim.x - 1) / gridDim.x;
        const long long s0 = lo + (long long)blockIdx.x * per, s1 = s0 + per < lo + len ? s0 + per : lo + len;
        if (s0 + k >= s1) continue;
        any = true;
        pushUnit(s0 + k, o);
      }
      if (!any) break;
    }
  } else {
    span((a.skip & 1) ? 0 : nu - mn, j0, j1, js);
    for (long long j = j0; j < j1; j += js) {
      const long long u = j < mb ? j : j + mn;
      pushUnit(u, vsOwner(a, u));
    }
  }
  vsLastBlock(ctl + VSI8_CNT + 0, [&]() {
    for (int o = 0; o < n; o++)
      if (o != me) vsStRelease(vsCtl(a.buf[o]) + VSI8_RS + me, e);
  });
  // reduce
  if ((int)threadIdx.x < n && (int)threadIdx.x != me)
    while (vsLdAcquire(ctl + VSI8_RS + threadIdx.x) < e) {
    }
  __syncthreads();
  span((a.skip & 2) ? 0 : mn, j0, j1, js);
  for (long long j = j0; j < j1; j += js) {
    const long long u = mb + j;
    float s[32];
    vsLoad16g<T>(in, u * VSI8_UNIT + o0, count, s);
    vsLoad16g<T>(in, u * VSI8_UNIT + o1, count, s + 16);
    if constexpr (ROT) vsRotate(s);
    for (int src = 0; src < n; src++) {
      if (src == me) continue;
      uint4 q0, q1;
      const int h = a.pull ? src : me;  // pull: read src's outbox across the link
      vsGetB<BITS>(vsStgU<UB>(a, h, src, u), lane, q0, q1);
      float v[32];
      vsDecB<BITS>(q0, q1, __ldcg(vsSStgU<UB>(a, h, src, u) + lane), v);
#pragma unroll
      for (int i = 0; i < 32; i++) s[i] += v[i];
    }
    uint4 q0, q1;
    __half sc;
    vsEncB<BITS>(s, q0, q1, sc);
    float r[32];
    vsDecOut<BITS, ROT>(q0, q1, sc, r);  // what the other ranks will decode
    vsStore16g<T>(out, u * VSI8_UNIT + o0, count, r);
    vsStore16g<T>(out, u * VSI8_UNIT + o1, count, r + 16);
    if (a.pull) {  // the sum stays here; the others read it
      vsPutB<BITS>(vsSumU<UB>(a, me, u), lane, q0, q1);
      vsSSumU<UB>(a, me, u)[lane] = sc;
    } else {
      for (int o = 0; o < n; o++) {
        if (o == me) continue;
        vsPutB<BITS>(vsSumU<UB>(a, o, u), lane, q0, q1);
        vsSSumU<UB>(a, o, u)[lane] = sc;
      }
    }
  }
  vsLastBlock(ctl + VSI8_CNT + 1, [&]() {
    for (int o = 0; o < n; o++)
      if (o != me) vsStRelease(vsCtl(a.buf[o]) + VSI8_AG + me, e);
  });
  // gather
  if ((int)threadIdx.x < n && (int)threadIdx.x != me)
    while (vsLdAcquire(ctl + VSI8_AG + threadIdx.x) < e) {
    }
  __syncthreads();
  span((a.skip & 4) ? 0 : nu - mn, j0, j1, js);
  for (long long j = j0; j < j1; j += js) {
    const long long u = j < mb ? j : j + mn;
    uint4 q0, q1;
    const int h = a.pull ? vsOwner(a, u) : me;  // pull: read the owner's sum across the link
    vsGetB<BITS>(vsSumU<UB>(a, h, u), lane, q0, q1);
    float v[32];
    vsDecOut<BITS, ROT>(q0, q1, __ldcg(vsSSumU<UB>(a, h, u) + lane), v);
    vsStore16g<T>(out, u * VSI8_UNIT + o0, count, v);
    vsStore16g<T>(out, u * VSI8_UNIT + o1, count, v + 16);
  }
  vsLastBlock(ctl + VSI8_CNT + 2, [&]() { *reinterpret_cast<volatile unsigned*>(ctl + VSI8_CTR) = e; });
}

// ty: 0 f32, 1 bf16, 2 f16; bits 8, 6 or 4; rot 0 or 1; any count (the last unit may be partial).
#define VSI8_FNS(R)                                                                                                   \
  {{(const void*)&vsInt8AllReduce<float, 8, R>, (const void*)&vsInt8AllReduce<__nv_bfloat16, 8, R>,                   \
    (const void*)&vsInt8AllReduce<__half, 8, R>},                                                                     \
   {(const void*)&vsInt8AllReduce<float, 6, R>, (const void*)&vsInt8AllReduce<__nv_bfloat16, 6, R>,                   \
    (const void*)&vsInt8AllReduce<__half, 6, R>},                                                                     \
   {(const void*)&vsInt8AllReduce<float, 4, R>, (const void*)&vsInt8AllReduce<__nv_bfloat16, 4, R>,                   \
    (const void*)&vsInt8AllReduce<__half, 4, R>}}
cudaError_t ncclVramshareInt8Launch(void* out, const void* in, size_t count, int ty, int bits, int rot,
                                    const vsInt8Args* a, int nBlocks, cudaStream_t stream) {
  static const void* const fns[2][3][3] = {VSI8_FNS(false), VSI8_FNS(true)};
  const int b = bits == 6 ? 1 : bits == 4 ? 2 : 0;
  long long nu = (long long)((count + VSI8_UNIT - 1) / VSI8_UNIT), cnt = (long long)count;
  void* args[] = {(void*)&in, (void*)&out, (void*)&nu, (void*)&cnt, (void*)a};
  return cudaLaunchKernel(fns[rot ? 1 : 0][b][ty], dim3(nBlocks), dim3(VSI8_NT), args, 0, stream);
}
