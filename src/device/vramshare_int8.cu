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
 * Every rank ends with the same decoded sums. Flags carry the call number, kept in each rank's buffer and advanced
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

__device__ __forceinline__ unsigned vsLdAcquire(const unsigned* p) {
  unsigned v;
  asm volatile("ld.acquire.sys.global.u32 %0, [%1];\n" : "=r"(v) : "l"(p) : "memory");
  return v;
}
__device__ __forceinline__ void vsStRelease(unsigned* p, unsigned v) {
  asm volatile("st.release.sys.global.u32 [%0], %1;\n" ::"l"(p), "r"(v) : "memory");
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

template <typename T>
__global__ void __launch_bounds__(VSI8_NT) vsInt8AllReduce(const T* in, T* out, long long nu, vsInt8Args a) {
  unsigned* ctl = vsCtl(a.buf[a.me]);
  const unsigned e = *reinterpret_cast<volatile unsigned*>(ctl + VSI8_CTR) + 1;
  const int lane = threadIdx.x & 31, me = a.me, n = a.n;
  const long long w0 = (long long)blockIdx.x * (VSI8_NT / 32) + (threadIdx.x >> 5);
  const long long nw = (long long)gridDim.x * (VSI8_NT / 32);
  // push
  for (long long u = w0; u < nu; u += nw) {
    const int o = vsOwner(a, u);
    if (o == me) continue;
    float v[4];
    vsLoad4<T>(in + u * 128 + lane * 4, v);
    char4 q;
    __half sc;
    vsEncode(v, q, sc);
    *reinterpret_cast<char4*>(vsStg(a, o, me) + u * 128 + lane * 4) = q;
    if ((lane & 7) == 0) vsSStg(a, o, me)[u * 4 + lane / 8] = sc;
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
  for (long long u = a.ownb[me] + w0; u < a.ownb[me + 1]; u += nw) {
    float s[4];
    vsLoad4<T>(in + u * 128 + lane * 4, s);
    for (int src = 0; src < n; src++) {
      if (src == me) continue;
      float v[4];
      vsDecode(vsStg(a, me, src) + u * 128 + lane * 4, vsSStg(a, me, src) + u * 4 + lane / 8, v);
      s[0] += v[0]; s[1] += v[1]; s[2] += v[2]; s[3] += v[3];
    }
    char4 q;
    __half sc;
    vsEncode(s, q, sc);
    const float d = __half2float(sc);
    const float r[4] = {q.x * d, q.y * d, q.z * d, q.w * d};  // what the other ranks will decode
    vsStore4<T>(out + u * 128 + lane * 4, r);
    for (int o = 0; o < n; o++) {
      if (o == me) continue;
      *reinterpret_cast<char4*>(vsSum(a, o) + u * 128 + lane * 4) = q;
      if ((lane & 7) == 0) vsSSum(a, o)[u * 4 + lane / 8] = sc;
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
  for (long long u = w0; u < nu; u += nw) {
    if (vsOwner(a, u) == me) continue;
    float v[4];
    vsDecode(vsSum(a, me) + u * 128 + lane * 4, vsSSum(a, me) + u * 4 + lane / 8, v);
    vsStore4<T>(out + u * 128 + lane * 4, v);
  }
  vsLastBlock(ctl + VSI8_CNT + 2, [&]() { *reinterpret_cast<volatile unsigned*>(ctl + VSI8_CTR) = e; });
}

// ty: 0 f32, 1 bf16, 2 f16. count % 128 == 0.
cudaError_t ncclVramshareInt8Launch(void* out, const void* in, size_t count, int ty, const vsInt8Args* a, int nBlocks,
                                    cudaStream_t stream) {
  static const void* const fns[3] = {(const void*)&vsInt8AllReduce<float>,
                                     (const void*)&vsInt8AllReduce<__nv_bfloat16>,
                                     (const void*)&vsInt8AllReduce<__half>};
  long long nu = (long long)(count / 128);
  void* args[] = {(void*)&in, (void*)&out, (void*)&nu, (void*)a};
  return cudaLaunchKernel(fns[ty], dim3(nBlocks), dim3(VSI8_NT), args, 0, stream);
}
