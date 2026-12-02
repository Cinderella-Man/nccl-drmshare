/*************************************************************************
 * VRAMShare fork: a one-shot all-reduce for two ranks over CUDA P2P, in two shapes.
 *
 * Push (shape 0): each block stores its slice of the input into the other card's staging region (P2P writes), makes
 * the stores visible, sets its flag in the other card's memory and waits for the other card's flag in its own, then
 * adds its input and what arrived, locally.
 * Read (shape 1, for pairs whose reads are fast, graph/paths.cc): each block copies its slice into its own staging
 * region (local writes), sets its flag, waits for the other's, then adds its input and the other card's staging,
 * read over P2P. Push and read calls may alternate: a block's regions and counter are the same for both shapes, and
 * the double buffering holds across them (a region is written again only two calls of that block later, after the
 * other card has signalled the call in between, i.e. after its kernel of the earlier call has finished). One cross-GPU wait per call, against the ring's two dependent steps and NCCL's
 * FIFO and protocol machinery: on two RTX 3090s (Ryzen 9 5900X, X570) this shape was 8-33 % faster than NCCL from
 * 8 KiB to 1 MiB in a standalone test on two RTX 3090s. Host side: misc/vramshare_oneshot.cc.
 *
 * Layout of each rank's buffer (allocated once per communicator, mapped on the other card): bytes 0-255 the flags the
 * other card writes (one word per block), 256-511 this card's own per-block call counters, from 4096 one region per
 * block and parity (block b, parity p at 4096 + (2b + p) * region). A block only ever touches its own regions, and
 * its counter counts only the calls it took part in, so calls with different block counts never meet, and the
 * double buffering holds per block: block b writes parity p again only after the other card's block b has signalled
 * the call in between, which it does in a later kernel than the one that read parity p. The counters live on the
 * device, so captured CUDA graphs replay correctly.
 *
 * Both ranks add the same two values (in + other), so results are bit-identical on both, and equal to NCCL's for two
 * ranks (one correctly rounded addition).
 *************************************************************************/

#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <stdint.h>

namespace {

template <int TY> struct VsElt;
template <> struct VsElt<0> {
  typedef float T;
  static __device__ __forceinline__ float add(float a, float b) { return a + b; }
  static __device__ __forceinline__ uint4 add16(uint4 a, uint4 b) {
    uint4 r;
    r.x = __float_as_uint(__uint_as_float(a.x) + __uint_as_float(b.x));
    r.y = __float_as_uint(__uint_as_float(a.y) + __uint_as_float(b.y));
    r.z = __float_as_uint(__uint_as_float(a.z) + __uint_as_float(b.z));
    r.w = __float_as_uint(__uint_as_float(a.w) + __uint_as_float(b.w));
    return r;
  }
};
template <> struct VsElt<1> {
  typedef __nv_bfloat16 T;
  static __device__ __forceinline__ __nv_bfloat16 add(__nv_bfloat16 a, __nv_bfloat16 b) {
    return __float2bfloat16_rn(__bfloat162float(a) + __bfloat162float(b));
  }
  static __device__ __forceinline__ uint4 add16(uint4 a, uint4 b) {
    const __nv_bfloat162* x = reinterpret_cast<const __nv_bfloat162*>(&a);
    const __nv_bfloat162* y = reinterpret_cast<const __nv_bfloat162*>(&b);
    uint4 r;
    __nv_bfloat162* z = reinterpret_cast<__nv_bfloat162*>(&r);
#pragma unroll
    for (int k = 0; k < 4; k++) {
      float2 fx = __bfloat1622float2(x[k]), fy = __bfloat1622float2(y[k]);
      z[k] = __floats2bfloat162_rn(fx.x + fy.x, fx.y + fy.y);
    }
    return r;
  }
};
template <> struct VsElt<2> {
  typedef __half T;
  static __device__ __forceinline__ __half add(__half a, __half b) {
    return __float2half_rn(__half2float(a) + __half2float(b));
  }
  static __device__ __forceinline__ uint4 add16(uint4 a, uint4 b) {
    const __half2* x = reinterpret_cast<const __half2*>(&a);
    const __half2* y = reinterpret_cast<const __half2*>(&b);
    uint4 r;
    __half2* z = reinterpret_cast<__half2*>(&r);
#pragma unroll
    for (int k = 0; k < 4; k++) {
      float2 fx = __half22float2(x[k]), fy = __half22float2(y[k]);
      z[k] = __floats2half2_rn(fx.x + fy.x, fx.y + fy.y);
    }
    return r;
  }
};

template <int TY, int SHAPE>
__global__ void __launch_bounds__(512) vsOneShot(const char* in, char* out, size_t count, char* mine, char* peer,
                                                 size_t region) {
  typedef typename VsElt<TY>::T T;
  const int b = blockIdx.x, nb = gridDim.x, tid = threadIdx.x, nt = blockDim.x;
  const size_t per = 16 / sizeof(T);  // elements in 16 bytes: slices start on 16-byte boundaries
  const size_t chunk = ((count + nb - 1) / nb + per - 1) / per * per;
  const size_t lo = min(count, (size_t)b * chunk), hi = min(count, lo + chunk), n = hi - lo;

  volatile unsigned* myFlags = reinterpret_cast<volatile unsigned*>(mine);
  unsigned* myCount = reinterpret_cast<unsigned*>(mine + 256);
  volatile unsigned* peerFlags = reinterpret_cast<volatile unsigned*>(peer);
  __shared__ unsigned sEpoch;
  __shared__ volatile unsigned sReadBack;
  if (tid == 0) sEpoch = myCount[b] + 1;
  __syncthreads();
  const unsigned epoch = sEpoch;
  const size_t off = 4096 + ((size_t)b * 2 + (epoch & 1)) * region;
  const T* src = reinterpret_cast<const T*>(in) + lo;
  T* dst = reinterpret_cast<T*>(out) + lo;
  // Push: write into the other card's region, add what lands in this card's. Read: write into this card's region,
  // add what is in the other card's.
  T* stageOut = reinterpret_cast<T*>((SHAPE == 0 ? peer : mine) + off);
  const T* stageIn = reinterpret_cast<const T*>((SHAPE == 0 ? mine : peer) + off);
  // The vector path depends on this rank's pointers only; the staging layout (element i at i) does not.
  const bool vec = ((reinterpret_cast<uintptr_t>(src) | reinterpret_cast<uintptr_t>(dst)) & 15) == 0;
  const size_t n16 = vec ? n / per : 0;

  for (size_t i = tid; i < n16; i += nt)
    reinterpret_cast<uint4*>(stageOut)[i] = reinterpret_cast<const uint4*>(src)[i];
  for (size_t i = n16 * per + tid; i < n; i += nt) stageOut[i] = src[i];
  __threadfence_system();  // every thread: its stores visible to the other card before the block's flag
  __syncthreads();
  if (tid == 0) {
    __threadfence_system();
    if (SHAPE == 0) {
      // Push: read 4 bytes back from the other card before its flag. A PCIe read does not pass earlier writes, so once
      // it returns this block's stores have landed there; fences alone let them arrive after the flag on a link
      // through an AMD chipset (the release .3 soak, 2026-12-03: one call in thousands on GPUs 0 + 1 of three RTX
      // 3090s, rank 0 adding stale staging), as VRAMShare's transport found on 2026-11-27 (its ORDER=readback).
      sReadBack = *reinterpret_cast<const volatile unsigned*>(peer + off);  // the store waits for the read's data
      __threadfence_system();
    }
    peerFlags[b] = epoch;
    while ((int)(myFlags[b] - epoch) < 0) {
    }
    __threadfence_system();
    myCount[b] = epoch;
  }
  __syncthreads();
  for (size_t i = tid; i < n16; i += nt) {
    uint4 a = reinterpret_cast<const uint4*>(src)[i];
    uint4 o = __ldcg(reinterpret_cast<const uint4*>(stageIn) + i);
    reinterpret_cast<uint4*>(dst)[i] = VsElt<TY>::add16(a, o);
  }
  for (size_t i = n16 * per + tid; i < n; i += nt) {
    T a = src[i];
    T o = stageIn[i];
    dst[i] = VsElt<TY>::add(a, o);
  }
}

}  // namespace

// ty: 0 f32, 1 bf16, 2 f16; shape: 0 push, 1 read. mine: this rank's buffer; peer: the other rank's, mapped here;
// region: bytes per block and parity. Returns the launch's error.
cudaError_t ncclVramshareOneShotLaunch(void* out, const void* in, size_t count, int ty, int shape, char* mine,
                                       char* peer, size_t region, int nBlocks, int nThreads, cudaStream_t stream) {
  static const void* const fns[2][3] = {
    {(const void*)&vsOneShot<0, 0>, (const void*)&vsOneShot<1, 0>, (const void*)&vsOneShot<2, 0>},
    {(const void*)&vsOneShot<0, 1>, (const void*)&vsOneShot<1, 1>, (const void*)&vsOneShot<2, 1>}};
  const void* fn = fns[shape ? 1 : 0][ty];
  const char* inC = static_cast<const char*>(in);
  char* outC = static_cast<char*>(out);
  void* args[] = {(void*)&inC, (void*)&outC, (void*)&count, (void*)&mine, (void*)&peer, (void*)&region};
  return cudaLaunchKernel(fn, dim3(nBlocks), dim3(nThreads), args, 0, stream);
}
