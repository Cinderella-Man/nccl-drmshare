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
#include "vramshare_oneshot_args.h"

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

/*************************************************************************
 * The one-shot all-reduce for three or more ranks over CUDA P2P (v4): every rank writes its input into a slot of every
 * other rank's staging and adds the inputs locally, in rank order (f32 accumulate, one rounding), so every rank gets
 * the same bits. Without a fence: the data travels in NCCL's LL128 form, 128-byte lines of 120 data bytes and an
 * 8-byte flag (the call's number), written by 8 lanes of a warp in one store instruction and read back the same way,
 * re-read until the flag matches, which relies on a 128-byte line arriving whole (the rule LL128 itself relies on, so
 * it runs only where the fork allows LL128 over PCIe). On three RTX 3090s (one behind the chipset) a standalone test
 * took 4-48 KiB all-reduces 18-39 % below NCCL's ring (20 KiB: 12.2 against 15.2 us); the same shape with a fence and
 * a flag word only tied NCCL (runs.md L3).
 *
 * The two-step shape (from NCCL_VRAMSHARE_ONESHOTN_TWO_MIN, three or more ranks): the lines split into nRanks chunks,
 * rank q owns chunk q. Each rank sends chunk q of its input to rank q; the owner adds the nRanks inputs in rank order,
 * line by line, writes the sum and sends it on to every other rank, which takes each other chunk from its owner. Per
 * card 2(n-1)/n of the data goes out (the ring's amount; the one-step shape sends n-1 times the data) in two hops (the
 * ring: 2(n-1)). Standalone on three RTX 3090s: 20 KiB 10.3 against NCCL's 15.2 us, 32-48 KiB -38 %, 128 KiB -16 %.
 *
 * Layout (VsOneShotNArgs, compact since 2026-12-03): the call's parity picks one of two halves; inside it a call packs
 * its slots by its own lines per block (block, step, source), so a small call's lines lie close together in the other
 * card's memory (with fixed per-block regions sized for 384 KiB, 96-128 KiB calls were 1-4 % slower). Because slots
 * move with the call's size, a line's flag is the call's number, one per call for every block (the last block to
 * finish advances it), never a per-block count: a stale line from any earlier call can never match. A half is written
 * again only two calls later, after its readers have sent the call in between, i.e. after their kernel of the earlier
 * call ended. Bytes 512-519 of the counter buffer: the call counter (64-bit); 520-523: the blocks' finish ticket.
 *************************************************************************/
namespace {

__device__ __forceinline__ void vsSt128(void* a, uint64_t x, uint64_t y) {
  asm volatile("st.volatile.global.v2.u64 [%0], {%1,%2};" :: "l"(a), "l"(x), "l"(y) : "memory");
}
__device__ __forceinline__ void vsLd128(const void* a, uint64_t& x, uint64_t& y) {
  asm volatile("ld.volatile.global.v2.u64 {%0,%1}, [%2];" : "=l"(x), "=l"(y) : "l"(a) : "memory");
}
// 8-byte words of the caller's buffers; AL: both 8-byte aligned, else four 2-byte pieces (every type is 2-byte aligned)
template <bool AL> __device__ __forceinline__ uint64_t vsLdw(const char* p, size_t i) {
  if (AL) return reinterpret_cast<const uint64_t*>(p)[i];
  const uint16_t* h = reinterpret_cast<const uint16_t*>(p) + 4 * i;
  return (uint64_t)h[0] | ((uint64_t)h[1] << 16) | ((uint64_t)h[2] << 32) | ((uint64_t)h[3] << 48);
}
template <bool AL> __device__ __forceinline__ void vsStw(char* p, size_t i, uint64_t v) {
  if (AL) { reinterpret_cast<uint64_t*>(p)[i] = v; return; }
  uint16_t* h = reinterpret_cast<uint16_t*>(p) + 4 * i;
  h[0] = (uint16_t)v; h[1] = (uint16_t)(v >> 16); h[2] = (uint16_t)(v >> 32); h[3] = (uint16_t)(v >> 48);
}
// The sum of n words in rank order: f32 (two per word), bf16 or f16 (four per word, added in f32, rounded once)
template <int TY> __device__ __forceinline__ uint64_t vsSumWords(const uint64_t* w, int n) {
  if (TY == 0) {
    float a = __uint_as_float((uint32_t)w[0]), b = __uint_as_float((uint32_t)(w[0] >> 32));
    for (int k = 1; k < n; k++) { a += __uint_as_float((uint32_t)w[k]); b += __uint_as_float((uint32_t)(w[k] >> 32)); }
    return (uint64_t)__float_as_uint(a) | ((uint64_t)__float_as_uint(b) << 32);
  }
  float f[4];
  for (int j = 0; j < 4; j++) {
    unsigned short u = (unsigned short)(w[0] >> (16 * j));
    f[j] = TY == 1 ? __bfloat162float(__ushort_as_bfloat16(u)) : __half2float(__ushort_as_half(u));
  }
  for (int k = 1; k < n; k++)
    for (int j = 0; j < 4; j++) {
      unsigned short u = (unsigned short)(w[k] >> (16 * j));
      f[j] += TY == 1 ? __bfloat162float(__ushort_as_bfloat16(u)) : __half2float(__ushort_as_half(u));
    }
  uint64_t r = 0;
  for (int j = 0; j < 4; j++) {
    unsigned short u = TY == 1 ? __bfloat16_as_ushort(__float2bfloat16_rn(f[j])) : __half_as_ushort(__float2half_rn(f[j]));
    r |= (uint64_t)u << (16 * j);
  }
  return r;
}

// The last block of a call to finish advances the call counter (every block read it at its start; the next call is a
// later kernel, which sees the write).
__device__ __forceinline__ void vsCallDone(unsigned long long* cnt, int nb, unsigned long long e) {
  if (threadIdx.x != 0) return;
  unsigned* ticket = reinterpret_cast<unsigned*>(cnt + 1);
  __threadfence();
  if (atomicAdd(ticket, 1u) == (unsigned)(nb - 1)) {
    *reinterpret_cast<volatile unsigned*>(ticket) = 0;
    *reinterpret_cast<volatile unsigned long long*>(cnt) = e;
    __threadfence();
  }
}

template <int TY, bool AL>
__global__ void __launch_bounds__(512) vsOneShotLL128N(const char* in, char* out, size_t nw, VsOneShotNArgs a) {
  const int b = blockIdx.x, nb = gridDim.x, t = threadIdx.x, nt = blockDim.x;
  const int lane = t & 31, w = t >> 5, nwarp = nt >> 5, j = lane & 7, sub = lane >> 3;
  const int rank = a.rank, nr = a.nRanks;
  unsigned long long* cnt = a.cnt;
  __shared__ unsigned long long sEpoch;
  if (t == 0) sEpoch = *reinterpret_cast<volatile unsigned long long*>(cnt) + 1;  // one number per call, every block
  __syncthreads();
  const uint64_t e = sEpoch;
  const size_t nl = (nw + 14) / 15, per = (nl + nb - 1) / nb;
  const size_t L0 = min(nl, (size_t)b * per), L1 = min(nl, L0 + per);
  const size_t k0 = j < 7 ? 2 * j : 14;  // lane j of a line carries data words 2j, 2j+1, or word 14 and the flag
  const size_t cr = per * 128, hb = (size_t)(e & 1) * a.half;  // this call's slot size; its parity's half
  const size_t base = hb + (size_t)(b * 2) * a.srcMul * cr;      // block b, step 0
  const size_t dOff = base + (a.srcMul > 1 ? (size_t)rank * cr : 0);
  // Send: this block's lines, 4 per warp and step, into slot `rank` of every other rank's region
  for (size_t L = L0 + (size_t)w * 4 + sub; L - sub < L1; L += (size_t)nwarp * 4) {
    if (L >= L1) continue;
    const size_t i0 = L * 15 + k0;
    const uint64_t x = i0 < nw ? vsLdw<AL>(in, i0) : 0;
    const uint64_t y = j < 7 ? (i0 + 1 < nw ? vsLdw<AL>(in, i0 + 1) : 0) : e;
    const size_t off = dOff + (L - L0) * 128 + j * 16;
    for (int q = 0; q < nr; q++)
      if (q != rank) vsSt128(a.dst[q] + off, x, y);
  }
  // Receive and add, in rank order
  for (size_t L = L0 + (size_t)w * 4 + sub; L - sub < L1; L += (size_t)nwarp * 4) {
    const bool ok = L < L1;
    const size_t i0 = L * 15 + k0;
    uint64_t wa[VS_ONESHOT_MAXRANKS], wc[VS_ONESHOT_MAXRANKS];
    for (int q = 0; q < nr; q++) {
      if (q == rank) {
        wa[q] = ok && i0 < nw ? vsLdw<AL>(in, i0) : 0;
        wc[q] = ok && j < 7 && i0 + 1 < nw ? vsLdw<AL>(in, i0 + 1) : 0;
      } else {
        const char* src = a.src[q] + base + (a.srcMul > 1 ? (size_t)q * cr : 0) + (L - L0) * 128 + j * 16;
        uint64_t x = 0, y = e;
        if (ok) vsLd128(src, x, y);
        while (__any_sync(0xffffffffu, j == 7 && y != e)) {
          if (ok) vsLd128(src, x, y);
        }
        wa[q] = x;
        wc[q] = y;
      }
    }
    if (ok) {
      if (i0 < nw) vsStw<AL>(out, i0, vsSumWords<TY>(wa, nr));
      if (j < 7 && i0 + 1 < nw) vsStw<AL>(out, i0 + 1, vsSumWords<TY>(wc, nr));
    }
  }
  __syncthreads();
  vsCallDone(cnt, nb, e);
}


template <int TY, bool AL>
__global__ void __launch_bounds__(512) vsOneShotLL128N2(const char* in, char* out, size_t nw, VsOneShotNArgs a) {
  const int b = blockIdx.x, nb = gridDim.x, t = threadIdx.x, nt = blockDim.x;
  const int lane = t & 31, w = t >> 5, nwarp = nt >> 5, j = lane & 7, sub = lane >> 3;
  const int rank = a.rank, nr = a.nRanks;
  unsigned long long* cnt = a.cnt;
  __shared__ unsigned long long sEpoch;
  if (t == 0) sEpoch = *reinterpret_cast<volatile unsigned long long*>(cnt) + 1;  // one number per call, every block
  __syncthreads();
  const uint64_t e = sEpoch;
  const size_t nl = (nw + 14) / 15, C = (nl + nr - 1) / nr, per = (C + nb - 1) / nb;
  const size_t k0 = j < 7 ? 2 * j : 14;
  const size_t cr = per * 128, hb = (size_t)(e & 1) * a.half;
  const size_t base0 = hb + (size_t)(b * 2) * a.srcMul * cr, base1 = base0 + (size_t)a.srcMul * cr;  // steps 0 and 1
  auto slot = [&](int k) -> size_t { return a.srcMul > 1 ? (size_t)k * cr : 0; };
  // block b's lines of chunk q: [a0, a1)
  auto range = [&](int q, size_t& a0, size_t& a1) {
    const size_t c0 = min(nl, (size_t)q * C), c1 = min(nl, c0 + C);
    a0 = min(c1, c0 + (size_t)b * per);
    a1 = min(c1, a0 + per);
  };
  size_t A0, A1;
  // Step 1: chunk q of the input to its owner q (slot `rank` of step 0)
  for (int q = 0; q < nr; q++) {
    if (q == rank) continue;
    range(q, A0, A1);
    for (size_t L = A0 + (size_t)w * 4 + sub; L - sub < A1; L += (size_t)nwarp * 4) {
      if (L >= A1) continue;
      const size_t i0 = L * 15 + k0;
      const uint64_t x = i0 < nw ? vsLdw<AL>(in, i0) : 0;
      const uint64_t y = j < 7 ? (i0 + 1 < nw ? vsLdw<AL>(in, i0 + 1) : 0) : e;
      vsSt128(a.dst[q] + base0 + slot(rank) + (L - A0) * 128 + j * 16, x, y);
    }
  }
  // This rank's chunk: add the inputs in rank order, write the sum, send it on (slot `rank` of step 1)
  range(rank, A0, A1);
  for (size_t L = A0 + (size_t)w * 4 + sub; L - sub < A1; L += (size_t)nwarp * 4) {
    const bool ok = L < A1;
    const size_t i0 = L * 15 + k0;
    uint64_t wa[VS_ONESHOT_MAXRANKS], wc[VS_ONESHOT_MAXRANKS];
    for (int q = 0; q < nr; q++) {
      if (q == rank) {
        wa[q] = ok && i0 < nw ? vsLdw<AL>(in, i0) : 0;
        wc[q] = ok && j < 7 && i0 + 1 < nw ? vsLdw<AL>(in, i0 + 1) : 0;
      } else {
        const char* src = a.src[q] + base0 + slot(q) + (L - A0) * 128 + j * 16;
        uint64_t x = 0, y = e;
        if (ok) vsLd128(src, x, y);
        while (__any_sync(0xffffffffu, j == 7 && y != e)) {
          if (ok) vsLd128(src, x, y);
        }
        wa[q] = x;
        wc[q] = y;
      }
    }
    if (ok) {
      const uint64_t sa = vsSumWords<TY>(wa, nr), sc = j < 7 ? vsSumWords<TY>(wc, nr) : e;
      if (i0 < nw) vsStw<AL>(out, i0, sa);
      if (j < 7 && i0 + 1 < nw) vsStw<AL>(out, i0 + 1, sc);
      const size_t off = base1 + slot(rank) + (L - A0) * 128 + j * 16;
      for (int q = 0; q < nr; q++)
        if (q != rank) vsSt128(a.dst[q] + off, sa, sc);
    }
  }
  // Step 2: the other chunks' sums from their owners
  for (int q = 0; q < nr; q++) {
    if (q == rank) continue;
    range(q, A0, A1);
    for (size_t L = A0 + (size_t)w * 4 + sub; L - sub < A1; L += (size_t)nwarp * 4) {
      const bool ok = L < A1;
      const size_t i0 = L * 15 + k0;
      const char* src = a.src[q] + base1 + slot(q) + (L - A0) * 128 + j * 16;
      uint64_t x = 0, y = e;
      if (ok) vsLd128(src, x, y);
      while (__any_sync(0xffffffffu, j == 7 && y != e)) {
        if (ok) vsLd128(src, x, y);
      }
      if (ok) {
        if (i0 < nw) vsStw<AL>(out, i0, x);
        if (j < 7 && i0 + 1 < nw) vsStw<AL>(out, i0 + 1, y);
      }
    }
  }
  __syncthreads();
  vsCallDone(cnt, nb, e);
}

}  // namespace

cudaError_t ncclVramshareOneShotNLaunch(void* out, const void* in, size_t count, int ty, int shape, const VsOneShotNArgs* args,
                                        int nBlocks, int nThreads, cudaStream_t stream) {
  const int al = ((reinterpret_cast<uintptr_t>(in) | reinterpret_cast<uintptr_t>(out)) & 7) == 0;
  static const void* const fns[2][2][3] = {
    {{(const void*)&vsOneShotLL128N<0, false>, (const void*)&vsOneShotLL128N<1, false>, (const void*)&vsOneShotLL128N<2, false>},
     {(const void*)&vsOneShotLL128N<0, true>, (const void*)&vsOneShotLL128N<1, true>, (const void*)&vsOneShotLL128N<2, true>}},
    {{(const void*)&vsOneShotLL128N2<0, false>, (const void*)&vsOneShotLL128N2<1, false>, (const void*)&vsOneShotLL128N2<2, false>},
     {(const void*)&vsOneShotLL128N2<0, true>, (const void*)&vsOneShotLL128N2<1, true>, (const void*)&vsOneShotLL128N2<2, true>}}};
  const char* inC = static_cast<const char*>(in);
  char* outC = static_cast<char*>(out);
  size_t nw = count * (ty == 0 ? 4 : 2) / 8;  // the caller passes only counts whose bytes are a multiple of 8
  VsOneShotNArgs a = *args;
  void* kargs[] = {(void*)&inC, (void*)&outC, (void*)&nw, (void*)&a};
  return cudaLaunchKernel(fns[shape ? 1 : 0][al][ty], dim3(nBlocks), dim3(nThreads), kargs, 0, stream);
}
