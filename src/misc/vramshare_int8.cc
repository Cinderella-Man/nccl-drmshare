/*************************************************************************
 * VRAMShare fork: the compressed all-reduce over CUDA P2P, host side (the kernel and its buffer layout:
 * device/vramshare_int8.cu).
 *
 * Opt-in (NCCL_VRAMSHARE_INT8=1; lossy: about 0.6 % rms error against the exact sum, where NCCL's bf16 sums have
 * about 0.2 %): for a communicator on one node where every pair goes over CUDA P2P (NCCL_P2P_DISABLE / _LEVEL
 * respected, no copy-engine P2P, VRAMShare's own transport off), each rank allocates one buffer with NCCL's shareable
 * allocator, the ranks exchange descriptors and settings over the bootstrap and every rank maps every other rank's
 * buffer (in one process through the allocation handle, across processes through NCCL's import), as the P2P
 * transport does for its own buffers. Sum all-reduces of f32, bf16 and f16 of NCCL_VRAMSHARE_INT8_MIN bytes and more
 * (default 1 MiB), with a count (rounded up to units of 1024; the last unit may be partial) at most the staging's size
 * (NCCL_VRAMSHARE_INT8_MAX values, default 16 Mi), then launch the compressed kernel on the caller's stream and never reach NCCL's planner.
 * Every rank must use the same settings; the setup compares them and leaves the path off on every rank otherwise.
 * Freed at communicator destruction (ncclVramshareInt8Free, from commFree).
 *************************************************************************/

#include "comm.h"
#include "info.h"
#include "bootstrap.h"
#include "p2p.h"
#include "alloc.h"
#include "graph.h"
#include "transport.h"
#include "vramshare_int8.h"
#include "vramshare_oneshot.h"  // the direct lane's buffers (kind 2)
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <string>

static long vsI8Setting(const char* name, long def) {
  const char* e = getenv(name);
  return e && *e ? strtol(e, nullptr, 0) : def;
}

struct vsI8Exchange {
  ncclIpcDesc desc;
  void* ptr;
  size_t size;
  uint64_t hostHash, pidHash;
  long on, minBytes, cap, kind, bits, rot, inl, pull;
  int fd;  // kind 2: this rank's dma-buf, a number in the other rank's process
};

static size_t vsI8Size(int n, size_t cap) { return 4096 + (size_t)n * cap + (size_t)n * (cap / 32) * 2 + cap + (cap / 32) * 2; }

ncclResult_t ncclVramshareInt8Setup(struct ncclComm* comm) {
  comm->vramshareInt8 = nullptr;
  const int n = comm->nRanks, me = comm->rank;
  if (n < 2 || n > VSI8_MAXRANKS || comm->nNodes != 1) return ncclSuccess;  // the same on every rank: no exchange
  // From here every rank takes part in the exchange, also with the path off here: the setting may differ between
  // processes, and a rank that skipped the exchange would leave the others waiting.
  const char* why = vsI8Setting("NCCL_VRAMSHARE_INT8", 0) == 0 ? "NCCL_VRAMSHARE_INT8 is not set to 1" : nullptr;
  if (!why && vsI8Setting("NCCL_P2P_USE_CUDA_MEMCPY", 0)) why = "NCCL_P2P_USE_CUDA_MEMCPY";
  // Kind 1: every pair over CUDA P2P. Kind 2: two ranks on VRAMShare's direct lane (no CUDA P2P between them, e.g. a
  // Tesla V100 + RTX 3090 on the closed driver), the buffers shared as the one-shot's are (transport/vramshare.cc).
  long kind = 0;
  if (!why) {
    bool allP2p = true;
    for (int a = 0; allP2p && a < n; a++)
      for (int b = a + 1; allP2p && b < n; b++) {
        int p2p = 0;
        if (ncclTopoCheckP2p(comm, comm->topo, a, b, &p2p, nullptr, nullptr, nullptr, nullptr) != ncclSuccess || !p2p)
          allP2p = false;
      }
    const char* dw = nullptr;
    if (allP2p) kind = 1;
    else if (n == 2 && ncclVramshareDirectPair(comm, 1 - me, &dw)) kind = 2;
    else why = n == 2 && dw ? dw : "a pair goes neither over CUDA P2P nor (two ranks) over VRAMShare's direct lane";
  }
  struct vsI8Exchange* ex;
  NCCLCHECK(ncclCalloc(&ex, n));
  struct vsI8Exchange* mine = ex + me;
  mine->on = why == nullptr;
  mine->kind = kind;
  mine->fd = -1;
  struct ncclVramshareOneShotVk* vk = nullptr;
  std::string vkWhy;
  mine->minBytes = vsI8Setting("NCCL_VRAMSHARE_INT8_MIN", 1 << 20);
  mine->cap = vsI8Setting("NCCL_VRAMSHARE_INT8_MAX", 16 << 20) / 1024 * 1024;
  if (mine->cap < 1024) mine->on = 0, why = "NCCL_VRAMSHARE_INT8_MAX below 1024";
  mine->bits = vsI8Setting("NCCL_VRAMSHARE_INT8_BITS", 8);
  if (mine->bits != 8 && mine->bits != 6 && mine->bits != 4)
    mine->on = 0, why = "NCCL_VRAMSHARE_INT8_BITS must be 8, 6 or 4";
  // On by default: free in time, and the error 2.6x smaller (KL divergence of llama.cpp's tokens -42 % at 8 bits).
  mine->rot = vsI8Setting("NCCL_VRAMSHARE_INT8_ROTATE", 1) != 0;
  mine->inl = vsI8Setting("NCCL_VRAMSHARE_INT8_INLINE", 0) != 0;
  // Unset: read where the fork's per-communicator rule reads over CUDA P2P (graph/paths.cc: AMD CPU, every pair on
  // the CPU's lanes at x8 Gen4 or better, sm_86; two RTX 3090s there: 11.2 GB/s each way reading against 8.3
  // writing). 0: push. 1: read over CUDA P2P. 2: also on VRAMShare's direct lane (experiment).
  const long rd = vsI8Setting("NCCL_VRAMSHARE_INT8_READ", -1);
  mine->pull = rd < 0 ? (kind == 1 && ncclTopoVramshareP2pRead(comm, 0, 1)) : (rd == 1 && kind == 1) || rd == 2;
  mine->hostHash = comm->peerInfo[me].hostHash;
  mine->pidHash = comm->peerInfo[me].pidHash;
  if (mine->on && kind == 2) {
    mine->size = vsI8Size(n, (size_t)mine->cap);
    ncclVramshareOneShotVkAlloc(comm, 1 - me, mine->size, &vk, &mine->ptr, &mine->fd, &vkWhy);  // zeroed inside
    if (vk == nullptr) mine->on = 0, why = "allocating on VRAMShare's direct lane failed";
  } else if (mine->on) {
    mine->size = vsI8Size(n, (size_t)mine->cap);
    // One reference per rank in this process that maps it through the handle (and releases it there).
    int local = 0;
    for (int r = 0; r < n; r++)
      if (r != me && comm->peerInfo[r].hostHash == mine->hostHash && comm->peerInfo[r].pidHash == mine->pidHash) local++;
    NCCLCHECK(ncclP2pAllocateShareableBuffer(mine->size, local, &mine->desc, &mine->ptr, (me + 1) % n, comm->memManager,
                                             ncclMemPersist, false));
    CUDACHECK(cudaMemset(mine->ptr, 0, 4096));
    CUDACHECK(cudaDeviceSynchronize());  // zeroed before any rank can see the descriptor
  }
  // Every rank takes part: the exchange is a collective step of the setup.
  NCCLCHECK(bootstrapAllGather(comm->bootstrap, ex, sizeof(struct vsI8Exchange)));
  const bool quiet = !mine->on && vsI8Setting("NCCL_VRAMSHARE_INT8", 0) == 0;
  for (int r = 0; !why && r < n; r++) {
    if (!ex[r].on) why = "off on another rank";
    else if (ex[r].kind != mine->kind) why = "the ranks see the pairs differently (CUDA P2P on one, VRAMShare on another)";
    else if (ex[r].minBytes != mine->minBytes || ex[r].cap != mine->cap || ex[r].bits != mine->bits ||
             ex[r].rot != mine->rot || ex[r].inl != mine->inl ||
             ex[r].pull != mine->pull)
      why = "the ranks' NCCL_VRAMSHARE_INT8_* differ";
  }
  void* vkPeer = nullptr;
  if (!why && kind == 2) {  // map the other rank's buffer, then both ranks agree that both mappings work
    vkPeer = ncclVramshareOneShotVkImport(comm, vk, ex[1 - me].fd, ex[1 - me].size, &vkWhy);
    int ok[2] = {0, 0};
    ok[me] = vkPeer != nullptr;
    NCCLCHECK(bootstrapAllGather(comm->bootstrap, ok, sizeof(int)));
    if (!ok[me]) why = "this rank could not map the other's buffer";
    else if (!ok[1 - me]) why = "the other rank could not map this rank's buffer";
  } else if (n == 2 && ex[1 - me].kind == 2 && ex[1 - me].fd >= 0) {
    close(ex[1 - me].fd);  // the other rank's dma-buf (a number in this process), not used
  }
  if (why) {
    if (me == 0 && !quiet)
      INFO(NCCL_INIT, "VRAMShare fork: compressed all-reduce (NCCL_VRAMSHARE_INT8) not used: %s%s%s", why,
           vkWhy.empty() ? "" : ": ", vkWhy.c_str());
    if (vk) ncclVramshareOneShotVkFree(vk);
    else if (mine->ptr) NCCLCHECK(ncclCudaFree(mine->ptr, comm->memManager));
    free(ex);
    return ncclSuccess;
  }
  struct ncclVramshareInt8* s;
  NCCLCHECK(ncclCalloc(&s, 1));
  s->args.me = me;
  s->args.n = n;
  s->args.cap = (size_t)mine->cap;
  s->args.skip = (int)vsI8Setting("NCCL_VRAMSHARE_INT8_SKIP", 0) & 7;
  // Order 2 by default (pushes: each block a piece of every other owner's stretch, alternating): three RTX 3090s,
  // ten starts, 16 MiB: bf16 1.975 ms every start, f32 1.023 (order 0: 2.233 / 1.119; order 1 bimodal: 1.93 or 2.28,
  // 0.99 or 1.28); llama.cpp's prompts level without its token-chunk overlap, +1.9 % with it (16 blocks).
  s->args.order = (int)vsI8Setting("NCCL_VRAMSHARE_INT8_ORDER", 2);  // 0, 1, or 2
  if (s->args.order < 0 || s->args.order > 2) s->args.order = 2;
  s->args.inl = (int)mine->inl;
  s->args.pull = (int)mine->pull;
  if (s->args.skip)
    WARN("VRAMShare fork: NCCL_VRAMSHARE_INT8_SKIP=%d: a diagnostic, the compressed all-reduce's results are wrong",
         s->args.skip);
  s->args.buf[me] = (char*)mine->ptr;
  s->kind = (int)kind;
  s->vk = vk;
  for (int r = 0; kind == 2 && r < n; r++)
    if (r != me) s->args.buf[r] = (char*)vkPeer;  // freed with vk, not through peerPtr
  for (int r = 0; kind == 1 && r < n; r++) {
    if (r == me) continue;
    struct vsI8Exchange* pe = ex + r;
    void* p = nullptr;
    s->samePid[r] = pe->hostHash == mine->hostHash && pe->pidHash == mine->pidHash;
    if (s->samePid[r]) {
      if (ncclCuMemEnable()) {
        NCCLCHECK(ncclCuMemAllocAddr(&p, &pe->desc.memHandle, pe->size));
        CUCHECK(cuMemRelease(pe->desc.memHandle));
      } else {
        cudaError_t err = cudaDeviceEnablePeerAccess(comm->peerInfo[r].cudaDev, 0);
        if (err == cudaErrorPeerAccessAlreadyEnabled) {
          (void)cudaGetLastError();
        } else if (err != cudaSuccess) {
          WARN("VRAMShare fork: compressed all-reduce: peer access failed: %s", cudaGetErrorString(err));
          return ncclUnhandledCudaError;
        }
        p = pe->ptr;
      }
    } else {
      NCCLCHECK(ncclP2pImportShareableBuffer(comm, r, pe->size, &pe->desc, &p, pe->ptr, ncclMemPersist));
    }
    s->args.buf[r] = (char*)p;
    s->peerPtr[r] = (char*)p;
  }
  s->minBytes = (size_t)mine->minBytes;
  s->bits = (int)mine->bits;
  s->rot = (int)mine->rot;
  int sms = 0;
  CUDACHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, comm->cudaDev));
  // Measured on RTX 3090s: reading 16 blocks (64: 30 % slower at 16 MiB); pushing over CUDA P2P 32 (two ranks: 8 %
  // faster than 64 at 16 MiB; three: llama.cpp's prompts +5.0 % at 8 bits and +4.2 % at 6 bits against 64, with order
  // 2); the direct lane was measured at 64.
  const int defBlocks = s->args.pull ? 16 : kind == 1 ? 32 : 64;
  s->nBlocks = (int)vsI8Setting("NCCL_VRAMSHARE_INT8_BLOCKS", sms < defBlocks ? sms : defBlocks);
  if (s->nBlocks > sms) s->nBlocks = sms;  // every block resident (the kernel waits across ranks)
  if (s->nBlocks < 1) s->nBlocks = 1;
  comm->vramshareInt8 = s;
  free(ex);
  if (me == 0)
    INFO(NCCL_INIT | NCCL_TUNING,
         "VRAMShare fork: compressed all-reduce over %s (%d-bit values + a scale per 32%s%s) for Sum of f32/bf16/f16 "
         "from %zu bytes, up to %zu values, %d blocks (lossy; NCCL_VRAMSHARE_INT8=0: off)",
         kind == 2 ? "VRAMShare's direct lane" : "CUDA P2P", s->bits, s->rot ? ", rotated" : "",
         s->args.pull ? ", read across the link" : "", s->minBytes, s->args.cap, s->nBlocks);
  return ncclSuccess;
}

ncclResult_t ncclVramshareInt8Free(struct ncclComm* comm) {
  struct ncclVramshareInt8* s = comm->vramshareInt8;
  if (s == nullptr) return ncclSuccess;
  comm->vramshareInt8 = nullptr;
  int dev = -1;
  CUDACHECK(cudaGetDevice(&dev));
  if (dev != comm->cudaDev) CUDACHECK(cudaSetDevice(comm->cudaDev));
  CUDACHECK(cudaDeviceSynchronize());  // the kernels run on the callers' streams
  if (s->kind == 2) {
    ncclVramshareOneShotVkFree(s->vk);  // the other rank's mapping, then this rank's buffer
    if (dev != comm->cudaDev) CUDACHECK(cudaSetDevice(dev));
    free(s);
    return ncclSuccess;
  }
  for (int r = 0; r < s->args.n; r++) {
    if (r == s->args.me || s->peerPtr[r] == nullptr) continue;
    if (ncclCuMemEnable()) {
      if (s->samePid[r]) NCCLCHECK(ncclCuMemFreeAddr(s->peerPtr[r], comm->memManager));
      else NCCLCHECK(ncclCudaFree(s->peerPtr[r], comm->memManager));
    } else if (!s->samePid[r]) {
      CUDACHECK(cudaIpcCloseMemHandle(s->peerPtr[r]));
    }
  }
  NCCLCHECK(ncclCudaFree(s->args.buf[s->args.me], comm->memManager));
  if (dev != comm->cudaDev) CUDACHECK(cudaSetDevice(dev));
  free(s);
  return ncclSuccess;
}

bool ncclVramshareInt8Qualifies(struct ncclComm* comm, size_t count, ncclDataType_t datatype, ncclRedOp_t op) {
  struct ncclVramshareInt8* s = comm ? comm->vramshareInt8 : nullptr;
  if (s == nullptr || op != ncclSum) return false;
  if (datatype != ncclFloat32 && datatype != ncclBfloat16 && datatype != ncclFloat16) return false;
  return count * ncclTypeSize(datatype) >= s->minBytes && (count + 1023) / 1024 * 1024 <= s->args.cap;
}

ncclResult_t ncclVramshareInt8Try(struct ncclComm* comm, struct ncclInfo* info, int* done) {
  *done = 0;
  struct ncclVramshareInt8* s = comm->vramshareInt8;
  if (s == nullptr || info->coll != ncclFuncAllReduce || info->op != ncclSum) return ncclSuccess;
  const int ty = info->datatype == ncclFloat32 ? 0 : info->datatype == ncclBfloat16 ? 1 : info->datatype == ncclFloat16 ? 2 : -1;
  if (ty < 0) return ncclSuccess;
  const size_t bytes = info->count * ncclTypeSize(info->datatype);
  // Every rank decides alike: count, type and operation are the same on every rank.
  if (bytes < s->minBytes || (info->count + 1023) / 1024 * 1024 > s->args.cap) return ncclSuccess;
  // (No test of the buffers' alignment here: it is each rank's own, and ranks that decided differently would hang; the
  // kernel handles any element-aligned buffer.)
  struct vsInt8Args a = s->args;
  const long long nu = (long long)((info->count + 1023) / 1024);  // the last unit may be partial
  for (int r = 0; r <= a.n; r++) a.ownb[r] = nu * r / a.n;
  int dev = -1;
  CUDACHECK(cudaGetDevice(&dev));
  if (dev != comm->cudaDev) CUDACHECK(cudaSetDevice(comm->cudaDev));
  int capturing = 0;
  NCCLCHECK(ncclVramshareOrderBegin(comm, info->stream, &capturing));  // misc/vramshare_oneshot.cc
  cudaError_t err = ncclVramshareInt8Launch(info->recvbuff, info->sendbuff, info->count, ty, s->bits, s->rot, &a, s->nBlocks,
                                            info->stream);
  if (err == cudaSuccess) NCCLCHECK(ncclVramshareOrderEnd(comm, info->stream, capturing));
  if (dev != comm->cudaDev) CUDACHECK(cudaSetDevice(dev));
  if (err != cudaSuccess) {
    WARN("VRAMShare fork: compressed all-reduce launch failed: %s", cudaGetErrorString(err));
    return ncclUnhandledCudaError;
  }
  *done = 1;
  return ncclSuccess;
}
