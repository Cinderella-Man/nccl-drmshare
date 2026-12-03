/*************************************************************************
 * VRAMShare fork: the one-shot all-reduce for two ranks over CUDA P2P, host side (the kernel and its buffer layout:
 * device/vramshare_oneshot.cu).
 *
 * For a two-rank communicator where every GPU is sm_86, on one node, over CUDA P2P on a PCIe path, with VRAMShare's
 * transport off (the test of the LL128 rule, tuning/cost_model.cc), each rank allocates one buffer with NCCL's
 * shareable allocator, the ranks exchange the descriptors over the bootstrap and each maps the other's buffer (in one
 * process through the allocation handle, across processes through NCCL's import), as the P2P transport does for its
 * own buffers. Sum all-reduces of f32, bf16 and f16 between NCCL_VRAMSHARE_ONESHOT_MIN and _MAX bytes (default 12 KiB
 * to 1 MiB where the communicator reads, the read shape from 128 KiB; to 512 KiB where it writes) then launch the
 * one-shot kernel on the caller's stream right away, inside a group too (the kernel waits on the GPU, never on the
 * host), and never reach NCCL's planner. NCCL_VRAMSHARE_ONESHOT=0 turns it off. Every rank must use the same settings;
 * the setup compares them and leaves the path off on both ranks if they differ.
 *
 * Freed at communicator destruction (ncclVramshareOneShotFree, from commFree), as the P2P transport frees its buffers.
 *************************************************************************/

#include "comm.h"
#include "info.h"
#include "bootstrap.h"
#include "p2p.h"
#include "alloc.h"
#include "graph.h"
#include "transport.h"
#include "vramshare_oneshot.h"
#include <stdlib.h>
#include <string.h>

static long vsOneShotSetting(const char* name, long def) {
  const char* e = getenv(name);
  return e && *e ? strtol(e, nullptr, 0) : def;
}

struct vsOneShotExchange {
  ncclIpcDesc desc;
  void* ptr;
  size_t size;
  uint64_t hostHash, pidHash;
  long on, minBytes, maxBytes, blocks, maxBlocks, nThreads, reads, readMin;
};

// Blocks by size and shape, measured on two RTX 3090s: push 1 block to 24 KiB, 2 to 48 KiB, 4 to 768 KiB, 8 above;
// read 4 blocks to 384 KiB, 8 above. Both ranks compute the same.
static int vsOneShotBlocks(size_t bytes, int shape, int fixed, int maxBlocks) {
  int nb = fixed ? fixed
           : shape ? (bytes <= 393216 ? 4 : 8)
                   : (bytes <= 24576 ? 1 : bytes <= 49152 ? 2 : bytes <= 786432 ? 4 : 8);
  return nb > maxBlocks ? maxBlocks : nb;
}

// The order of the one-shot's kernels across user streams (vramshare_oneshot.h). Found 2026-12-03 with streamtest on two
// RTX 3090s: called on two streams that do not wait on each other, two one-shot calls ran at once on one card (they
// share its staging and call counters): 35,676 wrong elements in 3,000 calls, or a hang.
ncclResult_t ncclVramshareOrderBegin(struct ncclComm* comm, cudaStream_t s, int* capturing) {
  cudaStreamCaptureStatus cs = cudaStreamCaptureStatusNone;
  CUDACHECK(cudaStreamIsCapturing(s, &cs));
  *capturing = cs != cudaStreamCaptureStatusNone;
  if (comm->vramshareOrderEvent == nullptr) return ncclSuccess;
  if (*capturing) {
    CUDACHECK(cudaStreamWaitEvent(s, comm->vramshareOrderEvent, cudaEventWaitExternal));
  } else if (comm->vramshareOrderGraphs || comm->vramshareOrderLast == 2 ||
             (comm->vramshareOrderLast == 1 && comm->vramshareOrderStream != s)) {
    CUDACHECK(cudaStreamWaitEvent(s, comm->vramshareOrderEvent, 0));
  }
  return ncclSuccess;
}

ncclResult_t ncclVramshareOrderEnd(struct ncclComm* comm, cudaStream_t s, int capturing) {
  if (comm->vramshareOrderEvent == nullptr) return ncclSuccess;
  if (capturing) {
    CUDACHECK(cudaEventRecordWithFlags(comm->vramshareOrderEvent, s, cudaEventRecordExternal));
    comm->vramshareOrderLast = 2;
    comm->vramshareOrderGraphs = 1;
  } else {
    CUDACHECK(cudaEventRecord(comm->vramshareOrderEvent, s));
    comm->vramshareOrderLast = 1;
    comm->vramshareOrderStream = s;
  }
  return ncclSuccess;
}

ncclResult_t ncclVramshareOneShotSetup(struct ncclComm* comm) {
  comm->vramshareOneShot = nullptr;
  comm->vramshareOrderEvent = nullptr;
  comm->vramshareOrderStream = nullptr;
  comm->vramshareOrderLast = 0;
  comm->vramshareOrderGraphs = 0;
  if (comm->nRanks != 2) return ncclSuccess;
  int other = 1 - comm->rank;
  struct vsOneShotExchange ex[2];
  memset(ex, 0, sizeof(ex));
  struct vsOneShotExchange* me = ex + comm->rank;
  me->on = vsOneShotSetting("NCCL_VRAMSHARE_ONESHOT", 1) != 0 &&
           vsOneShotSetting("NCCL_P2P_USE_CUDA_MEMCPY", 0) == 0 && ncclVramshareP2pPcieOk(comm);
  me->minBytes = vsOneShotSetting("NCCL_VRAMSHARE_ONESHOT_MIN", 12288);
  // Where the communicator reads (P2P reads, graph/paths.cc; asked from the topology, as p2pGetInfo does: NCCL connects
  // its transports at the first call, after this setup) calls from NCCL_VRAMSHARE_ONESHOT_READ_MIN take the read
  // shape, and the range goes further; where it writes, push to 512 KiB (measured on two RTX 3090s).
  long readEnv = vsOneShotSetting("NCCL_P2P_READ_ENABLE", -2);
  int reads = readEnv != -2 ? readEnv != 0 : ncclTopoVramshareP2pRead(comm, 0, 1);
  me->reads = reads && vsOneShotSetting("NCCL_VRAMSHARE_ONESHOT_READ", 1) != 0;
  me->readMin = vsOneShotSetting("NCCL_VRAMSHARE_ONESHOT_READ_MIN", 131072);
  me->maxBytes = vsOneShotSetting("NCCL_VRAMSHARE_ONESHOT_MAX", me->reads ? 1048576 : reads ? 196608 : 524288);
  me->blocks = vsOneShotSetting("NCCL_VRAMSHARE_ONESHOT_BLOCKS", 0);
  me->maxBlocks = 8;
  if (me->blocks > me->maxBlocks) me->maxBlocks = me->blocks > 64 ? 64 : me->blocks;
  me->nThreads = vsOneShotSetting("NCCL_VRAMSHARE_ONESHOT_NTHREADS", 512);
  if (me->maxBytes < me->minBytes || me->maxBytes <= 0 || me->nThreads < 32 || me->nThreads > 512 ||
      me->nThreads % 32)
    me->on = 0;
  me->hostHash = comm->peerInfo[comm->rank].hostHash;
  me->pidHash = comm->peerInfo[comm->rank].pidHash;
  // A block's region holds the largest slice it can get: the most bytes over the blocks of any size in the range.
  size_t region = 0;
  for (size_t s = 4096;; s += 4096) {
    size_t b = s < (size_t)me->maxBytes ? s : (size_t)me->maxBytes;
    int shape = me->reads && b >= (size_t)me->readMin;
    size_t slice = (b + vsOneShotBlocks(b, shape, me->blocks, me->maxBlocks) - 1) /
                   vsOneShotBlocks(b, shape, me->blocks, me->maxBlocks) + 16;
    if (slice > region) region = slice;
    if (b == (size_t)me->maxBytes) break;
  }
  region = (region + 4095) / 4096 * 4096;
  if (me->on) {
    me->size = 4096 + (size_t)me->maxBlocks * 2 * region;
    NCCLCHECK(ncclP2pAllocateShareableBuffer(me->size, 1, &me->desc, &me->ptr, other, comm->memManager,
                                             ncclMemPersist, false));
    CUDACHECK(cudaMemset(me->ptr, 0, 4096));
    CUDACHECK(cudaDeviceSynchronize());  // zeroed before the other rank can see the descriptor
  }
  // Both ranks always take part: the exchange is a collective step of the setup.
  NCCLCHECK(bootstrapAllGather(comm->bootstrap, ex, sizeof(struct vsOneShotExchange)));
  struct vsOneShotExchange* pe = ex + other;
  const char* why = nullptr;
  if (!me->on) why = "off on this rank";
  else if (!pe->on) why = "off on the other rank";
  else if (pe->minBytes != me->minBytes || pe->maxBytes != me->maxBytes || pe->blocks != me->blocks ||
           pe->maxBlocks != me->maxBlocks || pe->nThreads != me->nThreads || pe->reads != me->reads ||
           pe->readMin != me->readMin)
    why = "the ranks' NCCL_VRAMSHARE_ONESHOT_* settings differ";
  if (why) {
    if (me->on && comm->rank == 0) INFO(NCCL_INIT, "VRAMShare fork: one-shot all-reduce not used: %s", why);
    if (me->on && me->ptr) NCCLCHECK(ncclCudaFree(me->ptr, comm->memManager));
    return ncclSuccess;
  }
  void* peerPtr = nullptr;
  int samePid = pe->hostHash == me->hostHash && pe->pidHash == me->pidHash;
  if (samePid) {
    if (ncclCuMemEnable()) {
      NCCLCHECK(ncclCuMemAllocAddr(&peerPtr, &pe->desc.memHandle, pe->size));
      CUCHECK(cuMemRelease(pe->desc.memHandle));
    } else {
      cudaError_t peerErr = cudaDeviceEnablePeerAccess(comm->peerInfo[other].cudaDev, 0);
      if (peerErr == cudaErrorPeerAccessAlreadyEnabled) {
        (void)cudaGetLastError();
      } else if (peerErr != cudaSuccess) {
        WARN("VRAMShare fork: one-shot all-reduce: peer access failed: %s", cudaGetErrorString(peerErr));
        return ncclUnhandledCudaError;
      }
      peerPtr = pe->ptr;
    }
  } else {
    NCCLCHECK(ncclP2pImportShareableBuffer(comm, other, pe->size, &pe->desc, &peerPtr, pe->ptr, ncclMemPersist));
  }
  struct ncclVramshareOneShot* os;
  NCCLCHECK(ncclCalloc(&os, 1));
  os->mine = (char*)me->ptr;
  os->peer = (char*)peerPtr;
  os->region = region;
  os->minBytes = me->minBytes;
  os->maxBytes = me->maxBytes;
  os->maxBlocks = me->maxBlocks;
  os->blocks = me->blocks;
  os->nThreads = me->nThreads;
  os->reads = me->reads;
  os->readMin = me->readMin;
  os->samePid = samePid;
  comm->vramshareOneShot = os;
  CUDACHECK(cudaEventCreateWithFlags(&comm->vramshareOrderEvent, cudaEventDisableTiming));  // at setup, never in a capture
  if (comm->rank == 0)
    INFO(NCCL_INIT | NCCL_TUNING, "VRAMShare fork: one-shot all-reduce over CUDA P2P from %zu to %zu bytes, %s (%s, %d "
         "threads, %zu KiB per block region; NCCL_VRAMSHARE_ONESHOT=0: off)", os->minBytes, os->maxBytes,
         os->reads ? "reading from NCCL_VRAMSHARE_ONESHOT_READ_MIN" : "pushing", os->blocks ? "fixed blocks" : "blocks by size",
         os->nThreads, region / 1024);
  return ncclSuccess;
}

ncclResult_t ncclVramshareOneShotFree(struct ncclComm* comm) {
  struct ncclVramshareOneShot* os = comm->vramshareOneShot;
  if (os == nullptr) return ncclSuccess;  // the order event exists only beside the one-shot
  comm->vramshareOneShot = nullptr;
  int dev = -1;
  CUDACHECK(cudaGetDevice(&dev));
  if (dev != comm->cudaDev) CUDACHECK(cudaSetDevice(comm->cudaDev));
  // The kernels run on the callers' streams, not NCCL's: wait for everything on this card before the buffers go.
  CUDACHECK(cudaDeviceSynchronize());
  if (ncclCuMemEnable()) {
    if (os->samePid) NCCLCHECK(ncclCuMemFreeAddr(os->peer, comm->memManager));
    else NCCLCHECK(ncclCudaFree(os->peer, comm->memManager));
  } else if (!os->samePid) {
    CUDACHECK(cudaIpcCloseMemHandle(os->peer));
  }
  NCCLCHECK(ncclCudaFree(os->mine, comm->memManager));
  if (comm->vramshareOrderEvent) CUDACHECK(cudaEventDestroy(comm->vramshareOrderEvent));
  comm->vramshareOrderEvent = nullptr;
  if (dev != comm->cudaDev) CUDACHECK(cudaSetDevice(dev));
  free(os);
  return ncclSuccess;
}

ncclResult_t ncclVramshareOneShotTry(struct ncclComm* comm, struct ncclInfo* info, int* done) {
  *done = 0;
  struct ncclVramshareOneShot* os = comm->vramshareOneShot;
  if (os == nullptr || info->coll != ncclFuncAllReduce || info->op != ncclSum) return ncclSuccess;
  int ty = info->datatype == ncclFloat32 ? 0 : info->datatype == ncclBfloat16 ? 1 : info->datatype == ncclFloat16 ? 2 : -1;
  if (ty < 0) return ncclSuccess;
  size_t bytes = info->count * ncclTypeSize(info->datatype);
  if (bytes < os->minBytes || bytes > os->maxBytes) return ncclSuccess;
  int shape = os->reads && bytes >= os->readMin;
  int nb = vsOneShotBlocks(bytes, shape, os->blocks, os->maxBlocks);
  int dev = -1;
  CUDACHECK(cudaGetDevice(&dev));
  if (dev != comm->cudaDev) CUDACHECK(cudaSetDevice(comm->cudaDev));
  int capturing = 0;
  NCCLCHECK(ncclVramshareOrderBegin(comm, info->stream, &capturing));
  cudaError_t err = ncclVramshareOneShotLaunch(info->recvbuff, info->sendbuff, info->count, ty, shape, os->mine,
                                               os->peer, os->region, nb, os->nThreads, info->stream);
  if (err == cudaSuccess) NCCLCHECK(ncclVramshareOrderEnd(comm, info->stream, capturing));
  if (dev != comm->cudaDev) CUDACHECK(cudaSetDevice(dev));
  if (err != cudaSuccess) {
    WARN("VRAMShare fork: one-shot all-reduce launch failed: %s", cudaGetErrorString(err));
    return ncclUnhandledCudaError;
  }
  *done = 1;
  return ncclSuccess;
}
