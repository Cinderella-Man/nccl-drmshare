/*************************************************************************
 * VRAMShare fork: the one-shot all-reduce for two ranks, host side (the kernel and its buffer layout:
 * device/vramshare_oneshot.cu).
 *
 * Over CUDA P2P (kind 1): for a two-rank communicator where every GPU is sm_86, on one node, over CUDA P2P on a PCIe
 * path, with VRAMShare's transport off (the test of the LL128 rule, tuning/cost_model.cc), each rank allocates one
 * buffer with NCCL's shareable allocator, the ranks exchange the descriptors over the bootstrap and each maps the
 * other's buffer (in one process through the allocation handle, across processes through NCCL's import), as the P2P
 * transport does for its own buffers. Sum all-reduces of f32, bf16 and f16 between NCCL_VRAMSHARE_ONESHOT_MIN and _MAX
 * bytes (default 12 KiB to 1 MiB where the communicator reads, the read shape from 128 KiB; to 512 KiB where it
 * writes) then launch the one-shot kernel on the caller's stream right away, inside a group too (the kernel waits on
 * the GPU, never on the host), and never reach NCCL's planner. NCCL_VRAMSHARE_ONESHOT=0 turns it off.
 *
 * Over VRAMShare's direct lane (kind 2): for a two-rank communicator whose two cards talk through VRAMShare's direct
 * transport (no CUDA P2P between them, such as a Tesla V100 and an RTX 3090 on NVIDIA's closed driver; with
 * NCCL_VRAMSHARE_SPLIT_BYTES that is the small lane's companion, which takes the calls below the cut), each rank's
 * buffer is video memory shared through VRAMShare (transport/vramshare.cc: a dma-buf, imported by the other card's
 * CUDA as direct mode imports NCCL's receive buffers). The push shape only, from NCCL_VRAMSHARE_ONESHOT_DIRECT_MIN to
 * _MAX bytes (default 8 KiB to 1 MiB), 1 block to 64 KiB, 2 to 128 KiB, 4 to 512 KiB, 8 above. Measured on a Tesla
 * V100 + RTX 3090 (PCIe 3.0 x4 each, closed 580): 20 KiB 17.3 against NCCL's 23.4 us (-26 %), 12-64 KiB -18 to -30 %,
 * 1 MiB -3 to -5 %, results equal to NCCL's bit for bit; below 8 KiB NCCL's LL is faster.
 * NCCL_VRAMSHARE_ONESHOT_DIRECT=0 turns it off (NCCL_VRAMSHARE_ONESHOT=0 turns off both).
 *
 * Two or more ranks (v4): over CUDA P2P where the fork allows LL128 on PCIe (ncclVramshareLl128Pcie: every GPU sm_86,
 * an AMD host by default, every pair over CUDA P2P, VRAMShare's transport off), each rank allocates one buffer, every
 * other rank maps it, and sum all-reduces of f32, bf16 and f16 whose bytes are a multiple of 8, from
 * NCCL_VRAMSHARE_ONESHOTN_MIN to _MAX bytes (default 8 B to 384 KiB, 192 KiB for a pair that reads), take the LL128
 * one-shot (device file) before the two-rank one-shot below; three or more ranks switch to its two-step shape from
 * NCCL_VRAMSHARE_ONESHOTN_TWO_MIN (12 KiB).
 * Over VRAMShare's direct lane too (every pair direct, AMD host, sm_86 by default): one buffer per pair, shared as a
 * dma-buf through VRAMShare as the two-rank one-shot's kind 2 does.
 * Measured standalone on three RTX 3090s (Ryzen 9 5900X, X570, one card behind the chipset): 4-8 KiB 32-39 % faster
 * than NCCL's ring (one step), 16-48 KiB 31-38 % and 128 KiB 16 % (two steps); two cards 12-35 % at 4-128 KiB against
 * release .3. Three ranks by default; NCCL_VRAMSHARE_ONESHOTN=2 allows up to 8 (not measured), 0 turns it off.
 *
 * Every rank must use the same settings; the setup compares them and leaves the path off on every rank if they
 * differ. Freed at communicator destruction (ncclVramshareOneShotFree, from commFree), as the transports free theirs.
 *************************************************************************/

#include "comm.h"
#include "info.h"
#include "bootstrap.h"
#include "p2p.h"
#include "alloc.h"
#include "graph.h"
#include "transport.h"
#include "vramshare_oneshot.h"
#include "../tuning/cost_model.h"
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <string>
#include <vector>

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
  long kind;  // 1 CUDA P2P, 2 VRAMShare's direct lane, 0 neither
  int fd;     // kind 2: this rank's buffer as a dma-buf, its number in the other rank's process (-1: none)
};

// Blocks by size, shape and kind. CUDA P2P, measured on two RTX 3090s: push 1 block to 24 KiB, 2 to 48 KiB, 4 to
// 768 KiB, 8 above; read 4 blocks to 384 KiB, 8 above. VRAMShare's direct lane, measured on a Tesla V100 + RTX 3090
// (PCIe 3.0 x4): push 1 block to 64 KiB, 2 to 128 KiB, 4 to 512 KiB, 8 above. Both ranks compute the same.
static int vsOneShotBlocks(size_t bytes, int shape, int fixed, int maxBlocks, int kind) {
  int nb = fixed ? fixed
           : kind == 2 ? (bytes <= 65536 ? 1 : bytes <= 131072 ? 2 : bytes <= 524288 ? 4 : 8)
           : shape ? (bytes <= 393216 ? 4 : 8)
                   : (bytes <= 24576 ? 1 : bytes <= 49152 ? 2 : bytes <= 786432 ? 4 : 8);
  return nb > maxBlocks ? maxBlocks : nb;
}

// The LL128 one-shot: blocks by size and shape (256 threads), measured on three RTX 3090s; every rank computes the same.
static int vsOneShotNBlocks(size_t bytes, int shape, int fixed, int maxBlocks) {
  int nb = fixed ? fixed : shape ? 8 : bytes <= 4096 ? 1 : bytes <= 12288 ? 2 : bytes <= 24576 ? 4 : 8;
  return nb > maxBlocks ? maxBlocks : nb;
}

struct vsOneShotNExchange {
  ncclIpcDesc desc;
  void* ptr;
  size_t size;
  uint64_t hostHash, pidHash;
  long on, minBytes, maxBytes, blocks, maxBlocks, nThreads, twoMin;
  long kind;                        // 1 CUDA P2P, 2 VRAMShare's direct lane
  int fdFor[VS_ONESHOT_MAXRANKS];   // kind 2: this rank's buffer for rank q as a dma-buf, its number in q's process
};

static ncclResult_t vsOneShotSetupN(struct ncclComm* comm) {
  const int n = comm->nRanks, rank = comm->rank;
  std::vector<struct vsOneShotNExchange> ex(n);
  memset(ex.data(), 0, n * sizeof(struct vsOneShotNExchange));
  struct vsOneShotNExchange* me = &ex[rank];
  const long setting = vsOneShotSetting("NCCL_VRAMSHARE_ONESHOTN", 1);
  const char* off = nullptr;
  if (vsOneShotSetting("NCCL_VRAMSHARE_ONESHOT", 1) == 0 || setting == 0) off = "turned off";
  else if (n > (setting >= 2 ? VS_ONESHOT_MAXRANKS : 3))
    off = setting >= 2 ? "more than 8 ranks" : "more than three ranks (measured on three; NCCL_VRAMSHARE_ONESHOTN=2 allows up to 8)";
  else if (vsOneShotSetting("NCCL_P2P_USE_CUDA_MEMCPY", 0) != 0) off = "NCCL_P2P_USE_CUDA_MEMCPY is set";
  // Kind 1: CUDA P2P where the fork allows LL128 over PCIe. Kind 2: VRAMShare's direct lane on every pair (its mapping
  // carries the same PCIe writes; lines arrive whole on AMD hosts with sm_86 cards, checked on three RTX 3090s on an X570 board).
  for (int q = 0; q < VS_ONESHOT_MAXRANKS; q++) me->fdFor[q] = -1;
  if (off == nullptr) {
    if (ncclVramshareLl128Pcie(comm)) {
      me->kind = 1;
    } else if (ncclVramshareCommDirect(comm)) {
      const char* dwhy = nullptr;
      for (int q = 0; q < n && dwhy == nullptr; q++)
        if (q != rank) ncclVramshareDirectPair(comm, q, &dwhy);
      if (dwhy) off = dwhy;
      else if (setting < 2 && (comm->cpuVendor != NCCL_TOPO_CPU_VENDOR_AMD || comm->minCompCap != 86 || comm->maxCompCap != 86))
        off = "VRAMShare's direct lane: lines are known to arrive whole only on AMD hosts with sm_86 cards "
              "(NCCL_VRAMSHARE_ONESHOTN=2 allows it)";
      else me->kind = 2;
    } else {
      off = "LL128 over PCIe is not allowed here and the communicator is not on VRAMShare's direct lane";
    }
  }
  me->on = off == nullptr;
  me->minBytes = vsOneShotSetting("NCCL_VRAMSHARE_ONESHOTN_MIN", 8);
  // The upper limit, measured on three RTX 3090s (tune-v4, 2026-12-03): 384 KiB (three cards -3 to -16 % at 160-384 KiB
  // over CUDA P2P, -14 to -43 % on VRAMShare's direct lane; pairs that write and the direct lane's pairs -4 to -14 %),
  // but 192 KiB for a pair that reads over CUDA P2P (release .3's read one-shot is faster from 384 KiB).
  long defMax = 393216;
  if (n == 2 && me->kind == 1) {  // reads decided as the two-rank one-shot decides them
    const long readEnv = vsOneShotSetting("NCCL_P2P_READ_ENABLE", -2);
    if (readEnv != -2 ? readEnv != 0 : ncclTopoVramshareP2pRead(comm, 0, 1)) defMax = 196608;
  }
  me->maxBytes = vsOneShotSetting("NCCL_VRAMSHARE_ONESHOTN_MAX", defMax);
  me->twoMin = n >= 3 ? vsOneShotSetting("NCCL_VRAMSHARE_ONESHOTN_TWO_MIN", 12288) : 0;
  me->blocks = vsOneShotSetting("NCCL_VRAMSHARE_ONESHOTN_BLOCKS", 0);
  me->maxBlocks = 8;
  if (me->blocks > me->maxBlocks) me->maxBlocks = me->blocks > 64 ? 64 : me->blocks;
  me->nThreads = vsOneShotSetting("NCCL_VRAMSHARE_ONESHOTN_NTHREADS", 256);
  if (me->on && (me->maxBytes < me->minBytes || me->maxBytes <= 0 || me->maxBytes > (16 << 20) || me->nThreads < 32 ||
                 me->nThreads > 512 || me->nThreads % 32 || me->blocks < 0 || me->twoMin < 0)) {
    me->on = 0;
    off = "NCCL_VRAMSHARE_ONESHOTN_* out of range";
  }
  me->hostHash = comm->peerInfo[rank].hostHash;
  me->pidHash = comm->peerInfo[rank].pidHash;
  // A half (one parity) holds the largest call's packed slots: blocks x 2 steps x source slots x lines per block
  // (a line: 120 data bytes in 128); srcMul: source slots per buffer (n over CUDA P2P, 1 per pair on the direct lane)
  const int srcMul = me->kind == 2 ? 1 : n;
  size_t half = 0;
  for (size_t s = 8;; s += 8) {
    size_t bytes = s < (size_t)me->maxBytes ? s : (size_t)me->maxBytes;
    size_t nl = (bytes / 8 + 14) / 15;
    int shape = me->twoMin > 0 && bytes >= (size_t)me->twoMin;
    int nb = vsOneShotNBlocks(bytes, shape, (int)me->blocks, (int)me->maxBlocks);
    size_t per = shape ? ((nl + n - 1) / n + nb - 1) / nb : (nl + nb - 1) / nb;
    size_t need = (size_t)nb * 2 * srcMul * per * 128;
    if (need > half) half = need;
    if (bytes == (size_t)me->maxBytes) break;
  }
  half = (half + 4095) / 4096 * 4096;
  std::vector<struct ncclVramshareOneShotVk*> vks(n, nullptr);
  std::vector<char*> mineq(n, nullptr);
  std::string vkWhy;
  if (me->on && me->kind == 2) {
    me->size = 4096 + 2 * half;  // one buffer per pair: two halves
    for (int q = 0; q < n && me->on; q++) {
      if (q == rank) continue;
      void* m = nullptr;
      ncclVramshareOneShotVkAlloc(comm, q, me->size, &vks[q], &m, &me->fdFor[q], &vkWhy);  // zeroed
      mineq[q] = (char*)m;
      if (vks[q] == nullptr) {
        me->on = 0;
        off = "allocating a buffer through VRAMShare failed";
      }
    }
  } else if (me->on) {
    me->size = 4096 + 2 * half;  // one buffer per rank: two halves, slots by source inside
    // One reference per rank that may map it through the allocation handle (each releases its own)
    NCCLCHECK(ncclP2pAllocateShareableBuffer(me->size, n - 1, &me->desc, &me->ptr, (rank + 1) % n, comm->memManager,
                                             ncclMemPersist, false));
    CUDACHECK(cudaMemset(me->ptr, 0, me->size));  // every flag word zero: no stale line can carry a call's number
    CUDACHECK(cudaDeviceSynchronize());
  }
  NCCLCHECK(bootstrapAllGather(comm->bootstrap, ex.data(), sizeof(struct vsOneShotNExchange)));
  const char* why = off;
  for (int q = 0; q < n && why == nullptr; q++) {
    if (!ex[q].on) why = "off on another rank";
    else if (ex[q].kind != me->kind) why = "the ranks see the pairs differently (CUDA P2P on one, VRAMShare on another)";
    else if (ex[q].minBytes != me->minBytes || ex[q].maxBytes != me->maxBytes || ex[q].blocks != me->blocks ||
             ex[q].maxBlocks != me->maxBlocks || ex[q].nThreads != me->nThreads || ex[q].size != me->size ||
             ex[q].twoMin != me->twoMin)
      why = "the ranks' NCCL_VRAMSHARE_ONESHOTN_* settings differ";
  }
  std::vector<char*> theirs(n, nullptr);
  if (why == nullptr && me->kind == 2) {  // map every other rank's buffer for this one, then all agree that all worked
    std::vector<int> ok(n, 0);
    ok[rank] = 1;
    for (int q = 0; q < n; q++) {
      if (q == rank) continue;
      theirs[q] = (char*)ncclVramshareOneShotVkImport(comm, vks[q], ex[q].fdFor[rank], ex[q].size, &vkWhy);
      if (theirs[q] == nullptr) ok[rank] = 0;
    }
    NCCLCHECK(bootstrapAllGather(comm->bootstrap, ok.data(), sizeof(int)));
    for (int q = 0; q < n && why == nullptr; q++)
      if (!ok[q]) why = q == rank ? "this rank could not map another rank's buffer" : "another rank could not map a buffer";
  } else {
    for (int q = 0; q < n; q++)  // dma-bufs handed to this rank and not used (numbers in this process)
      if (q != rank && ex[q].kind == 2 && ex[q].fdFor[rank] >= 0) close(ex[q].fdFor[rank]);
  }
  if (why) {
    if (rank == 0 && setting != 0 && vsOneShotSetting("NCCL_VRAMSHARE_ONESHOT", 1) != 0)
      INFO(NCCL_INIT, "VRAMShare fork: one-shot all-reduce for %d ranks not used: %s%s%s", n, why,
           vkWhy.empty() ? "" : ": ", vkWhy.c_str());
    for (int q = 0; q < n; q++)
      if (vks[q]) ncclVramshareOneShotVkFree(vks[q]);
    if (me->on && me->kind == 1 && me->ptr) {
      if (ncclCuMemEnable())
        for (int r = 0; r < n - 1; r++) CUCHECK(cuMemRelease(me->desc.memHandle));
      NCCLCHECK(ncclCudaFree(me->ptr, comm->memManager));
    }
    return ncclSuccess;
  }
  struct ncclVramshareOneShot* os;
  NCCLCHECK(ncclCalloc(&os, 1));
  os->nRanks = n;
  os->nargs.rank = rank;
  os->nargs.nRanks = n;
  os->nargs.half = half;
  os->nargs.srcMul = srcMul;
  if (me->kind == 2) {
    for (int q = 0; q < n; q++) {
      if (q == rank) continue;
      os->vks[q] = vks[q];
      os->nargs.dst[q] = theirs[q] + 4096;
      os->nargs.src[q] = mineq[q] + 4096;
      if (os->nargs.cnt == nullptr) os->nargs.cnt = (unsigned long long*)(mineq[q] + 512);
    }
  }
  if (me->kind == 1) {
    os->nargs.cnt = (unsigned long long*)((char*)me->ptr + 512);
    os->mine = (char*)me->ptr;
    for (int q = 0; q < n; q++) {
      if (q == rank) continue;
      struct vsOneShotNExchange* pe = &ex[q];
      void* peerPtr = nullptr;
      const int samePid = pe->hostHash == me->hostHash && pe->pidHash == me->pidHash;
      if (samePid) {
        if (ncclCuMemEnable()) {
          NCCLCHECK(ncclCuMemAllocAddr(&peerPtr, &pe->desc.memHandle, pe->size));
          CUCHECK(cuMemRelease(pe->desc.memHandle));
        } else {
          cudaError_t peerErr = cudaDeviceEnablePeerAccess(comm->peerInfo[q].cudaDev, 0);
          if (peerErr == cudaErrorPeerAccessAlreadyEnabled) {
            (void)cudaGetLastError();
          } else if (peerErr != cudaSuccess) {
            WARN("VRAMShare fork: one-shot all-reduce: peer access failed: %s", cudaGetErrorString(peerErr));
            return ncclUnhandledCudaError;
          }
          peerPtr = pe->ptr;
        }
        os->samePidMask |= 1u << q;
      } else {
        NCCLCHECK(ncclP2pImportShareableBuffer(comm, q, pe->size, &pe->desc, &peerPtr, pe->ptr, ncclMemPersist));
      }
      os->peers[q] = (char*)peerPtr;
      os->nargs.dst[q] = (char*)peerPtr + 4096;  // the slot inside: rank's, by the call's size (device file)
      os->nargs.src[q] = os->mine + 4096;
    }
  }
  os->region = half;
  os->minBytes = me->minBytes;
  os->maxBytes = me->maxBytes;
  os->maxBlocks = (int)me->maxBlocks;
  os->blocks = (int)me->blocks;
  os->nThreads = (int)me->nThreads;
  os->twoMin = me->twoMin;
  os->kind = (int)me->kind;
  comm->vramshareOneShotN = os;
  if (rank == 0)
    INFO(NCCL_INIT | NCCL_TUNING, "VRAMShare fork: one-shot all-reduce for %d ranks over %s from %zu to %zu bytes, "
         "LL128 lines, %s (%s, %d threads, %zu KiB per parity; NCCL_VRAMSHARE_ONESHOTN=0: off)", n,
         os->kind == 2 ? "VRAMShare's direct mapping" : "CUDA P2P", os->minBytes,
         os->maxBytes, os->twoMin ? "two steps from NCCL_VRAMSHARE_ONESHOTN_TWO_MIN" : "one step",
         os->blocks ? "fixed blocks" : "blocks by size", os->nThreads, half / 1024);
  return ncclSuccess;
}

// The order of the fork's own kernels across user streams (vramshare_oneshot.h). Found 2026-12-03 with streamtest on
// two RTX 3090s: release .3's two-rank one-shot, called on two streams that do not wait on each other, ran two calls at
// once on one card (they share its staging and call counters): 35,676 wrong elements in 3,000 calls, or a hang.
// A captured call waits through an external event node, so each replay waits for the launch recorded last when it
// runs (a live one or another replay's), on whatever stream the graph is launched. Once a call was captured, every
// live launch waits too: replays are invisible here and may have run on any stream since.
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
  comm->vramshareOneShotN = nullptr;
  comm->vramshareOrderLast = 0;
  comm->vramshareOrderGraphs = 0;
  comm->vramshareOrderStream = nullptr;
  comm->vramshareOrderEvent = nullptr;
  if (comm->nRanks >= 2)  // made here, at setup, never during a capture
    CUDACHECK(cudaEventCreateWithFlags(&comm->vramshareOrderEvent, cudaEventDisableTiming));
  if (comm->nRanks >= 2) NCCLCHECK(vsOneShotSetupN(comm));
  if (comm->nRanks != 2) return ncclSuccess;
  int other = 1 - comm->rank;
  struct vsOneShotExchange ex[2];
  memset(ex, 0, sizeof(ex));
  struct vsOneShotExchange* me = ex + comm->rank;
  me->fd = -1;
  const bool allowed = vsOneShotSetting("NCCL_VRAMSHARE_ONESHOT", 1) != 0;
  const bool p2p = allowed && vsOneShotSetting("NCCL_P2P_USE_CUDA_MEMCPY", 0) == 0 && ncclVramshareP2pPcieOk(comm);
  // VRAMShare's direct lane: only where CUDA P2P does not carry the pair (the kind above stays as released)
  const char* directWhy = nullptr;
  const bool direct = !p2p && allowed && vsOneShotSetting("NCCL_VRAMSHARE_ONESHOT_DIRECT", 1) != 0 &&
                      ncclVramshareDirectPair(comm, other, &directWhy);
  me->kind = p2p ? 1 : direct ? 2 : 0;
  me->on = me->kind != 0;
  if (me->kind == 0 && allowed && directWhy && ncclVramshareCommDirect(comm) && comm->rank == 0)
    INFO(NCCL_INIT, "VRAMShare fork: one-shot all-reduce on VRAMShare's direct lane not used: %s", directWhy);
  if (me->kind == 2) {
    me->minBytes = vsOneShotSetting("NCCL_VRAMSHARE_ONESHOT_DIRECT_MIN", 8192);
    me->maxBytes = vsOneShotSetting("NCCL_VRAMSHARE_ONESHOT_DIRECT_MAX", 1048576);
    me->reads = 0;  // push only (reading across needs the pair's read rule: NCCL_VRAMSHARE_NOREAD cards)
    me->readMin = 0;
  } else {
    me->minBytes = vsOneShotSetting("NCCL_VRAMSHARE_ONESHOT_MIN", 12288);
    // Where the communicator reads (P2P reads, graph/paths.cc; asked from the topology, as p2pGetInfo does: NCCL
    // connects its transports at the first call, after this setup) calls from NCCL_VRAMSHARE_ONESHOT_READ_MIN take the
    // read shape, and the range goes further; where it writes, push to 512 KiB (measured on two RTX 3090s).
    long readEnv = vsOneShotSetting("NCCL_P2P_READ_ENABLE", -2);
    int reads = readEnv != -2 ? readEnv != 0 : ncclTopoVramshareP2pRead(comm, 0, 1);
    me->reads = reads && vsOneShotSetting("NCCL_VRAMSHARE_ONESHOT_READ", 1) != 0;
    me->readMin = vsOneShotSetting("NCCL_VRAMSHARE_ONESHOT_READ_MIN", 131072);
    me->maxBytes = vsOneShotSetting("NCCL_VRAMSHARE_ONESHOT_MAX", me->reads ? 1048576 : reads ? 196608 : 524288);
  }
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
    int nb = vsOneShotBlocks(b, shape, me->blocks, me->maxBlocks, (int)me->kind);
    size_t slice = (b + nb - 1) / nb + 16;
    if (slice > region) region = slice;
    if (b == (size_t)me->maxBytes) break;
  }
  region = (region + 4095) / 4096 * 4096;
  struct ncclVramshareOneShotVk* vk = nullptr;
  std::string vkWhy;
  if (me->on) {
    me->size = 4096 + (size_t)me->maxBlocks * 2 * region;
    if (me->kind == 2) {
      ncclVramshareOneShotVkAlloc(comm, other, me->size, &vk, &me->ptr, &me->fd, &vkWhy);
      if (vk == nullptr) me->on = 0;
    } else {
      NCCLCHECK(ncclP2pAllocateShareableBuffer(me->size, 1, &me->desc, &me->ptr, other, comm->memManager,
                                               ncclMemPersist, false));
      CUDACHECK(cudaMemset(me->ptr, 0, 4096));
      CUDACHECK(cudaDeviceSynchronize());  // zeroed before the other rank can see the descriptor
    }
  }
  // Both ranks always take part: the exchange is a collective step of the setup.
  NCCLCHECK(bootstrapAllGather(comm->bootstrap, ex, sizeof(struct vsOneShotExchange)));
  struct vsOneShotExchange* pe = ex + other;
  const char* why = nullptr;
  if (!me->on) why = "off on this rank";
  else if (!pe->on) why = "off on the other rank";
  else if (pe->kind != me->kind) why = "the ranks see the pair differently (CUDA P2P on one, VRAMShare on the other)";
  else if (pe->minBytes != me->minBytes || pe->maxBytes != me->maxBytes || pe->blocks != me->blocks ||
           pe->maxBlocks != me->maxBlocks || pe->nThreads != me->nThreads || pe->reads != me->reads ||
           pe->readMin != me->readMin)
    why = "the ranks' NCCL_VRAMSHARE_ONESHOT_* settings differ";
  void* peerPtr = nullptr;
  if (why == nullptr && me->kind == 2) {  // map the other rank's buffer, then both ranks agree that both mappings work
    peerPtr = ncclVramshareOneShotVkImport(comm, vk, pe->fd, pe->size, &vkWhy);
    int ok[2] = {0, 0};
    ok[comm->rank] = peerPtr != nullptr;
    NCCLCHECK(bootstrapAllGather(comm->bootstrap, ok, sizeof(int)));
    if (!ok[comm->rank]) why = "this rank could not map the other's buffer";
    else if (!ok[other]) why = "the other rank could not map this rank's buffer";
  } else if (pe->kind == 2 && pe->fd >= 0) {
    close(pe->fd);  // the other rank's dma-buf (a number in this process), not used
  }
  if (why) {
    if (comm->rank == 0 && (me->on || me->kind == 2 || !vkWhy.empty()))
      INFO(NCCL_INIT, "VRAMShare fork: one-shot all-reduce%s not used: %s%s%s", me->kind == 2 ? " on VRAMShare's direct lane" : "",
           why, vkWhy.empty() ? "" : ": ", vkWhy.c_str());
    if (vk) ncclVramshareOneShotVkFree(vk);
    else if (me->on && me->ptr) NCCLCHECK(ncclCudaFree(me->ptr, comm->memManager));
    return ncclSuccess;
  }
  int samePid = pe->hostHash == me->hostHash && pe->pidHash == me->pidHash;
  if (me->kind == 2) {
    // mapped above
  } else if (samePid) {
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
  os->kind = (int)me->kind;
  os->vk = vk;
  comm->vramshareOneShot = os;
  if (comm->rank == 0 && os->kind == 2)
    INFO(NCCL_INIT | NCCL_TUNING, "VRAMShare fork: one-shot all-reduce over VRAMShare's direct mapping from %zu to %zu "
         "bytes, pushing (%s, %d threads, %zu KiB per block region%s; NCCL_VRAMSHARE_ONESHOT_DIRECT=0: off)", os->minBytes,
         os->maxBytes, os->blocks ? "fixed blocks" : "blocks by size", os->nThreads, region / 1024,
         samePid ? "" : ", other process");
  else if (comm->rank == 0)
    INFO(NCCL_INIT | NCCL_TUNING, "VRAMShare fork: one-shot all-reduce over CUDA P2P from %zu to %zu bytes, %s (%s, %d "
         "threads, %zu KiB per block region; NCCL_VRAMSHARE_ONESHOT=0: off)", os->minBytes, os->maxBytes,
         os->reads ? "reading from NCCL_VRAMSHARE_ONESHOT_READ_MIN" : "pushing", os->blocks ? "fixed blocks" : "blocks by size",
         os->nThreads, region / 1024);
  return ncclSuccess;
}

static ncclResult_t vsOneShotFreeOne(struct ncclComm* comm, struct ncclVramshareOneShot* os) {
  if (os == nullptr) return ncclSuccess;
  int dev = -1;
  CUDACHECK(cudaGetDevice(&dev));
  if (dev != comm->cudaDev) CUDACHECK(cudaSetDevice(comm->cudaDev));
  // The kernels run on the callers' streams, not NCCL's: wait for everything on this card before the buffers go.
  CUDACHECK(cudaDeviceSynchronize());
  if (os->nRanks >= 2 && os->kind == 2) {  // the LL128 one-shot on VRAMShare's direct lane: one buffer per pair
    for (int q = 0; q < os->nRanks; q++)
      if (os->vks[q]) ncclVramshareOneShotVkFree(os->vks[q]);
  } else if (os->nRanks >= 2) {  // the LL128 one-shot over CUDA P2P (the two-rank one-shot leaves nRanks 0)
    for (int q = 0; q < os->nRanks; q++) {
      if (q == os->nargs.rank) continue;
      const int samePid = (os->samePidMask >> q) & 1;
      if (ncclCuMemEnable()) {
        if (samePid) NCCLCHECK(ncclCuMemFreeAddr(os->peers[q], comm->memManager));
        else NCCLCHECK(ncclCudaFree(os->peers[q], comm->memManager));
      } else if (!samePid) {
        CUDACHECK(cudaIpcCloseMemHandle(os->peers[q]));
      }
    }
    NCCLCHECK(ncclCudaFree(os->mine, comm->memManager));
  } else if (os->kind == 2) {
    ncclVramshareOneShotVkFree(os->vk);  // the other rank's mapping, then this rank's buffer
  } else if (ncclCuMemEnable()) {
    if (os->samePid) NCCLCHECK(ncclCuMemFreeAddr(os->peer, comm->memManager));
    else NCCLCHECK(ncclCudaFree(os->peer, comm->memManager));
  } else if (!os->samePid) {
    CUDACHECK(cudaIpcCloseMemHandle(os->peer));
  }
  if (os->nRanks < 2 && os->kind != 2) NCCLCHECK(ncclCudaFree(os->mine, comm->memManager));
  if (dev != comm->cudaDev) CUDACHECK(cudaSetDevice(dev));
  free(os);
  return ncclSuccess;
}

ncclResult_t ncclVramshareOneShotFree(struct ncclComm* comm) {
  struct ncclVramshareOneShot* os = comm->vramshareOneShot;
  struct ncclVramshareOneShot* on = comm->vramshareOneShotN;
  comm->vramshareOneShot = nullptr;
  comm->vramshareOneShotN = nullptr;
  NCCLCHECK(vsOneShotFreeOne(comm, on));
  NCCLCHECK(vsOneShotFreeOne(comm, os));
  // The order event: the compressed all-reduce's free (after this) waits for the card itself and does not use it
  if (comm->vramshareOrderEvent) {
    int dev = -1;
    CUDACHECK(cudaGetDevice(&dev));
    if (dev != comm->cudaDev) CUDACHECK(cudaSetDevice(comm->cudaDev));
    CUDACHECK(cudaEventDestroy(comm->vramshareOrderEvent));
    comm->vramshareOrderEvent = nullptr;
    if (dev != comm->cudaDev) CUDACHECK(cudaSetDevice(dev));
  }
  return ncclSuccess;
}

ncclResult_t ncclVramshareOneShotTry(struct ncclComm* comm, struct ncclInfo* info, int* done) {
  *done = 0;
  struct ncclVramshareOneShot* on = comm->vramshareOneShotN;
  struct ncclVramshareOneShot* os = comm->vramshareOneShot;
  if ((os == nullptr && on == nullptr) || info->coll != ncclFuncAllReduce || info->op != ncclSum) return ncclSuccess;
  int ty = info->datatype == ncclFloat32 ? 0 : info->datatype == ncclBfloat16 ? 1 : info->datatype == ncclFloat16 ? 2 : -1;
  if (ty < 0) return ncclSuccess;
  size_t bytes = info->count * ncclTypeSize(info->datatype);
  // The LL128 one-shot first (the count decides alike on every rank), then the two-rank one-shot for the sizes above
  if (on && bytes % 8 == 0 && bytes >= on->minBytes && bytes <= on->maxBytes) {
    os = on;
    int shape = os->twoMin > 0 && bytes >= os->twoMin;
    int nb = vsOneShotNBlocks(bytes, shape, os->blocks, os->maxBlocks);
    int dev = -1;
    CUDACHECK(cudaGetDevice(&dev));
    if (dev != comm->cudaDev) CUDACHECK(cudaSetDevice(comm->cudaDev));
    int capturing = 0;
    NCCLCHECK(ncclVramshareOrderBegin(comm, info->stream, &capturing));
    cudaError_t err = ncclVramshareOneShotNLaunch(info->recvbuff, info->sendbuff, info->count, ty, shape, &os->nargs, nb,
                                                  os->nThreads, info->stream);
    if (err == cudaSuccess) NCCLCHECK(ncclVramshareOrderEnd(comm, info->stream, capturing));
    if (dev != comm->cudaDev) CUDACHECK(cudaSetDevice(dev));
    if (err != cudaSuccess) {
      WARN("VRAMShare fork: one-shot all-reduce launch failed: %s", cudaGetErrorString(err));
      return ncclUnhandledCudaError;
    }
    *done = 1;
    return ncclSuccess;
  }
  if (os == nullptr || bytes < os->minBytes || bytes > os->maxBytes) return ncclSuccess;
  int shape = os->reads && bytes >= os->readMin;
  int nb = vsOneShotBlocks(bytes, shape, os->blocks, os->maxBlocks, os->kind);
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
