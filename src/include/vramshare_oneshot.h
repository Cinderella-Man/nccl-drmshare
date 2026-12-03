/*************************************************************************
 * VRAMShare fork: the one-shot all-reduce for two ranks over CUDA P2P or VRAMShare's direct lane
 * (device/vramshare_oneshot.cu, misc/vramshare_oneshot.cc; the direct lane's buffers: transport/vramshare.cc).
 *************************************************************************/
#ifndef NCCL_VRAMSHARE_ONESHOT_H_
#define NCCL_VRAMSHARE_ONESHOT_H_

#include "nccl.h"
#include <cuda_runtime.h>
#include <stddef.h>
#include <string>
#include "vramshare_oneshot_args.h"

struct ncclComm;
struct ncclInfo;
struct ncclVramshareOneShotVk;  // transport/vramshare.cc: a buffer shared through VRAMShare's direct mapping

struct ncclVramshareOneShot {
  char* mine;         // this rank's buffer: flags, call counters, staging (vramshare_oneshot.cu)
  char* peer;         // the other rank's buffer, mapped on this card
  size_t region;      // bytes per block and parity
  size_t minBytes;    // calls from minBytes to maxBytes take the one-shot path
  size_t maxBytes;
  int maxBlocks;
  int blocks;         // fixed block count (NCCL_VRAMSHARE_ONESHOT_BLOCKS), 0 = by size
  int nThreads;
  int reads;          // the pair reads (graph/paths.cc): calls from readMin take the read shape
  size_t readMin;
  int samePid;        // the other rank is in this process (its buffer mapped through the allocation handle)
  int kind;           // 1: CUDA P2P (NCCL's shareable buffers), 2: VRAMShare's direct lane (vk)
  struct ncclVramshareOneShotVk* vk;  // kind 2: both mappings, freed by ncclVramshareOneShotVkFree
  // The LL128 one-shot (v4, comm->vramshareOneShotN): nRanks >= 2, every rank's buffer in nargs.buf; 0 in the two-rank one
  int nRanks;
  unsigned samePidMask;  // bit q: rank q's buffer was mapped in this process through its allocation handle
  size_t twoMin;         // three or more ranks: calls from twoMin bytes take the two-step shape (0: never)
  char* peers[VS_ONESHOT_MAXRANKS];  // CUDA P2P: rank q's buffer as mapped here (freed at destruction)
  struct ncclVramshareOneShotVk* vks[VS_ONESHOT_MAXRANKS];  // VRAMShare's direct lane: the pair buffers with rank q
  struct VsOneShotNArgs nargs;
};

// At the end of communicator setup, on every rank (a collective step: it exchanges with the other ranks).
ncclResult_t ncclVramshareOneShotSetup(struct ncclComm* comm);
// From commFree: waits for this card's work, unmaps the other rank's buffer and frees this rank's.
ncclResult_t ncclVramshareOneShotFree(struct ncclComm* comm);
// From taskAppend: launches the call on the one-shot path when it qualifies (*done = 1), else leaves it to NCCL.
// Whether a call qualifies depends only on what both ranks pass alike (count, data type, operation).
ncclResult_t ncclVramshareOneShotTry(struct ncclComm* comm, struct ncclInfo* info, int* done);

// The direct lane (transport/vramshare.cc). ncclVramshareDirectPair: 1 when this rank and `peer` talk through VRAMShare's
// direct transport (no CUDA P2P between them, VRAMShare's pair check passed), else 0 with *why. VkAlloc: this rank's
// buffer, zeroed, mapped here (*mine), its dma-buf handed to `peer` (*fdForPeer, a number in the peer's process); null
// *out and *why on failure. VkImport: maps the other rank's buffer from its dma-buf (closes fd), null and *why on
// failure. VkFree: both mappings and the buffer.
int ncclVramshareDirectPair(struct ncclComm* comm, int peer, const char** why);
void ncclVramshareOneShotVkAlloc(struct ncclComm* comm, int peer, size_t size, struct ncclVramshareOneShotVk** out,
                                 void** mine, int* fdForPeer, std::string* why);
void* ncclVramshareOneShotVkImport(struct ncclComm* comm, struct ncclVramshareOneShotVk* vk, int fd, size_t size,
                                   std::string* why);
void ncclVramshareOneShotVkFree(struct ncclVramshareOneShotVk* vk);

cudaError_t ncclVramshareOneShotLaunch(void* out, const void* in, size_t count, int ty, int shape, char* mine,
                                       char* peer, size_t region, int nBlocks, int nThreads, cudaStream_t stream);

// NCCL runs one communicator's kernels in order even across user streams. The fork's own kernels launch on the caller's
// stream right away, so they keep that order themselves: OrderBegin before such a launch (a launch on another stream
// than the previous one first waits for it), OrderEnd after it (records the event). Inside a graph capture both become
// external event nodes, so every replay waits for the last launch before it and records the event itself; once a call
// was captured, every live launch waits.
ncclResult_t ncclVramshareOrderBegin(struct ncclComm* comm, cudaStream_t s, int* capturing);
ncclResult_t ncclVramshareOrderEnd(struct ncclComm* comm, cudaStream_t s, int capturing);

// The LL128 one-shot (device/vramshare_oneshot.cu), shape 0 one step, 1 two steps (three or more ranks); count's bytes a
// multiple of 8.
cudaError_t ncclVramshareOneShotNLaunch(void* out, const void* in, size_t count, int ty, int shape, const struct VsOneShotNArgs* args,
                                        int nBlocks, int nThreads, cudaStream_t stream);

#endif
