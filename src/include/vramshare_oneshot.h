/*************************************************************************
 * VRAMShare fork: the one-shot all-reduce for two ranks over CUDA P2P (device/vramshare_oneshot.cu,
 * misc/vramshare_oneshot.cc).
 *************************************************************************/
#ifndef NCCL_VRAMSHARE_ONESHOT_H_
#define NCCL_VRAMSHARE_ONESHOT_H_

#include "nccl.h"
#include <cuda_runtime.h>
#include <stddef.h>

struct ncclComm;
struct ncclInfo;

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
};

// At the end of communicator setup, on every rank of a two-rank communicator (it exchanges with the other rank).
ncclResult_t ncclVramshareOneShotSetup(struct ncclComm* comm);
// From commFree: waits for this card's work, unmaps the other rank's buffer and frees this rank's.
ncclResult_t ncclVramshareOneShotFree(struct ncclComm* comm);
// From taskAppend: launches the call on the one-shot path when it qualifies (*done = 1), else leaves it to NCCL.
// Whether a call qualifies depends only on what both ranks pass alike (count, data type, operation).
ncclResult_t ncclVramshareOneShotTry(struct ncclComm* comm, struct ncclInfo* info, int* done);

// NCCL runs one communicator's kernels in order even across user streams. The one-shot launches on the caller's stream
// right away, so it keeps that order itself: OrderBegin before a launch (a launch on another stream than the previous
// one first waits for it), OrderEnd after it (records the event). Inside a graph capture both become external event
// nodes, so every replay waits for the last launch before it and records the event itself; once a call was captured,
// every live launch waits.
ncclResult_t ncclVramshareOrderBegin(struct ncclComm* comm, cudaStream_t s, int* capturing);
ncclResult_t ncclVramshareOrderEnd(struct ncclComm* comm, cudaStream_t s, int capturing);

cudaError_t ncclVramshareOneShotLaunch(void* out, const void* in, size_t count, int ty, int shape, char* mine,
                                       char* peer, size_t region, int nBlocks, int nThreads, cudaStream_t stream);

#endif
