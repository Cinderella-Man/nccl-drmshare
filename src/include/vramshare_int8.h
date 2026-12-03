/*************************************************************************
 * VRAMShare fork: the compressed all-reduce over CUDA P2P (NCCL_VRAMSHARE_INT8=1, opt-in: lossy;
 * device/vramshare_int8.cu, misc/vramshare_int8.cc).
 *************************************************************************/
#ifndef NCCL_VRAMSHARE_INT8_H_
#define NCCL_VRAMSHARE_INT8_H_

#include "nccl.h"
#include <cuda_runtime.h>
#include <stddef.h>

struct ncclComm;
struct ncclInfo;

#define VSI8_MAXRANKS 8
struct vsInt8Args {
  char* buf[VSI8_MAXRANKS];
  int me, n;
  size_t cap;
  long long ownb[VSI8_MAXRANKS + 1];
  int pull;   // NCCL_VRAMSHARE_INT8_READ: 1 reads across CUDA P2P instead of writing, 2 also on the direct lane
  int inl;    // NCCL_VRAMSHARE_INT8_INLINE: 1 keeps each unit's scales right after its data (the same on every rank)
  int order;  // NCCL_VRAMSHARE_INT8_ORDER: 0 units dealt to warps across the grid; 1 each block one contiguous stretch;
              // 2 (the default; push) each block a piece of every other owner's stretch, alternating between them
  int skip;  // NCCL_VRAMSHARE_INT8_SKIP (diagnostic: wrong results): 1 skips the push's work, 2 the reduce's, 4 the
             // gather's; the flags and barriers stay, so a phase's cost shows as the time it no longer adds
};

struct ncclVramshareOneShotVk;
struct ncclVramshareInt8 {
  struct vsInt8Args args;      // every rank's buffer mapped here; ownership computed per call
  int kind;                    // 1: CUDA P2P (NCCL's shareable buffers), 2: VRAMShare's direct lane (two ranks)
  struct ncclVramshareOneShotVk* vk;  // kind 2: this rank's buffer and its mapping of the other's
  char* peerPtr[VSI8_MAXRANKS];  // mappings to free (nullptr for this rank)
  int samePid[VSI8_MAXRANKS];
  size_t minBytes;             // Sum all-reduces of f32 / bf16 / f16 from minBytes (and count <= cap) take this path
  int bits;                    // NCCL_VRAMSHARE_INT8_BITS: 8 (default), 6 or 4
  int rot;                     // NCCL_VRAMSHARE_INT8_ROTATE: 1 (default) rotates each 32-value block before coding
  int nBlocks;
};

// At the end of communicator setup, on every rank (a collective step: it exchanges with every rank).
ncclResult_t ncclVramshareInt8Setup(struct ncclComm* comm);
// From commFree: waits for this card's work, unmaps the other ranks' buffers, frees this rank's.
ncclResult_t ncclVramshareInt8Free(struct ncclComm* comm);
// Whether an all-reduce of `count` values of `datatype` with `op` qualifies for the compressed path on `comm` (the same
// on every rank: count, type and operation are). The lane choice (collectives.cc) uses it.
bool ncclVramshareInt8Qualifies(struct ncclComm* comm, size_t count, ncclDataType_t datatype, ncclRedOp_t op);
// From taskAppend: launches the call on the compressed path when it qualifies (*done = 1).
ncclResult_t ncclVramshareInt8Try(struct ncclComm* comm, struct ncclInfo* info, int* done);
cudaError_t ncclVramshareInt8Launch(void* out, const void* in, size_t count, int ty, int bits, int rot,
                                    const struct vsInt8Args* a, int nBlocks, cudaStream_t stream);

#endif
