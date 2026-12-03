/*************************************************************************
 * VRAMShare fork: the arguments of the one-shot all-reduce for three or more ranks (device/vramshare_oneshot.cu), kept
 * apart from vramshare_oneshot.h so the device file needs no host headers.
 *************************************************************************/
#ifndef NCCL_VRAMSHARE_ONESHOT_ARGS_H_
#define NCCL_VRAMSHARE_ONESHOT_ARGS_H_
#include <stddef.h>

#define VS_ONESHOT_MAXRANKS 8

// Layout (compact, 2026-12-03): the two parities are two halves of `half` bytes. Inside a half, a call packs its slots
// by its own lines per block: block b, step s, source slot k at ((b * 2 + s) * srcMul + k) * (lines per block * 128).
// dst[q]: where this rank writes for rank q (on q's card, mapped here; slot k = rank when srcMul > 1); src[q]: where it
// reads what rank q sent (on this card; slot k = q when srcMul > 1). CUDA P2P: one buffer per rank, srcMul = nRanks;
// VRAMShare's direct lane: one buffer per pair, srcMul = 1. Lines carry the call's number, one per call for all blocks.
struct VsOneShotNArgs {
  char* dst[VS_ONESHOT_MAXRANKS];
  char* src[VS_ONESHOT_MAXRANKS];
  unsigned long long* cnt;  // on this card: cnt[0] the call counter, the 32-bit word at cnt + 1 the blocks' finish ticket
  size_t half;
  int srcMul;
  int rank, nRanks;
};

#endif
