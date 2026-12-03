/*************************************************************************
 * VRAMShare fork: the arguments of the one-shot all-reduce for three or more ranks (device/vramshare_oneshot.cu), kept
 * apart from vramshare_oneshot.h so the device file needs no host headers.
 *************************************************************************/
#ifndef NCCL_VRAMSHARE_ONESHOT_ARGS_H_
#define NCCL_VRAMSHARE_ONESHOT_ARGS_H_
#include <stddef.h>

#define VS_ONESHOT_MAXRANKS 8

// Where block b, parity p, step s of a call writes for rank q: dst[q] + ((b * 2 + p) * 2 + s) * stride, and where it
// reads what rank q sent: src[q] + the same; a region holds `region` bytes. CUDA P2P: one buffer per rank, slots by
// source inside it (stride = nRanks * region). VRAMShare's direct lane: one buffer per pair (stride = region).
struct VsOneShotNArgs {
  char* dst[VS_ONESHOT_MAXRANKS];   // on another card (mapped here): this rank's slot for rank q
  char* src[VS_ONESHOT_MAXRANKS];   // on this card: rank q's slot
  unsigned long long* cnt;          // on this card: per-block call counters
  size_t region, stride;
  int rank, nRanks;
};

#endif
