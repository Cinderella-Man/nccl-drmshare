/*************************************************************************
 * VRAMShare fork: the arguments of the one-shot all-reduce for three or more ranks (device/vramshare_oneshot.cu), kept
 * apart from vramshare_oneshot.h so the device file needs no host headers.
 *************************************************************************/
#ifndef NCCL_VRAMSHARE_ONESHOT_ARGS_H_
#define NCCL_VRAMSHARE_ONESHOT_ARGS_H_
#include <stddef.h>

#define VS_ONESHOT_MAXRANKS 8

struct VsOneShotNArgs {
  char* buf[VS_ONESHOT_MAXRANKS];  // every rank's buffer as mapped on this card (this rank's own at buf[rank])
  size_t region;                   // bytes per block, parity and source rank
  int rank, nRanks;
};

#endif
