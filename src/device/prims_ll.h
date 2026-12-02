/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2016-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * See LICENSE.txt for more license information
 *************************************************************************/

template <typename T, typename RedOp, typename Fan, int Direct, int P2p, bool isNetOffload>
class Primitives<T, RedOp, Fan, Direct, ProtoLL, P2p, isNetOffload>
  : public PrimitivesWithoutDirect<Primitives<T, RedOp, Fan, Direct, ProtoLL, P2p, isNetOffload>> {
  static constexpr int MaxRecv = Fan::MaxRecv;
  static constexpr int MaxSend = Fan::MaxSend;
  static constexpr int Input = 0, Output = 1;
  RedOp redOp;
  const int tid;
  const int nthreads;
  const int wid;
  const int group;
  const int stepLines;
  Fan fan;
  T* userBufs[2];
  struct ncclConnInfo* recvConn = NULL;
  volatile uint64_t* recvConnHeadPtr = NULL;
  uint64_t recvConnHead;

  struct ncclConnInfo* sendConn = NULL;
  volatile struct ncclConnFifo* sendConnFifo = NULL;
  volatile uint64_t* sendConnHeadPtr = NULL;
  uint64_t sendConnHead;
  uint64_t sendConnHeadCache; // Cache last seen value
  uint64_t sendConnHeadFresh = 0; // VRAMShare fork: the head read at load, waited for only once the cache runs out

  // Avoid zero-length arrays while keeping the logical fan sizes unchanged.
  uint64_t recvStep[MaxRecv ? MaxRecv : 1];
  uint64_t sendStep[MaxSend ? MaxSend : 1];
  union ncclLLFifoLine* recvBuff[MaxRecv ? MaxRecv : 1];
  union ncclLLFifoLine* sendBuff[MaxSend ? MaxSend : 1];

  inline __device__ int recvOffset(int i) {
    return (recvStep[i] % NCCL_STEPS) * stepLines;
  }
  inline __device__ int sendOffset(int i) {
    return (sendStep[i] % NCCL_STEPS) * stepLines;
  }
  inline __device__ union ncclLLFifoLine* recvPtr(int i) {
    return recvBuff[i] + recvOffset(i);
  }
  inline __device__ union ncclLLFifoLine* sendPtr(int i) {
    return sendBuff[i] + sendOffset(i);
  }
  inline __device__ uint32_t recvFlag(int i) {
    return NCCL_LL_FLAG(recvStep[i] + 1);
  }
  inline __device__ uint32_t sendFlag(int i) {
    return NCCL_LL_FLAG(sendStep[i] + 1);
  }

  inline __device__ void barrier() {
    if (nthreads == WARP_SIZE) {
      __syncwarp();
    } else {
      barrier_sync(15 - group, nthreads);
    }
  }

  int abort = 0;

  inline __device__ void waitSend(int nbytes) {
    if (sendConnHeadPtr) {
      int spins = 0;
      // VRAMShare fork: the head read at load (sendConnHeadFresh) before polling; 0 without the head cache.
      if (sendConnHeadCache + NCCL_STEPS < sendConnHead + 1 && sendConnHeadFresh > sendConnHeadCache) sendConnHeadCache = sendConnHeadFresh;
      while (sendConnHeadCache + NCCL_STEPS < sendConnHead + 1) {
        sendConnHeadCache = *sendConnHeadPtr;
        if (checkAbort(abort, 1, spins)) break;
      }
      if (sendConnFifo) {
        int size = ((sendConnHead & NCCL_LL_CLEAN_MASK) == NCCL_LL_CLEAN_MASK) ?
                     stepLines * sizeof(union ncclLLFifoLine) :
                     nbytes;
        sendConnFifo[sendConnHead % NCCL_STEPS].size = size;
      }
      sendConnHead += 1;
    }
    barrier();
  }

  inline __device__ void incRecv(int i) {
    recvStep[i] += 1;
  }
  inline __device__ void postRecv() {
    barrier();
    if (recvConnHeadPtr) *recvConnHeadPtr = recvConnHead += 1;
  }

  inline __device__ void incSend(int i, int offset) {
    // LL Cleanup : write all flags in the slice to make sure we don't have
    // data corruption when flag loops over.
    if ((sendStep[i] & NCCL_LL_CLEAN_MASK) == NCCL_LL_CLEAN_MASK) {
      for (int o = offset; o < stepLines; o += nthreads) storeLL(sendPtr(i) + o, 0, sendFlag(i));
    }
    sendStep[i]++;
  }

  __device__ uint64_t readLL(int offset, int i) {
    union ncclLLFifoLine* src = recvPtr(i) + offset;
    uint32_t flag = recvFlag(i);
    uint32_t data1, flag1, data2, flag2;
    int spins = 0;
    do {
      asm volatile("ld.volatile.global.v4.u32 {%0,%1,%2,%3}, [%4];"
                   : "=r"(data1), "=r"(flag1), "=r"(data2), "=r"(flag2)
                   : "l"(&src->i4)
                   : "memory");
      if (checkAbort(abort, 1, spins)) break;
    } while ((flag1 != flag) || (flag2 != flag));
    uint64_t val64 = data1 + (((uint64_t)data2) << 32);
    return val64;
  }

  template <int BeginIx>
  __device__ void readLLBeginAll(int offset, ncclLLFifoLine (&line)[MaxRecv ? MaxRecv : 1]) {
    NVCC_PRAGMA_UNROLL_AUTO
    for (int i = BeginIx; i < MaxRecv; i++) {
      // Yes, for some template arguments this code will be unreachable.  That's fine.
      // coverity[dead_error_line]
      if (i < fan.nrecv()) {
        union ncclLLFifoLine* src = recvPtr(i) + offset;
        asm volatile("ld.volatile.global.v4.u32 {%0,%1,%2,%3}, [%4];"
                     : "=r"(line[i].data1), "=r"(line[i].flag1), "=r"(line[i].data2), "=r"(line[i].flag2)
                     : "l"(&src->i4)
                     : "memory");
      }
    }
  }
  __device__ uint64_t readLLFinish(int offset, ncclLLFifoLine (&line)[MaxRecv ? MaxRecv : 1], int i) {
    union ncclLLFifoLine* src = recvPtr(i) + offset;
    uint32_t flag = recvFlag(i);
    int spins = 0;
    while (line[i].flag1 != flag || line[i].flag2 != flag) {
      asm volatile("ld.volatile.global.v4.u32 {%0,%1,%2,%3}, [%4];"
                   : "=r"(line[i].data1), "=r"(line[i].flag1), "=r"(line[i].data2), "=r"(line[i].flag2)
                   : "l"(&src->i4)
                   : "memory");
      if (checkAbort(abort, 1, spins)) break;
    }
    uint64_t val64 = line[i].data1 + (((uint64_t)line[i].data2) << 32);
    return val64;
  }

  __device__ void storeLL(union ncclLLFifoLine* dst, uint64_t val, uint32_t flag) {
    asm volatile("st.volatile.global.v4.u32 [%0], {%1,%2,%3,%4};" ::"l"(&dst->i4), "r"((uint32_t)val), "r"(flag),
                 "r"((uint32_t)(val >> 32)), "r"(flag)
                 : "memory");
  }

  static constexpr int EltPerLine = sizeof(uint64_t) / sizeof(T);

  template <typename U>
  __device__ static U load(U* src) {
    union {
      U elt;
      uint16_t u2;
      uint32_t u4;
      uint64_t u8;
    };
    if (sizeof(U) == 1) asm volatile("ld.volatile.global.b8 %0,[%1];" : "=r"(u4) : "l"(src) : "memory");
    else if (sizeof(U) == 2) asm volatile("ld.volatile.global.b16 %0,[%1];" : "=h"(u2) : "l"(src) : "memory");
    else if (sizeof(U) == 4) asm volatile("ld.volatile.global.b32 %0,[%1];" : "=r"(u4) : "l"(src) : "memory");
    else asm volatile("ld.volatile.global.b64 %0,[%1];" : "=l"(u8) : "l"(src) : "memory");
    return elt;
  }

  template <typename U>
  __device__ static void store(U* dst, U val) {
    union {
      U elt;
      uint16_t u2;
      uint32_t u4;
      uint64_t u8;
    };
    elt = val;
    if (sizeof(U) == 1) asm volatile("st.volatile.global.b8 [%0],%1;" ::"l"(dst), "r"(u4) : "memory");
    else if (sizeof(U) == 2) asm volatile("st.volatile.global.b16 [%0],%1;" ::"l"(dst), "h"(u2) : "memory");
    else if (sizeof(U) == 4) asm volatile("st.volatile.global.b32 [%0],%1;" ::"l"(dst), "r"(u4) : "memory");
    else asm volatile("st.volatile.global.b64 [%0],%1;" ::"l"(dst), "l"(u8) : "memory");
  }

  struct DataLoader {
    int misalign;
    union {
      uint32_t u4[sizeof(T) <= 2 ? 3 : 2];
      uint64_t u8;
      T elt[EltPerLine];
    };

    __device__ void loadBegin(T* src, int eltN) {
      if (sizeof(T) <= 2) {
        misalign = reinterpret_cast<uintptr_t>(src) % 4;
        uint32_t* p = reinterpret_cast<uint32_t*>(reinterpret_cast<uintptr_t>(src) & -uintptr_t(4));
        u4[0] = load(p + 0);
        u4[1] = misalign + eltN * sizeof(T) > 4 ? load(p + 1) : 0;
        // u4[2] would be simpler, but that throws warnings on some compilers
        u4[sizeof(T) <= 2 ? 2 : 0] = misalign + eltN * sizeof(T) > 8 ? load(p + 2) : 0;
      } else {
        NVCC_PRAGMA_UNROLL_AUTO
        for (int i = 0; i < EltPerLine; i++) {
          // Yes, for some template arguments this code will be unreachable.  That's fine.
          // coverity[dead_error_line]
          if (i == 0 || i < eltN) elt[i] = load(src + i);
        }
      }
    }

    __device__ uint64_t loadFinish() {
      if (sizeof(T) <= 2) {
        u4[0] = __funnelshift_r(u4[0], u4[1], 8 * misalign);
        // u4[2] would be simpler, but that throws warnings on some compilers
        u4[1] = __funnelshift_r(u4[1], u4[sizeof(T) <= 2 ? 2 : 0], 8 * misalign);
      }
      return u8;
    }
  };

  __device__ void storeData(T* dst, uint64_t val, int eltN) {
    union {
      uint64_t u8;
      T elt[EltPerLine];
    };
    u8 = val;
    NVCC_PRAGMA_UNROLL_AUTO
    for (int i = 0; i < EltPerLine; i++) {
      // Yes, for some template arguments this code will be unreachable.  That's fine.
      // coverity[dead_error_line]
      if (i == 0 || i < eltN)
        // store(dst+i, elt[i]);
        dst[i] = elt[i];
    }
  }

  template <int RECV, int SEND, int SrcBuf, int DstBuf>
  __device__ __forceinline__ void LLGenericOp(intptr_t srcIx, intptr_t dstIx, int nelem, bool postOp) {
    constexpr int SRC = SrcBuf != -1 ? 1 : 0;
    constexpr int DST = DstBuf != -1 ? 1 : 0;
    T* srcElts = SrcBuf == -1 ? nullptr : userBufs[SrcBuf] + srcIx;
    T* dstElts = DstBuf == -1 ? nullptr : userBufs[DstBuf] + dstIx;

    // Always waitSend in case of cleanup
    nelem = nelem < 0 ? 0 : nelem;
    if (SEND) waitSend(divUp(nelem, EltPerLine) * sizeof(ncclLLFifoLine));

    nelem -= tid * EltPerLine;
    srcElts += tid * EltPerLine;
    dstElts += tid * EltPerLine;
    int offset = tid;
    int eltPerTrip = nthreads * EltPerLine;
    while (nelem > 0) {
      int eltInLine = EltPerLine < nelem ? EltPerLine : nelem;

      DataLoader dl;
      ncclLLFifoLine line[MaxRecv ? MaxRecv : 1];
      uint64_t data, peerData;
      if (SRC) {
        dl.loadBegin(srcElts, eltInLine);
        srcElts += eltPerTrip;
      }
      if (RECV) {
        readLLBeginAll<1>(offset, line);
        peerData = readLL(offset, 0);
      }
      if (SRC) {
        data = dl.loadFinish();
        if (SrcBuf == Input) data = applyPreOp(redOp, data);
      }
      if (RECV) {
        data = !SRC ? peerData : applyReduce(redOp, peerData, data);
        NVCC_PRAGMA_UNROLL(MaxRecv ? MaxRecv : 1)
        // Yes, for some template arguments this code will be unreachable.  That's fine.
        // coverity[dead_error_line]
        for (int i = 1; i < MaxRecv && i < fan.nrecv(); i++) {
          peerData = readLLFinish(offset, line, i);
          data = applyReduce(redOp, peerData, data);
        }
      }

      if (postOp) data = applyPostOp(redOp, data);

      // Send : inter-node, then intra-node, then local
      if (SEND) {
        // Yes, for some template arguments this code will be unreachable.  That's fine.
        // coverity[dead_error_line]
        for (int i = 1; i < MaxSend && i < fan.nsend(); i++) storeLL(sendPtr(i) + offset, data, sendFlag(i));
        storeLL(sendPtr(0) + offset, data, sendFlag(0));
      }
      if (DST) {
        storeData(dstElts, data, eltInLine);
        dstElts += eltPerTrip;
      }
      nelem -= eltPerTrip;
      offset += nthreads;
    }

    if (RECV) {
      for (int i = 0; i < MaxRecv; i++) incRecv(i);
      postRecv();
    }
    if (SEND) {
      // Yes, for some template arguments this code will be unreachable.  That's fine.
      // coverity[dead_error_line]
      for (int i = 1; i < MaxSend && i < fan.nsend(); i++) incSend(i, offset);
      incSend(0, offset);
    }
  }

  __device__ __forceinline__ void loadRecvConn(struct ncclConnInfo* conn, int i) {
    recvBuff[i] = (union ncclLLFifoLine*)conn->buffs[NCCL_PROTO_LL];
    recvStep[i] = conn->step;
    if (wid == i) recvConn = conn;
  }
  __device__ __forceinline__ void loadRecvSync() {
    if (tid >= nthreads - WARP_SIZE && wid < fan.nrecv()) {
      recvConnHeadPtr = recvConn->head;
      recvConnHead = recvConn->step;
    }
  }

  __device__ __forceinline__ void loadSendConn(struct ncclConnInfo* conn, int i) {
    sendBuff[i] = (union ncclLLFifoLine*)conn->buffs[NCCL_PROTO_LL];
    sendStep[i] = conn->step;
    if (wid == i) sendConn = conn;
  }
  __device__ __forceinline__ void loadSendSync() {
    if (tid < fan.nsend()) {
      sendConnHeadPtr = sendConn->head;
      // VRAMShare fork (NCCL_VRAMSHARE_HEAD_CACHE): the head value the last kernel saw, saved next to step. The receiver
      // only moves head forward (every protocol on the connection), so it is a safe lower bound, and waitSend reads the
      // real head only once the buffer may be full: through system RAM and with VRAMShare's direct mode the head lives
      // in host memory, and NCCL's read here made every kernel wait one PCIe round trip before its first send.
      // The real head is still read here, but nothing waits for it until the cached value runs out (a load stalls
      // only where its value is first used): over CUDA P2P the head is local and NCCL's read cost little, and a stale
      // cache alone made longer calls poll in the middle (0.1-0.3 us at 8-64 KiB, 2026-12-02 02:52).
      if (ncclShmem.comm.vramshareHeadCache) {
        sendConnHeadCache = sendConn->vsHeadSeen;
        sendConnHeadFresh = *sendConnHeadPtr;
      } else {
        sendConnHeadCache = *sendConnHeadPtr;
      }
      sendConnHead = sendConn->step;
      sendConnFifo = sendConn->connFifo;
    }
  }

public:
  __device__ Primitives(const int tid, const int nthreads, int const* recvPeers, int const* sendPeers,
                        void const* inputBuf, void* outputBuf, uint64_t redOpArg, uint8_t group = 0,
                        uint8_t connIndexRecv = 0, uint8_t connIndexSend = 0, struct ncclDevWorkColl* e = nullptr,
                        bool ipcReg = false, bool netReg = false, int stepSize_ = 0)
    : redOp(redOpArg), tid(tid), nthreads(nthreads), wid(tid % WARP_SIZE), group(group),
      stepLines(ncclShmem.comm.buffSizes[NCCL_PROTO_LL] / NCCL_STEPS / sizeof(ncclLLFifoLine)) {
    auto* channel = &ncclShmem.channel;
    // If we are going to support oneshot collNet + LL, then we would need to add connector index here
    int nrecv = 0, nsend = 0;
    // Yes, for some template arguments this code will be unreachable.  That's fine.
    // coverity[dead_error_line]
    while (nrecv < MaxRecv && recvPeers[nrecv] >= 0) {
      loadRecvConn(&channel->peers[recvPeers[nrecv]]->recv[connIndexRecv], nrecv);
      nrecv++;
    }
    // coverity[dead_error_line]
    while (nsend < MaxSend && sendPeers[nsend] >= 0) {
      loadSendConn(&channel->peers[sendPeers[nsend]]->send[connIndexSend], nsend);
      nsend++;
    }
    this->fan = Fan(nrecv, nsend);
    // Coverity reports recvConn and sendConn being possibly NULL at this point but that won't actually
    // happen given the two "while" loops just above.
    // coverity[var_deref_model:FALSE]
    loadRecvSync();
    // coverity[var_deref_model:FALSE]
    loadSendSync();
    setDataPtrs(inputBuf, outputBuf);
  }

  __device__ ~Primitives() {
    // Save steps for the next operation
    if (tid >= nthreads - WARP_SIZE && wid < fan.nrecv()) recvConn->step = recvConnHead;
    if (tid < fan.nsend()) { sendConn->step = sendConnHead; sendConn->vsHeadSeen = sendConnHeadFresh > sendConnHeadCache ? sendConnHeadFresh : sendConnHeadCache; }
    // Ensure all steps written back
    barrier();
  }

  __device__ void setDataPtrs(void const* inputBuf, void* outputBuf) {
    userBufs[Input] = (T*)inputBuf;
    userBufs[Output] = (T*)outputBuf;
  }

  __device__ void moveDataPtrs(intptr_t delta) {
    userBufs[Input] += delta;
    userBufs[Output] += delta;
  }

  __device__ void send(intptr_t inpIx, int eltN) {
    return LLGenericOp<0, 1, Input, -1>(inpIx, -1, eltN, false);
  }
  __device__ void sendFromOutput(intptr_t outIx, int eltN) {
    return LLGenericOp<0, 1, Output, -1>(outIx, -1, eltN, false);
  }
  __device__ void recv(intptr_t outIx, int eltN, bool postOp = false) {
    return LLGenericOp<1, 0, -1, Output>(-1, outIx, eltN, postOp);
  }
  __device__ void recvReduceSend(intptr_t inpIx, int eltN) {
    return LLGenericOp<1, 1, Input, -1>(inpIx, -1, eltN, false);
  }
  __device__ void recvReduceCopy(intptr_t inpIx, intptr_t outIx, int eltN, bool postOp = false) {
    return LLGenericOp<1, 0, Input, Output>(inpIx, outIx, eltN, postOp);
  }
  __device__ void copySend(intptr_t inpIx, intptr_t outIx, int eltN, bool postOp = false) {
    return LLGenericOp<0, 1, Input, Output>(inpIx, outIx, eltN, postOp);
  }
  __device__ void recvCopySend(intptr_t outIx, int eltN, bool postOp = false) {
    return LLGenericOp<1, 1, -1, Output>(-1, outIx, eltN, postOp);
  }
  __device__ void recvReduceCopySend(intptr_t inpIx, intptr_t outIx, int eltN, bool postOp = false) {
    return LLGenericOp<1, 1, Input, Output>(inpIx, outIx, eltN, postOp);
  }

  // VRAMShare fork: the three-rank all-reduce in two messages (all_reduce.h, runRingThreeRanksTwoMsg). recvSendHold
  // receives the previous rank's input and forwards it to the next rank unchanged, and keeps its FIFO slot: the head is
  // not posted, so the sender cannot reuse the slot and recvHeldReduce3Copy can read it again. Both use connection 0.
  __device__ void recvSendHold(int nelem) {
    nelem = nelem < 0 ? 0 : nelem;
    waitSend(divUp(nelem, EltPerLine) * sizeof(ncclLLFifoLine));
    int left = nelem - tid * EltPerLine;
    int offset = tid;
    const int eltPerTrip = nthreads * EltPerLine;
    while (left > 0) {
      uint64_t v = readLL(offset, 0);
      storeLL(sendPtr(0) + offset, v, sendFlag(0));
      left -= eltPerTrip;
      offset += nthreads;
    }
    incRecv(0);  // the next receive reads the next slot; its head and this one's are posted by recvHeldReduce3Copy
    incSend(0, offset);
  }

  // Receives the input of the rank two places back (forwarded by the previous rank), reads the previous rank's input
  // again from the slot recvSendHold kept, and adds the three in one order fixed by ring position (input of position
  // 0, then 1, then 2), so every rank computes the same bits: pos is this rank's ring index. Then frees both slots.
  __device__ void recvHeldReduce3Copy(intptr_t inpIx, intptr_t outIx, int nelem, int pos, bool postOp) {
    nelem = nelem < 0 ? 0 : nelem;
    T* srcElts = userBufs[Input] + inpIx + tid * EltPerLine;
    T* dstElts = userBufs[Output] + outIx + tid * EltPerLine;
    union ncclLLFifoLine* held = recvBuff[0] + ((recvStep[0] - 1) % NCCL_STEPS) * stepLines;
    const uint32_t heldFlag = NCCL_LL_FLAG(recvStep[0]);  // the flag of step recvStep[0] - 1
    int left = nelem - tid * EltPerLine;
    int offset = tid;
    const int eltPerTrip = nthreads * EltPerLine;
    while (left > 0) {
      int eltInLine = EltPerLine < left ? EltPerLine : left;
      DataLoader dl;
      dl.loadBegin(srcElts, eltInLine);
      uint64_t two = readLL(offset, 0);  // input of position pos - 2
      uint64_t one;                      // input of position pos - 1, still in the held slot
      {
        union ncclLLFifoLine* src = held + offset;
        uint32_t d1, f1, d2, f2;
        int spins = 0;
        do {
          asm volatile("ld.volatile.global.v4.u32 {%0,%1,%2,%3}, [%4];"
                       : "=r"(d1), "=r"(f1), "=r"(d2), "=r"(f2)
                       : "l"(&src->i4)
                       : "memory");
          if (checkAbort(abort, 1, spins)) break;
        } while (f1 != heldFlag || f2 != heldFlag);
        one = d1 + (((uint64_t)d2) << 32);
      }
      uint64_t own = applyPreOp(redOp, dl.loadFinish());
      uint64_t r = pos == 0 ? applyReduce(redOp, applyReduce(redOp, own, two), one)    // (v0 + v1) + v2
                 : pos == 1 ? applyReduce(redOp, applyReduce(redOp, one, own), two)    // (v0 + v1) + v2
                            : applyReduce(redOp, applyReduce(redOp, two, one), own);   // (v0 + v1) + v2
      if (postOp) r = applyPostOp(redOp, r);
      storeData(dstElts, r, eltInLine);
      srcElts += eltPerTrip;
      dstElts += eltPerTrip;
      left -= eltPerTrip;
      offset += nthreads;
    }
    incRecv(0);
    postRecv();  // the held slot
    postRecv();  // this one
  }
};
