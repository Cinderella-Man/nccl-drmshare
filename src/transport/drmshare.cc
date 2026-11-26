/*************************************************************************
 * DRMShare transport for NCCL (the nccl-drmshare fork; not part of NVIDIA's NCCL).
 *
 * Between two GPUs of one process that CUDA cannot pair (CUDA peer access refused, e.g. a Tesla V100 and an RTX 3090),
 * with DRMShare's nvidia-drm (peer_vidmem_dmabuf=1). Modelled on the P2P transport's copy-engine mode
 * (NCCL_P2P_USE_CUDA_MEMCPY), Simple protocol only:
 *   - the receiver's Simple buffer is Vulkan memory exported twice: as a dma-buf (the sender's Vulkan imports it through
 *     DRMShare) and as an opaque fd (the receiver's CUDA maps it for NCCL's kernel);
 *   - the sender's kernel writes into a local Simple buffer (Vulkan memory that CUDA maps); the sender's proxy copies
 *     each step across with the sender GPU's copy engine (Vulkan), waits for the fence, and then raises the receiver's
 *     tail in pinned host memory, which the receiver's kernel polls. The receiver has no proxy.
 *   - LL and LL128 are not carried (their flags live in the data lines, and a copy engine does not order its writes):
 *     the fork's NCCL_DRMSHARE_SPLIT_BYTES companion takes small collectives, and the network lane is Simple only.
 * No CUDA call in the proxy's progress loop (a CUDA call there can wait on a driver lock that the program's own thread
 * holds during a lazy module load, while NCCL's kernel waits for this proxy).
 * Enabled with NCCL_DRMSHARE_TRANSPORT=1 (and NCCL_DRMSHARE_SPLIT_BYTES for the companion). One process only in this version.
 *
 * SPDX-License-Identifier: Apache-2.0 (as NCCL)
 *************************************************************************/

#include "comm.h"
#include "transport.h"
#include "checks.h"
#include "utils.h"
#include "proxy.h"
#include "cudawrap.h"

#include <vulkan/vulkan.h>
#include <unistd.h>
#include <cstdlib>
#include <cstring>
#include <map>
#include <mutex>
#include <string>
#include <vector>

NCCL_PARAM(DrmshareTransport, "DRMSHARE_TRANSPORT", 0);

namespace {

// ------------------------------------------------------------ Vulkan, one device per GPU
// A copy lane: one Vulkan queue and the lock for submitting to it (two lanes may share one queue, and then one lock).
struct DrmshareLane {
  VkQueue q{};
  uint32_t qf = UINT32_MAX, index = 0;
  std::mutex* lock = nullptr;
};

struct DrmshareGpu {
  int cudaDev = -1;
  VkPhysicalDevice pd{};
  VkDevice dev{};
  // [0] push copies, [1] pull copies. With NCCL_DRMSHARE_NOREAD one GPU does both directions (it pushes its own data and
  // pulls the other's); on one queue the two run in turn and each direction gets half (1.43 GB/s against 2.68 GB/s on
  // the V100 + RTX 3090), so the pull lane is a second queue: the transfer family's second one, else a compute queue.
  DrmshareLane lanes[2];
  bool foreign = false;  // VK_EXT_queue_family_foreign enabled (the release ordering)
  std::mutex locks[2];
  VkPhysicalDeviceMemoryProperties mp{};
  PFN_vkGetMemoryFdKHR getFd{};
  PFN_vkGetMemoryFdPropertiesKHR getFdProps{};
};

struct DrmshareMem {
  VkBuffer b{};
  VkDeviceMemory m{};
  VkDeviceSize size = 0, allocSize = 0;
  bool dedicated = false;
};

std::mutex g_mu;
VkInstance g_inst{};
bool g_instTried = false;
std::map<int, DrmshareGpu*> g_gpus;

VkInstance drmshareInstance() {
  // g_mu held
  if (!g_instTried) {
    g_instTried = true;
    VkApplicationInfo ai{VK_STRUCTURE_TYPE_APPLICATION_INFO};
    ai.apiVersion = VK_API_VERSION_1_2;
    ai.pApplicationName = "nccl-drmshare";
    VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
    ici.pApplicationInfo = &ai;
    if (vkCreateInstance(&ici, nullptr, &g_inst) != VK_SUCCESS) g_inst = VK_NULL_HANDLE;
  }
  return g_inst;
}

// The Vulkan device of CUDA device `dev` (same UUID), with one transfer-only queue (the copy engine) when there is one.
DrmshareGpu* drmshareGpu(int dev) {
  std::lock_guard<std::mutex> lk(g_mu);
  auto it = g_gpus.find(dev);
  if (it != g_gpus.end()) return it->second;
  DrmshareGpu* g = nullptr;
  VkInstance inst = drmshareInstance();
  cudaDeviceProp prop;
  if (inst && cudaGetDeviceProperties(&prop, dev) == cudaSuccess) {
    uint32_t n = 0;
    vkEnumeratePhysicalDevices(inst, &n, nullptr);
    std::vector<VkPhysicalDevice> all(n);
    vkEnumeratePhysicalDevices(inst, &n, all.data());
    for (auto pd : all) {
      VkPhysicalDeviceIDProperties id{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ID_PROPERTIES};
      VkPhysicalDeviceProperties2 p2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2};
      p2.pNext = &id;
      vkGetPhysicalDeviceProperties2(pd, &p2);
      if (memcmp(id.deviceUUID, prop.uuid.bytes, 16) != 0) continue;
      g = new DrmshareGpu;
      g->cudaDev = dev;
      g->pd = pd;
      vkGetPhysicalDeviceMemoryProperties(pd, &g->mp);
      uint32_t nq = 0;
      vkGetPhysicalDeviceQueueFamilyProperties(pd, &nq, nullptr);
      std::vector<VkQueueFamilyProperties> qfs(nq);
      vkGetPhysicalDeviceQueueFamilyProperties(pd, &nq, qfs.data());
      uint32_t tf = UINT32_MAX, cf = UINT32_MAX;  // transfer-only family (the copy engines), a compute family
      for (uint32_t i = 0; i < nq && tf == UINT32_MAX; i++)
        if ((qfs[i].queueFlags & VK_QUEUE_TRANSFER_BIT) && !(qfs[i].queueFlags & (VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT)))
          tf = i;
      for (uint32_t i = 0; i < nq && cf == UINT32_MAX; i++)
        if ((qfs[i].queueFlags & VK_QUEUE_COMPUTE_BIT) && !(qfs[i].queueFlags & VK_QUEUE_GRAPHICS_BIT) && i != tf) cf = i;
      for (uint32_t i = 0; i < nq && tf == UINT32_MAX; i++)
        if (qfs[i].queueFlags & (VK_QUEUE_TRANSFER_BIT | VK_QUEUE_COMPUTE_BIT | VK_QUEUE_GRAPHICS_BIT)) tf = i;
      const char* one = getenv("NCCL_DRMSHARE_ONE_QUEUE");  // 1: both lanes on one queue (the version before 2026-11-26 20:00)
      bool oneQueue = one && atoi(one) == 1;
      g->lanes[0].qf = tf;
      g->lanes[0].index = 0;
      g->lanes[0].lock = &g->locks[0];
      g->lanes[1] = g->lanes[0];
      const char* pq = getenv("NCCL_DRMSHARE_PULL_QUEUE");  // "compute": the pull lane on a compute queue
      bool pullCompute = pq && strcmp(pq, "compute") == 0 && cf != UINT32_MAX;
      if (!oneQueue && pullCompute) {
        g->lanes[1].qf = cf;
        g->lanes[1].lock = &g->locks[1];
      } else if (!oneQueue && tf != UINT32_MAX && qfs[tf].queueCount >= 2) {
        g->lanes[1].index = 1;
        g->lanes[1].lock = &g->locks[1];
      } else if (!oneQueue && cf != UINT32_MAX) {
        g->lanes[1].qf = cf;
        g->lanes[1].lock = &g->locks[1];
      }
      float prio[2] = {1, 1};
      VkDeviceQueueCreateInfo qci[2] = {{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO}, {VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO}};
      uint32_t nqci = 1;
      qci[0].queueFamilyIndex = tf;
      qci[0].queueCount = (g->lanes[1].qf == tf && g->lanes[1].index == 1) ? 2 : 1;
      qci[0].pQueuePriorities = prio;
      if (g->lanes[1].qf != tf) {
        qci[1].queueFamilyIndex = g->lanes[1].qf;
        qci[1].queueCount = 1;
        qci[1].pQueuePriorities = prio;
        nqci = 2;
      }
      const char* ext[3] = {"VK_KHR_external_memory_fd", "VK_EXT_external_memory_dma_buf", "VK_EXT_queue_family_foreign"};
      uint32_t ne = 0;
      vkEnumerateDeviceExtensionProperties(pd, nullptr, &ne, nullptr);
      std::vector<VkExtensionProperties> eps(ne);
      vkEnumerateDeviceExtensionProperties(pd, nullptr, &ne, eps.data());
      for (auto& e : eps)
        if (strcmp(e.extensionName, VK_EXT_QUEUE_FAMILY_FOREIGN_EXTENSION_NAME) == 0) g->foreign = true;
      VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
      dci.queueCreateInfoCount = nqci;
      dci.pQueueCreateInfos = qci;
      dci.enabledExtensionCount = g->foreign ? 3 : 2;
      dci.ppEnabledExtensionNames = ext;
      if (tf == UINT32_MAX || vkCreateDevice(pd, &dci, nullptr, &g->dev) != VK_SUCCESS) {
        delete g;
        g = nullptr;
        break;
      }
      for (auto& l : g->lanes) vkGetDeviceQueue(g->dev, l.qf, l.index, &l.q);
      g->getFd = (PFN_vkGetMemoryFdKHR)vkGetDeviceProcAddr(g->dev, "vkGetMemoryFdKHR");
      g->getFdProps = (PFN_vkGetMemoryFdPropertiesKHR)vkGetDeviceProcAddr(g->dev, "vkGetMemoryFdPropertiesKHR");
      INFO(NCCL_INIT, "DRMShare: CUDA device %d = Vulkan %s, copy queues: push family %u #%u, pull family %u #%u%s%s", dev,
           p2.properties.deviceName, g->lanes[0].qf, g->lanes[0].index, g->lanes[1].qf, g->lanes[1].index,
           g->lanes[1].lock == g->lanes[0].lock ? " (one queue)" : "", g->foreign ? ", foreign queue family" : "");
      break;
    }
  }
  if (g == nullptr) WARN("DRMShare: no Vulkan device for CUDA device %d", dev);
  g_gpus[dev] = g;
  return g;
}

uint32_t pickType(DrmshareGpu* g, uint32_t bits) {
  for (uint32_t i = 0; i < g->mp.memoryTypeCount; i++)
    if ((bits & (1u << i)) && (g->mp.memoryTypes[i].propertyFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) &&
        !(g->mp.memoryTypes[i].propertyFlags & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT))
      return i;
  for (uint32_t i = 0; i < g->mp.memoryTypeCount; i++)
    if ((bits & (1u << i)) && (g->mp.memoryTypes[i].propertyFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)) return i;
  return UINT32_MAX;
}

void freeMem(DrmshareGpu* g, DrmshareMem& m) {
  if (m.b) vkDestroyBuffer(g->dev, m.b, nullptr);
  if (m.m) vkFreeMemory(g->dev, m.m, nullptr);
  m = DrmshareMem{};
}

VkResult makeBuffer(DrmshareGpu* g, VkDeviceSize size, VkExternalMemoryHandleTypeFlags types, VkBuffer* b) {
  VkExternalMemoryBufferCreateInfo ext{VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO};
  ext.handleTypes = types;
  VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
  bci.pNext = &ext;
  bci.size = size;
  bci.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
  return vkCreateBuffer(g->dev, &bci, nullptr, b);
}

// Video memory exportable as `types`.
VkResult allocExportable(DrmshareGpu* g, VkDeviceSize size, VkExternalMemoryHandleTypeFlags types, DrmshareMem& out) {
  out = DrmshareMem{};
  VkResult r = makeBuffer(g, size, types, &out.b);
  if (r != VK_SUCCESS) return r;
  VkMemoryDedicatedRequirements dr{VK_STRUCTURE_TYPE_MEMORY_DEDICATED_REQUIREMENTS};
  VkMemoryRequirements2 req2{VK_STRUCTURE_TYPE_MEMORY_REQUIREMENTS_2};
  req2.pNext = &dr;
  VkBufferMemoryRequirementsInfo2 ri{VK_STRUCTURE_TYPE_BUFFER_MEMORY_REQUIREMENTS_INFO_2};
  ri.buffer = out.b;
  vkGetBufferMemoryRequirements2(g->dev, &ri, &req2);
  uint32_t type = pickType(g, req2.memoryRequirements.memoryTypeBits);
  if (type == UINT32_MAX) {
    freeMem(g, out);
    return VK_ERROR_FEATURE_NOT_PRESENT;
  }
  VkExportMemoryAllocateInfo exp{VK_STRUCTURE_TYPE_EXPORT_MEMORY_ALLOCATE_INFO};
  exp.handleTypes = types;
  VkMemoryDedicatedAllocateInfo ded{VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO};
  ded.buffer = out.b;
  out.dedicated = dr.requiresDedicatedAllocation;
  if (out.dedicated) exp.pNext = &ded;
  VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
  mai.pNext = &exp;
  mai.allocationSize = req2.memoryRequirements.size;
  mai.memoryTypeIndex = type;
  r = vkAllocateMemory(g->dev, &mai, nullptr, &out.m);
  if (r == VK_SUCCESS) r = vkBindBufferMemory(g->dev, out.b, out.m, 0);
  if (r != VK_SUCCESS) {
    freeMem(g, out);
    return r;
  }
  out.size = size;
  out.allocSize = mai.allocationSize;
  return VK_SUCCESS;
}

VkResult exportFd(DrmshareGpu* g, const DrmshareMem& m, VkExternalMemoryHandleTypeFlagBits type, int* fd) {
  VkMemoryGetFdInfoKHR gfi{VK_STRUCTURE_TYPE_MEMORY_GET_FD_INFO_KHR};
  gfi.memory = m.m;
  gfi.handleType = type;
  *fd = -1;
  return g->getFd(g->dev, &gfi, fd);
}

// Imports the dma-buf `fd` (memory of another GPU, through DRMShare). The driver owns fd on success; closed otherwise.
VkResult importDmaBuf(DrmshareGpu* g, int fd, VkDeviceSize size, DrmshareMem& out) {
  out = DrmshareMem{};
  VkMemoryFdPropertiesKHR fdp{VK_STRUCTURE_TYPE_MEMORY_FD_PROPERTIES_KHR};
  VkResult r = g->getFdProps(g->dev, VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT, fd, &fdp);
  if (r == VK_SUCCESS) r = makeBuffer(g, size, VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT, &out.b);
  if (r != VK_SUCCESS) {
    close(fd);
    return r;
  }
  VkMemoryRequirements req;
  vkGetBufferMemoryRequirements(g->dev, out.b, &req);
  uint32_t bits = req.memoryTypeBits & fdp.memoryTypeBits;
  if (!bits) {
    freeMem(g, out);
    close(fd);
    return VK_ERROR_INVALID_EXTERNAL_HANDLE;  // "no common memory type": the stock nvidia-drm
  }
  VkImportMemoryFdInfoKHR imp{VK_STRUCTURE_TYPE_IMPORT_MEMORY_FD_INFO_KHR};
  imp.handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT;
  imp.fd = fd;
  VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
  mai.pNext = &imp;
  mai.allocationSize = req.size > size ? req.size : size;
  mai.memoryTypeIndex = (uint32_t)__builtin_ctz(bits);
  r = vkAllocateMemory(g->dev, &mai, nullptr, &out.m);
  if (r != VK_SUCCESS) {
    vkDestroyBuffer(g->dev, out.b, nullptr);
    out = DrmshareMem{};
    close(fd);
    return r;
  }
  r = vkBindBufferMemory(g->dev, out.b, out.m, 0);
  if (r != VK_SUCCESS) {
    freeMem(g, out);
    return r;
  }
  out.size = size;
  out.allocSize = mai.allocationSize;
  return VK_SUCCESS;
}

// CUDA (current device) maps Vulkan memory through an opaque fd; CUDA owns fd on success.
ncclResult_t cudaMapVk(DrmshareGpu* g, const DrmshareMem& m, cudaExternalMemory_t* ext, void** ptr) {
  int fd = -1;
  if (exportFd(g, m, VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT, &fd) != VK_SUCCESS) return ncclSystemError;
  cudaExternalMemoryHandleDesc d;
  memset(&d, 0, sizeof d);
  d.type = cudaExternalMemoryHandleTypeOpaqueFd;
  d.handle.fd = fd;
  d.size = m.allocSize;
  d.flags = m.dedicated ? cudaExternalMemoryDedicated : 0;
  if (cudaImportExternalMemory(ext, &d) != cudaSuccess) {
    close(fd);
    return ncclUnhandledCudaError;
  }
  cudaExternalMemoryBufferDesc bd;
  memset(&bd, 0, sizeof bd);
  bd.offset = 0;
  bd.size = m.size;
  if (cudaExternalMemoryGetMappedBuffer(ptr, *ext, &bd) != cudaSuccess) {
    cudaDestroyExternalMemory(*ext);
    *ext = nullptr;
    return ncclUnhandledCudaError;
  }
  return ncclSuccess;
}

// ------------------------------------------------------------ shared state (one process: plain pointers)
struct drmshareShared {  // pinned host memory: sendMem.head (receiver's kernel -> sender's kernel), recvMem.tail (sender's
  struct ncclSendMem sendMem;  //   proxy -> receiver's kernel)
  struct ncclRecvMem recvMem;
};

struct drmshareRecvBuff {  // receiver side, lives until recvFree
  DrmshareGpu* gpu = nullptr;
  DrmshareMem mem;                  // dma-buf (pushed into by the sender) + opaque fd (CUDA)
  cudaExternalMemory_t ext = nullptr;
  void* devPtr = nullptr;       // NCCL's Simple receive buffer for the receiver's kernel
};

// Push: the sender's proxy copies into the receiver's memory, then reads 4 bytes back from it (a PCIe read does not pass
// earlier writes, even with relaxed ordering on: the role of GPUDirect's flush), then raises the receiver's tail.
// Pull: for a receiver whose memory must not be read across (NCCL_DRMSHARE_NOREAD, e.g. the Tesla V100 behind an AMD
// chipset: DRMShare's stress campaign, S4), the receiver's proxy copies from the sender's buffer with its own copy
// engine; its reads complete only with the data, and its own fence covers its local writes.
enum { DRMSHARE_PUSH = 1, DRMSHARE_PULL = 2 };

// How a step is known to have landed before the receiver's tail is raised (NCCL_DRMSHARE_ORDER):
//   release (default since 2026-11-26): every connection pushes (no memory is read across), each copy followed by a
//            release of the destination range to the foreign queue family (VK_EXT_queue_family_foreign; else
//            VK_QUEUE_FAMILY_EXTERNAL), the Vulkan way of handing memory to another device. It passed the back-to-back
//            stale test (0 wrong in 42 000 all-reduces where `none` gave 79 424) and llama.cpp's perplexity, at 98 % of
//            the raw speed;
//   readback: push with a 4-byte read-back, pull into a NOREAD receiver (above): slower (one GPU does both
//            directions when a card may not be read);
//   none: push and nothing else (the first version: can raise the tail early; for the reproducer only).
enum { DRMSHARE_ORDER_READBACK = 0, DRMSHARE_ORDER_RELEASE = 1, DRMSHARE_ORDER_NONE = 2 };
int drmshareOrder() {
  static int order = -1;
  if (order < 0) {
    const char* o = getenv("NCCL_DRMSHARE_ORDER");
    order = (o && strcmp(o, "readback") == 0) ? DRMSHARE_ORDER_READBACK
            : (o && strcmp(o, "none") == 0)     ? DRMSHARE_ORDER_NONE
                                                : DRMSHARE_ORDER_RELEASE;
    INFO(NCCL_INIT, "DRMShare: ordering %s", order == DRMSHARE_ORDER_RELEASE ? "release: every connection pushes, each copy released to the foreign queue family"
                                       : order == DRMSHARE_ORDER_READBACK ? "readback: push with a read-back, pull into a NCCL_DRMSHARE_NOREAD card"
                                                                          : "none: every connection pushes, nothing after the copy (unsafe)");
  }
  return order;
}

struct drmshareCopier {  // the proxy side that copies (the sender's when pushing, the receiver's when pulling)
  DrmshareGpu* gpu = nullptr;
  DrmshareLane* lane = nullptr;     // gpu->lanes[0] when pushing, [1] when pulling (copierInit)
  DrmshareMem src, dst;             // one of them imported through DRMShare
  DrmshareMem scratch;              // push: the read-back target
  VkDeviceSize dstOff = 0, srcOff = 0;
  struct ncclRecvMem* posted = nullptr;  // the sender's kernel posts its tail / sizes here (pinned)
  struct drmshareShared* shared = nullptr;   // pinned: head (receiver's kernel) and tail (raised after each copy)
  int mode = 0;
  VkCommandPool pool{};
  VkCommandBuffer cbs[NCCL_STEPS]{};
  VkFence fences[NCCL_STEPS]{};
  uint64_t step = 0;
};

struct drmshareProxyBase {  // what the progress loop finds in connection->transportResources (both proxies)
  drmshareCopier* copier = nullptr;
};

struct drmshareSendProxy : drmshareProxyBase {  // the sender's proxy: owns the sender's buffer and the pinned control memory
  DrmshareGpu* gpu = nullptr;
  DrmshareMem local;                // the sender's Simple buffer (dma-buf for a pulling receiver + opaque fd for CUDA)
  cudaExternalMemory_t ext = nullptr;
  void* devPtr = nullptr;       // for the sender's kernel
  struct ncclRecvMem* ceRecvMem = nullptr;  // pinned: the sender's kernel posts tail / connFifo here
  struct drmshareShared* shared = nullptr;      // pinned: head and the receiver's tail
  size_t buffSize = 0;          // the copier (push mode) is in drmshareProxyBase
};

struct drmshareRecvProxy : drmshareProxyBase {  // the receiver's proxy (pull mode only)
};

struct drmshareConnectInfo {  // CONNECT_SIZE bytes at most
  uint64_t magic;
  int mode;                   // recv -> send: DRMSHARE_PUSH or DRMSHARE_PULL
  int fd;                     // recv -> send (push): the receive buffer; send -> recv: the send buffer (pull)
  uint64_t size;
  struct drmshareShared* shared;  // send -> recv
  struct ncclRecvMem* posted; // send -> recv (pull): where the sender's kernel posts steps
};
static_assert(sizeof(drmshareConnectInfo) <= CONNECT_SIZE, "DRMShare connect info too large");
const uint64_t DRMSHARE_MAGIC = 0x44524d5354524e53ull;  // "DRMSTRNS"

struct drmshareSendResources {
  drmshareSendProxy* proxy = nullptr;
};
struct drmshareRecvResources {
  drmshareRecvBuff* buff = nullptr;
  struct drmshareShared* shared = nullptr;
  int mode = DRMSHARE_PUSH;
};

bool drmshareNoRead(int cudaDev) {
  const char* nr = getenv("NCCL_DRMSHARE_NOREAD");
  if (nr == nullptr || nr[0] == 0) return false;
  char bus[32] = "";
  if (cudaDeviceGetPCIBusId(bus, sizeof bus, cudaDev) != cudaSuccess) return false;
  return strcasestr(bus, nr) != nullptr;
}

ncclResult_t copierInit(drmshareCopier* c) {
  c->lane = &c->gpu->lanes[c->mode == DRMSHARE_PULL ? 1 : 0];
  VkCommandPoolCreateInfo cpi{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
  cpi.queueFamilyIndex = c->lane->qf;
  cpi.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
  if (vkCreateCommandPool(c->gpu->dev, &cpi, nullptr, &c->pool) != VK_SUCCESS) return ncclSystemError;
  VkCommandBufferAllocateInfo ai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
  ai.commandPool = c->pool;
  ai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
  ai.commandBufferCount = NCCL_STEPS;
  if (vkAllocateCommandBuffers(c->gpu->dev, &ai, c->cbs) != VK_SUCCESS) return ncclSystemError;
  for (int i = 0; i < NCCL_STEPS; i++) {
    VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
    if (vkCreateFence(c->gpu->dev, &fci, nullptr, &c->fences[i]) != VK_SUCCESS) return ncclSystemError;
  }
  if (c->mode == DRMSHARE_PUSH) {
    VkResult r = makeBuffer(c->gpu, 256, 0, &c->scratch.b);
    if (r != VK_SUCCESS) return ncclSystemError;
    VkMemoryRequirements req;
    vkGetBufferMemoryRequirements(c->gpu->dev, c->scratch.b, &req);
    VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    mai.allocationSize = req.size;
    mai.memoryTypeIndex = pickType(c->gpu, req.memoryTypeBits);
    if (vkAllocateMemory(c->gpu->dev, &mai, nullptr, &c->scratch.m) != VK_SUCCESS ||
        vkBindBufferMemory(c->gpu->dev, c->scratch.b, c->scratch.m, 0) != VK_SUCCESS)
      return ncclSystemError;
  }
  return ncclSuccess;
}

// src and dst borrowed (freed by their owners) except the one imported through DRMShare: `importedDst` says which
void copierFree(drmshareCopier* c, bool importedDst) {
  if (c == nullptr) return;
  if (c->gpu) {
    if (c->lane) {
      std::lock_guard<std::mutex> lk(*c->lane->lock);
      vkQueueWaitIdle(c->lane->q);
    }
    for (int i = 0; i < NCCL_STEPS; i++)
      if (c->fences[i]) vkDestroyFence(c->gpu->dev, c->fences[i], nullptr);
    if (c->pool) vkDestroyCommandPool(c->gpu->dev, c->pool, nullptr);
    freeMem(c->gpu, importedDst ? c->dst : c->src);
    freeMem(c->gpu, c->scratch);
  }
  delete c;
}

// One step across: copy slot `slot` (size bytes), then (push) read 4 bytes back from the destination.
ncclResult_t copierSubmit(drmshareCopier* c, int slot, int stepSize, int size) {
  VkCommandBuffer cb = c->cbs[slot];
  vkResetCommandBuffer(cb, 0);
  vkResetFences(c->gpu->dev, 1, &c->fences[slot]);
  VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
  bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
  vkBeginCommandBuffer(cb, &bi);
  if (size > 0) {
    VkDeviceSize off = (VkDeviceSize)slot * stepSize;
    VkBufferCopy cp{c->srcOff + off, c->dstOff + off, (VkDeviceSize)size};
    bool release = c->mode == DRMSHARE_PUSH && drmshareOrder() == DRMSHARE_ORDER_RELEASE;
    VkBufferMemoryBarrier own{VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER};
    own.buffer = c->dst.b;
    own.offset = c->dstOff + off;
    own.size = (VkDeviceSize)size;
    uint32_t other = c->gpu->foreign ? VK_QUEUE_FAMILY_FOREIGN_EXT : VK_QUEUE_FAMILY_EXTERNAL;
    if (release) {  // acquire the destination range from the other device, copy, release it back
      own.srcAccessMask = 0;
      own.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
      own.srcQueueFamilyIndex = other;
      own.dstQueueFamilyIndex = c->lane->qf;
      vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 1, &own, 0,
                           nullptr);
    }
    vkCmdCopyBuffer(cb, c->src.b, c->dst.b, 1, &cp);
    if (release) {
      own.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
      own.dstAccessMask = 0;
      own.srcQueueFamilyIndex = c->lane->qf;
      own.dstQueueFamilyIndex = other;
      vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, 0, 0, nullptr, 1, &own,
                           0, nullptr);
    }
    if (c->mode == DRMSHARE_PUSH && drmshareOrder() == DRMSHARE_ORDER_READBACK) {
      VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
      mb.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
      mb.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
      vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1, &mb, 0, nullptr, 0,
                           nullptr);
      VkDeviceSize n = size < 4 ? (VkDeviceSize)size : 4;
      VkBufferCopy rb{c->dstOff + off + size - n, 0, n};
      vkCmdCopyBuffer(cb, c->dst.b, c->scratch.b, 1, &rb);
    }
  }
  vkEndCommandBuffer(cb);
  VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
  si.commandBufferCount = 1;
  si.pCommandBuffers = &cb;
  VkResult r;
  {
    std::lock_guard<std::mutex> lk(*c->lane->lock);
    r = vkQueueSubmit(c->lane->q, 1, &si, c->fences[slot]);
  }
  if (r != VK_SUCCESS) {
    WARN("DRMShare: vkQueueSubmit: VkResult %d", (int)r);
    return ncclSystemError;
  }
  return ncclSuccess;
}

// The progress loop (both modes): like p2pSendProxyProgress in copy-engine mode. No CUDA call here.
ncclResult_t copierProgress(struct ncclProxyState* proxyState, struct ncclProxyArgs* args) {
  if (args->state == ncclProxyOpReady) {
    for (int s = 0; s < args->nsubs; s++) {
      struct ncclProxySubArgs* sub = args->subs + s;
      drmshareCopier* c = ((drmshareProxyBase*)sub->connection->transportResources)->copier;
      sub->base = ROUNDUP(c->step, args->chunkSteps);
      sub->posted = sub->transmitted = sub->done = 0;
    }
    args->state = ncclProxyOpProgress;
  }
  args->idle = 1;
  if (args->state == ncclProxyOpProgress) {
    int proto = args->protocol;
    int stepSize = proxyState->buffSizes[proto] / NCCL_STEPS;
    for (int s = 0; s < args->nsubs; s++) {
      struct ncclProxySubArgs* sub = args->subs + s;
      drmshareCopier* c = ((drmshareProxyBase*)sub->connection->transportResources)->copier;
      if (proto != NCCL_PROTO_SIMPLE) {
        WARN("DRMShare: protocol %d is not carried (Simple only); NCCL_DRMSHARE_NET_SIMPLE must be on", proto);
        return ncclInternalError;
      }
      if (sub->transmitted < sub->done + NCCL_STEPS && sub->transmitted < sub->nsteps) {
        int buffSlot = (sub->base + sub->transmitted) % NCCL_STEPS;
        volatile struct ncclConnFifo* connFifo = c->posted->connFifo;
        volatile uint64_t* postedTail = &c->posted->tail;
        if (*postedTail > sub->base + sub->transmitted) {  // the sender's kernel has posted this step
          NCCLCHECK(copierSubmit(c, buffSlot, stepSize, connFifo[buffSlot].size));
          sub->transmitted += args->sliceSteps;
          args->idle = 0;
        }
      }
      if (sub->done < sub->transmitted) {
        int buffSlot = (sub->base + sub->done) % NCCL_STEPS;
        VkResult r = vkGetFenceStatus(c->gpu->dev, c->fences[buffSlot]);
        if (r == VK_SUCCESS) {
          sub->done += args->sliceSteps;
          __sync_synchronize();
          c->shared->recvMem.tail = sub->base + sub->done;  // the receiver's kernel polls this
          args->idle = 0;
        } else if (r != VK_NOT_READY) {
          WARN("DRMShare: fence: VkResult %d", (int)r);
          return ncclSystemError;
        }
        if (sub->done == sub->nsteps) {
          c->step = sub->base + sub->nsteps;
          args->done++;
        }
      }
    }
    if (args->done == args->nsubs) args->state = ncclProxyOpNone;
  }
  return ncclSuccess;
}

}  // namespace

// ------------------------------------------------------------ transport functions
static ncclResult_t drmshareCanConnect(int* ret, struct ncclComm* comm, struct ncclTopoGraph* graph,
                                   struct ncclPeerInfo* info1, struct ncclPeerInfo* info2) {
  *ret = 0;
  if (ncclParamDrmshareTransport() == 0) return ncclSuccess;
  if (info1->hostHash != info2->hostHash || info1->pidHash != info2->pidHash) return ncclSuccess;  // one process
  if (info1->cudaDev == info2->cudaDev) return ncclSuccess;
  *ret = 1;
  return ncclSuccess;
}

// Sender: its proxy allocates the local buffer and the pinned control memory; the peer gets the shared head/tail, the
// posted-steps memory and (for pulling) the send buffer as a dma-buf.
static ncclResult_t drmshareSendSetup(struct ncclComm* comm, struct ncclTopoGraph* graph, struct ncclPeerInfo* myInfo,
                                  struct ncclPeerInfo* peerInfo, struct ncclConnect* connectInfo,
                                  struct ncclConnector* send, int channelId, int connIndex) {
  drmshareSendResources* res = new drmshareSendResources;
  send->transportResources = res;
  NCCLCHECK(ncclProxyConnect(comm, TRANSPORT_DRMSHARE, 1, myInfo->rank, &send->proxyConn));
  NCCLCHECK(ncclProxyCallBlocking(comm, &send->proxyConn, ncclProxyMsgSetup, NULL, 0, &res->proxy, sizeof(void*)));
  drmshareSendProxy* p = res->proxy;
  drmshareConnectInfo* info = (drmshareConnectInfo*)connectInfo;
  memset(info, 0, sizeof *info);
  info->magic = DRMSHARE_MAGIC;
  info->shared = p->shared;
  info->posted = p->ceRecvMem;
  info->size = p->buffSize;
  if (exportFd(p->gpu, p->local, VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT, &info->fd) != VK_SUCCESS) info->fd = -1;
  INFO(NCCL_INIT | NCCL_P2P, "Channel %02d/%d : %d[%d] -> %d[%d] via DRM (Vulkan copy engine, DRMShare)", channelId,
       connIndex, myInfo->rank, myInfo->cudaDev, peerInfo->rank, peerInfo->cudaDev);
  return ncclSuccess;
}

// Receiver: the Simple buffer as Vulkan memory (dma-buf for a pushing sender, opaque fd for CUDA).
static ncclResult_t drmshareRecvSetup(struct ncclComm* comm, struct ncclTopoGraph* graph, struct ncclPeerInfo* myInfo,
                                  struct ncclPeerInfo* peerInfo, struct ncclConnect* connectInfo,
                                  struct ncclConnector* recv, int channelId, int connIndex) {
  drmshareRecvResources* res = new drmshareRecvResources;
  recv->transportResources = res;
  drmshareRecvBuff* b = new drmshareRecvBuff;
  res->buff = b;
  res->mode = (drmshareOrder() == DRMSHARE_ORDER_READBACK && drmshareNoRead(myInfo->cudaDev)) ? DRMSHARE_PULL : DRMSHARE_PUSH;
  b->gpu = drmshareGpu(myInfo->cudaDev);
  if (b->gpu == nullptr) return ncclSystemError;
  size_t size = comm->buffSizes[NCCL_PROTO_SIMPLE];
  VkResult vr = allocExportable(b->gpu, size,
                                VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT | VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT,
                                b->mem);
  if (vr != VK_SUCCESS) {
    WARN("DRMShare: receive buffer (%zu bytes) on CUDA device %d: VkResult %d", size, myInfo->cudaDev, (int)vr);
    return ncclSystemError;
  }
  NCCLCHECK(cudaMapVk(b->gpu, b->mem, &b->ext, &b->devPtr));
  drmshareConnectInfo* info = (drmshareConnectInfo*)connectInfo;
  memset(info, 0, sizeof *info);
  info->magic = DRMSHARE_MAGIC;
  info->mode = res->mode;
  info->fd = -1;
  info->size = size;
  if (res->mode == DRMSHARE_PUSH &&
      exportFd(b->gpu, b->mem, VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT, &info->fd) != VK_SUCCESS)
    return ncclSystemError;
  if (res->mode == DRMSHARE_PULL) {
    NCCLCHECK(ncclProxyConnect(comm, TRANSPORT_DRMSHARE, 0, myInfo->rank, &recv->proxyConn));
    INFO(NCCL_INIT, "DRMShare: CUDA device %d pulls (NCCL_DRMSHARE_NOREAD: its memory is never read across)", myInfo->cudaDev);
  }
  return ncclSuccess;
}

static ncclResult_t drmshareSendConnect(struct ncclComm* comm, struct ncclConnect* connectInfo, int nranks, int rank,
                                    struct ncclConnector* send) {
  drmshareSendResources* res = (drmshareSendResources*)send->transportResources;
  drmshareConnectInfo* info = (drmshareConnectInfo*)connectInfo;
  if (info->magic != DRMSHARE_MAGIC) return ncclInternalError;
  drmshareSendProxy* p = res->proxy;
  send->conn.buffs[NCCL_PROTO_SIMPLE] = (char*)p->devPtr;
  send->conn.tail = &p->ceRecvMem->tail;
  send->conn.connFifo = p->ceRecvMem->connFifo;
  send->conn.head = &p->shared->sendMem.head;
  send->conn.stepSize = comm->buffSizes[NCCL_PROTO_SIMPLE] / NCCL_STEPS;
  if (info->mode == DRMSHARE_PUSH) {
    drmshareConnectInfo req = *info;
    NCCLCHECK(ncclProxyCallBlocking(comm, &send->proxyConn, ncclProxyMsgConnect, &req, sizeof(req), NULL, 0));
    send->proxyConn.proxyProgress = drmshareTransport.send.proxyProgress;
  } else {
    send->proxyConn.proxyProgress = NULL;  // the receiver's proxy pulls
  }
  return ncclSuccess;
}

static ncclResult_t drmshareRecvConnect(struct ncclComm* comm, struct ncclConnect* connectInfo, int nranks, int rank,
                                    struct ncclConnector* recv) {
  drmshareRecvResources* res = (drmshareRecvResources*)recv->transportResources;
  drmshareConnectInfo* info = (drmshareConnectInfo*)connectInfo;
  if (info->magic != DRMSHARE_MAGIC || info->shared == nullptr) return ncclInternalError;
  res->shared = info->shared;
  recv->conn.buffs[NCCL_PROTO_SIMPLE] = (char*)res->buff->devPtr;
  recv->conn.tail = &res->shared->recvMem.tail;
  recv->conn.head = &res->shared->sendMem.head;
  recv->conn.stepSize = comm->buffSizes[NCCL_PROTO_SIMPLE] / NCCL_STEPS;
  if (res->mode == DRMSHARE_PULL) {
    struct {
      drmshareConnectInfo info;
      drmshareRecvBuff* buff;
    } req = {*info, res->buff};
    NCCLCHECK(ncclProxyCallBlocking(comm, &recv->proxyConn, ncclProxyMsgConnect, &req, sizeof(req), NULL, 0));
    recv->proxyConn.proxyProgress = drmshareTransport.recv.proxyProgress;
  } else if (info->fd >= 0) {
    close(info->fd);  // the send buffer's dma-buf is only for pulling
  }
  return ncclSuccess;
}

static ncclResult_t drmshareSendFree(struct ncclComm* comm, struct ncclConnector* send) {
  delete (drmshareSendResources*)send->transportResources;
  send->transportResources = nullptr;
  return ncclSuccess;
}

static ncclResult_t drmshareRecvFree(struct ncclComm* comm, struct ncclConnector* recv) {
  drmshareRecvResources* res = (drmshareRecvResources*)recv->transportResources;
  if (res) {
    if (res->buff) {
      if (res->buff->devPtr) cudaFree(res->buff->devPtr);
      if (res->buff->ext) cudaDestroyExternalMemory(res->buff->ext);
      if (res->buff->gpu) freeMem(res->buff->gpu, res->buff->mem);
      delete res->buff;
    }
    delete res;
  }
  recv->transportResources = nullptr;
  return ncclSuccess;
}

// ------------------------------------------------------------ proxies
static ncclResult_t drmshareSendProxySetup(struct ncclProxyConnection* connection, struct ncclProxyState* proxyState,
                                       void* reqBuff, int reqSize, void* respBuff, int respSize, int* done) {
  if (respSize != sizeof(void*)) return ncclInternalError;
  drmshareSendProxy* p = new drmshareSendProxy;
  connection->transportResources = p;
  int dev = -1;
  CUDACHECK(cudaGetDevice(&dev));
  p->gpu = drmshareGpu(dev);
  if (p->gpu == nullptr) return ncclSystemError;
  p->buffSize = proxyState->buffSizes[NCCL_PROTO_SIMPLE];
  VkResult vr = allocExportable(p->gpu, p->buffSize,
                                VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT | VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT,
                                p->local);
  if (vr != VK_SUCCESS) {
    WARN("DRMShare: send buffer (%zu bytes) on CUDA device %d: VkResult %d", p->buffSize, dev, (int)vr);
    return ncclSystemError;
  }
  NCCLCHECK(cudaMapVk(p->gpu, p->local, &p->ext, &p->devPtr));
  NCCLCHECK(ncclCudaHostCalloc(&p->ceRecvMem, 1));
  NCCLCHECK(ncclCudaHostCalloc(&p->shared, 1));
  memcpy(respBuff, &p, sizeof(void*));
  *done = 1;
  return ncclSuccess;
}

// Push: import the receiver's buffer, the copier reads the local buffer.
static ncclResult_t drmshareSendProxyConnect(struct ncclProxyConnection* connection, struct ncclProxyState* proxyState,
                                         void* reqBuff, int reqSize, void* respBuff, int respSize, int* done) {
  drmshareSendProxy* p = (drmshareSendProxy*)connection->transportResources;
  if (reqSize != sizeof(drmshareConnectInfo) || p == nullptr) return ncclInternalError;
  drmshareConnectInfo* info = (drmshareConnectInfo*)reqBuff;
  drmshareCopier* c = new drmshareCopier;
  p->copier = c;
  c->gpu = p->gpu;
  c->mode = DRMSHARE_PUSH;
  c->src = p->local;
  c->posted = p->ceRecvMem;
  c->shared = p->shared;
  VkResult vr = importDmaBuf(p->gpu, info->fd, info->size, c->dst);
  if (vr != VK_SUCCESS) {
    WARN("DRMShare: importing the peer's receive buffer failed: VkResult %d%s", (int)vr,
         vr == VK_ERROR_INVALID_EXTERNAL_HANDLE ? " (no common memory type: DRMShare's nvidia-drm with "
                                                  "peer_vidmem_dmabuf=1 loaded?)" : "");
    return ncclSystemError;
  }
  NCCLCHECK(copierInit(c));
  connection->proxyAppendPtr = &connection->proxyAppend;
  *done = 1;
  return ncclSuccess;
}

static ncclResult_t drmshareSendProxyFree(struct ncclProxyConnection* connection, struct ncclProxyState* proxyState) {
  drmshareSendProxy* p = (drmshareSendProxy*)connection->transportResources;
  if (p == nullptr) return ncclSuccess;
  copierFree(p->copier, /*importedDst=*/true);
  if (p->devPtr) cudaFree(p->devPtr);
  if (p->ext) cudaDestroyExternalMemory(p->ext);
  if (p->gpu) freeMem(p->gpu, p->local);
  if (p->ceRecvMem) ncclCudaHostFree(p->ceRecvMem);
  if (p->shared) ncclCudaHostFree(p->shared);
  delete p;
  connection->transportResources = nullptr;
  return ncclSuccess;
}

// Pull: the receiver's proxy imports the sender's buffer through DRMShare and copies into its own receive buffer.
static ncclResult_t drmshareRecvProxyConnect(struct ncclProxyConnection* connection, struct ncclProxyState* proxyState,
                                         void* reqBuff, int reqSize, void* respBuff, int respSize, int* done) {
  struct Req {
    drmshareConnectInfo info;
    drmshareRecvBuff* buff;
  };
  if (reqSize != sizeof(Req)) return ncclInternalError;
  Req* req = (Req*)reqBuff;
  drmshareRecvProxy* p = new drmshareRecvProxy;
  connection->transportResources = p;
  drmshareCopier* c = new drmshareCopier;
  p->copier = c;
  c->gpu = req->buff->gpu;
  c->mode = DRMSHARE_PULL;
  c->dst = req->buff->mem;  // borrowed: freed by drmshareRecvFree
  c->posted = req->info.posted;
  c->shared = req->info.shared;
  if (req->info.fd < 0) return ncclSystemError;
  VkResult vr = importDmaBuf(c->gpu, req->info.fd, req->info.size, c->src);
  if (vr != VK_SUCCESS) {
    WARN("DRMShare: importing the peer's send buffer failed: VkResult %d%s", (int)vr,
         vr == VK_ERROR_INVALID_EXTERNAL_HANDLE ? " (no common memory type: DRMShare's nvidia-drm with "
                                                  "peer_vidmem_dmabuf=1 loaded?)" : "");
    return ncclSystemError;
  }
  NCCLCHECK(copierInit(c));
  connection->proxyAppendPtr = &connection->proxyAppend;
  *done = 1;
  return ncclSuccess;
}

static ncclResult_t drmshareRecvProxyFree(struct ncclProxyConnection* connection, struct ncclProxyState* proxyState) {
  drmshareRecvProxy* p = (drmshareRecvProxy*)connection->transportResources;
  if (p == nullptr) return ncclSuccess;
  copierFree(p->copier, /*importedDst=*/false);  // the imported side is src; dst belongs to drmshareRecvFree
  delete p;
  connection->transportResources = nullptr;
  return ncclSuccess;
}

static ncclResult_t drmshareProxyProgress(struct ncclProxyState* proxyState, struct ncclProxyArgs* args) {
  return copierProgress(proxyState, args);
}

struct ncclTransport drmshareTransport = {
  "DRM",  // NCCL allows 7 characters: "via DRM" in its log lines
  drmshareCanConnect,
  {drmshareSendSetup, drmshareSendConnect, drmshareSendFree, NULL, drmshareSendProxySetup, drmshareSendProxyConnect, drmshareSendProxyFree,
   drmshareProxyProgress, NULL, NULL},
  {drmshareRecvSetup, drmshareRecvConnect, drmshareRecvFree, NULL, NULL, drmshareRecvProxyConnect, drmshareRecvProxyFree,
   drmshareProxyProgress, NULL, NULL}};

