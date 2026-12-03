/*************************************************************************
 * VRAMShare transport for NCCL (the nccl-vramshare fork; not part of NVIDIA's NCCL).
 *
 * Between two GPUs of one process that CUDA cannot pair (CUDA peer access refused, e.g. a Tesla V100 and an RTX 3090),
 * with VRAMShare's nvidia-drm (peer_vidmem_dmabuf=1). Modelled on the P2P transport's copy-engine mode
 * (NCCL_P2P_USE_CUDA_MEMCPY), Simple protocol only:
 *   - the receiver's Simple buffer is Vulkan memory exported twice: as a dma-buf (the sender's Vulkan imports it through
 *     VRAMShare) and as an opaque fd (the receiver's CUDA maps it for NCCL's kernel);
 *   - the sender's kernel writes into a local Simple buffer (Vulkan memory that CUDA maps); the sender's proxy copies
 *     each step across with the sender GPU's copy engine (Vulkan), waits for the fence, and then raises the receiver's
 *     tail in pinned host memory, which the receiver's kernel polls. The receiver has no proxy.
 *   - LL and LL128 are not carried (their flags live in the data lines, and a copy engine does not order its writes):
 *     the fork's NCCL_VRAMSHARE_SPLIT_BYTES companion takes small collectives, and the network lane is Simple only.
 * No CUDA call in the proxy's progress loop (a CUDA call there can wait on a driver lock that the program's own thread
 * holds during a lazy module load, while NCCL's kernel waits for this proxy).
 * Enabled with NCCL_VRAMSHARE_TRANSPORT=1 (and NCCL_VRAMSHARE_SPLIT_BYTES for the companion).
 * One process per GPU works too (PyTorch DDP, vLLM, mpirun): a dma-buf crosses to the importing process through the
 * peer proxy's Unix socket (ncclProxyClientBatchQueryFdBlocking: SCM_RIGHTS, the fd number in the importer's process goes
 * into the connect info), head / tail / posted steps live in NCCL's shareable host memory (ncclShmAllocateShareableBuffer,
 * as the P2P transport's copy-engine mode keeps them), and the pair check for such pairs runs collectively at init
 * (ncclVramshareInitPairs). Pairs inside one process keep the original path.
 * Each pair of cards is checked before its first connection (vramsharePair: writes across, read back on both sides); a
 * pair that fails is refused, and the large lane then takes it through SHM. Ordering: readback (the default; release
 * with NCCL_VRAMSHARE_ORDER=release, only for machines where every card's link is fast).
 * Direct mode (NCCL_VRAMSHARE_DIRECT=1 on every rank): no copy engine; the receiver's buffers are mapped for the sender's
 * CUDA through VRAMShare's import, and NCCL's kernels store into them, every protocol (see vramshareCudaImport). With
 * NCCL_VRAMSHARE_SPLIT_BYTES only the small lane's companion goes direct; the large lane keeps the copy engines.
 *
 * SPDX-License-Identifier: Apache-2.0 (as NCCL)
 *************************************************************************/

#include "comm.h"
#include "transport.h"
#include "checks.h"
#include "utils.h"
#include "proxy.h"
#include "cudawrap.h"
#include "bootstrap.h"
#include "shm.h"
#include "ipcsocket.h"
#include "vramshare_oneshot.h"  // the one-shot all-reduce on the direct lane (end of this file)

#include <vulkan/vulkan.h>
#include <dirent.h>
#include <fcntl.h>
#include <sys/ioctl.h>
#include <unistd.h>
#include <atomic>
#include <cstdarg>

// The pairs that do not get VRAMShare are said with WARN, which NCCL prints only when NCCL_DEBUG asks for it. A program
// that leaves NCCL_DEBUG unset (it has to when NCCL's lines would land in its own standard output, as in an engine that
// speaks a protocol there) never learned that the transport it asked for was not in use: a service user without the
// render group ran through host memory without a word. So the first such line of a process is also written to standard
// error, once, when the WARN itself was not printed.
static std::atomic<bool> vramshareFallbackSaid{false};
static void vramshareFallbackNote(const char* fmt, ...) __attribute__((format(printf, 1, 2)));
static void vramshareFallbackNote(const char* fmt, ...) {
  if (ncclDebugShouldLog(NCCL_LOG_WARN, NCCL_ALL, ncclDebugMask)) return;  // the WARN line said it
  if (vramshareFallbackSaid.exchange(true)) return;
  char text[1024];
  va_list ap;
  va_start(ap, fmt);
  vsnprintf(text, sizeof text, fmt, ap);
  va_end(ap);
  const char* t = strncmp(text, "VRAMShare: ", 11) == 0 ? text + 11 : text;
  fprintf(stderr, "NCCL VRAMShare: %s (the first pair without VRAMShare in this process; NCCL_DEBUG=WARN shows each)\n", t);
}
#define VRAMSHARE_FALLBACK(...)            \
  do {                                    \
    WARN(__VA_ARGS__);                    \
    vramshareFallbackNote(__VA_ARGS__);    \
  } while (0)
#include <cctype>
#include <algorithm>
#include <climits>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

// The fork's settings are NCCL_VRAMSHARE_*. DRMShare was renamed VRAMShare in 2026-12: the names from before
// (NCCL_DRMSHARE_*) are still read when the new one is not set, and the first one a process uses is said once.
const char* vramshareEnv(const char* name) {
  const char* v = ncclGetEnv(name);
  if (v != nullptr || strncmp(name, "NCCL_VRAMSHARE_", 15) != 0) return v;
  char old[128];
  snprintf(old, sizeof old, "NCCL_DRMSHARE_%s", name + 15);
  v = ncclGetEnv(old);
  static std::atomic<bool> said{false};
  if (v != nullptr && !said.exchange(true))
    INFO(NCCL_INIT | NCCL_ENV, "VRAMShare: %s is the name from before the rename, read as %s (DRMShare is now VRAMShare)",
         old, name);
  return v;
}

// NCCL_VRAMSHARE_TRANSPORT (or the old NCCL_DRMSHARE_TRANSPORT): 1 turns the transport on.
int64_t ncclParamVramshareTransport() {
  static std::atomic<int64_t> v{-1};
  int64_t r = v.load();
  if (r < 0) {
    const char* e = vramshareEnv("NCCL_VRAMSHARE_TRANSPORT");
    r = e ? strtoll(e, nullptr, 0) : 0;
    if (r < 0) r = 0;
    v.store(r);
  }
  return r;
}

// NCCL_VRAMSHARE_DIRECT=1: CUDA stores into VRAMShare-imported memory instead of copy engines (direct mode, below)
int vramshareDirectSetting() {
  static int v = -1;
  if (v < 0) {
    const char* e = vramshareEnv("NCCL_VRAMSHARE_DIRECT");
    v = (e && atoi(e) != 0) ? 1 : 0;
  }
  return v;
}

// NCCL_VRAMSHARE_ONE_MSG: a two-rank all-reduce on the LL protocol sends its input in one message and reduces what
// arrives, instead of the ring's two messages one after the other, for parts of up to this many bytes per channel.
// Unset or 1: 4 KiB. Measured 2026-12-01: two RTX 3090s about 1 us less per call up to 512 B (-7 to -18 %) over
// CUDA P2P, host memory and VRAMShare direct; Tesla V100 + RTX 3090 and RTX 2060 + V100 on x4 Gen3 links -8 to -29 %
// up to 512 B, -2 to -15 % at 2 to 4 KiB; at 8 KiB per channel mixed
// (-10 % to +8 % over host memory), from 16 KiB per channel a loss (up to +10 % over host memory). 0: off; any other
// value: that limit. Any transport (P2P, SHM, VRAMShare).
int vramshareOneMsgSetting() {
  static int v = -1;
  if (v < 0) {
    const char* e = vramshareEnv("NCCL_VRAMSHARE_ONE_MSG");
    long long x = e ? strtoll(e, NULL, 0) : 1;
    v = x <= 0 ? 0 : x == 1 ? 4096 : (int)std::min(x, (long long)(1 << 30));
  }
  return v;
}

// NCCL_VRAMSHARE_ONE_MSG3: the same for three ranks, in two messages instead of the ring's four (all_reduce.h,
// runRingThreeRanksTwoMsg), up to this many bytes per channel. Unset or 1: 512 B. Measured 2026-12-01 on three
// RTX 3090s (one behind the chipset): up to 512 B -6 to -17 % over CUDA P2P, -10 to -18 % over host memory, -10 to
// -20 % over VRAMShare direct; at 1 KiB mixed (+19 % over host memory); from 2 KiB a loss (+66 % over host memory at
// 2 KiB: the chain moves 1.5 times the ring's bytes, each step all of them). 0: off; any other value: that limit.
int vramshareOneMsg3Setting() {
  static int v = -1;
  if (v < 0) {
    const char* e = vramshareEnv("NCCL_VRAMSHARE_ONE_MSG3");
    long long x = e ? strtoll(e, NULL, 0) : 1;
    v = x <= 0 ? 0 : x == 1 ? 512 : (int)std::min(x, (long long)(1 << 30));
  }
  return v;
}

// The small lane's companion (NCCL_VRAMSHARE_SPLIT_BYTES: named "vramshare-small" by ncclVramshareFinish in init.cc).
bool ncclVramshareIsSmallLane(const struct ncclComm* comm) {
  return comm && comm->config.commName && strcmp(comm->config.commName, "vramshare-small") == 0;
}

// Direct mode for this communicator's VRAMShare connections. Every rank must have NCCL_VRAMSHARE_DIRECT=1, so that both
// ends of a connection decide alike. With NCCL_VRAMSHARE_SPLIT_BYTES only the small lane's companion goes direct (it
// carried its calls through host memory before): those calls are latency-bound, and the GPU's own stores are the
// fastest way for them (vLLM decode on two RTX 3090s: as fast as CUDA P2P). The large lane keeps the copy engines,
// which move large steps faster over slow links and leave the GPU's cores to the program (Tesla V100 + RTX 3090 on
// x4 Gen3: 2.75 against 2.42-2.50 GB/s at 128 MiB; GPT training -18 % per step against host memory, direct -3 %).
bool ncclVramshareCommDirect(const struct ncclComm* comm) {
  if (!vramshareDirectSetting() || comm == nullptr || comm->peerInfo == nullptr) return false;
  for (int r = 0; r < comm->nRanks; r++)
    if (!comm->peerInfo[r].vramshareDirect) return false;
  if (vramshareEnv("NCCL_VRAMSHARE_SPLIT_BYTES") != NULL) return ncclVramshareIsSmallLane(comm);
  return true;
}


namespace {

// ------------------------------------------------------------ Vulkan, one device per GPU
// A copy lane: one Vulkan queue and the lock for submitting to it (two lanes may share one queue, and then one lock).
struct VramshareLane {
  VkQueue q{};
  uint32_t qf = UINT32_MAX, index = 0;
  std::mutex* lock = nullptr;
};

struct VramshareGpu {
  int cudaDev = -1;
  VkPhysicalDevice pd{};
  VkDevice dev{};
  // [0] push copies, [1] pull copies. With NCCL_VRAMSHARE_NOREAD one GPU does both directions (it pushes its own data and
  // pulls the other's); on one queue the two run in turn and each direction gets half (1.43 GB/s against 2.68 GB/s on
  // the V100 + RTX 3090), so the pull lane is a second queue: the transfer family's second one, else a compute queue.
  VramshareLane lanes[2];
  int pushes = 0;        // push copiers made on this GPU so far (NCCL_VRAMSHARE_SPREAD alternates their queue)
  bool foreign = false;  // VK_EXT_queue_family_foreign enabled (the release ordering)
  std::mutex locks[2];
  VkPhysicalDeviceMemoryProperties mp{};
  PFN_vkGetMemoryFdKHR getFd{};
  PFN_vkGetMemoryFdPropertiesKHR getFdProps{};
};

struct VramshareMem {
  VkBuffer b{};
  VkDeviceMemory m{};
  VkDeviceSize size = 0, allocSize = 0;
  bool dedicated = false;
};

std::mutex g_mu;
VkInstance g_inst{};
bool g_instTried = false;
std::map<int, VramshareGpu*> g_gpus;

VkInstance vramshareInstance() {
  // g_mu held
  if (!g_instTried) {
    g_instTried = true;
    VkApplicationInfo ai{VK_STRUCTURE_TYPE_APPLICATION_INFO};
    ai.apiVersion = VK_API_VERSION_1_2;
    ai.pApplicationName = "nccl-vramshare";
    VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
    ici.pApplicationInfo = &ai;
    if (vkCreateInstance(&ici, nullptr, &g_inst) != VK_SUCCESS) g_inst = VK_NULL_HANDLE;
  }
  return g_inst;
}

// The Vulkan device of CUDA device `dev` (same UUID), with one transfer-only queue (the copy engine) when there is one.
VramshareGpu* vramshareGpu(int dev) {
  std::lock_guard<std::mutex> lk(g_mu);
  auto it = g_gpus.find(dev);
  if (it != g_gpus.end()) return it->second;
  VramshareGpu* g = nullptr;
  VkInstance inst = vramshareInstance();
  cudaDeviceProp prop;
  // why there is no device, for the warning: what a user can do about it
  const char* why = inst ? "Vulkan does not list this GPU (in a container: NVIDIA_DRIVER_CAPABILITIES needs graphics)"
                         : "no Vulkan instance: is NVIDIA's Vulkan driver installed (in a container: NVIDIA_DRIVER_CAPABILITIES "
                           "needs graphics)?";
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
      g = new VramshareGpu;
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
      const char* one = vramshareEnv("NCCL_VRAMSHARE_ONE_QUEUE");  // 1: both lanes on one queue (the version before 2026-11-26 20:00)
      bool oneQueue = one && atoi(one) == 1;
      g->lanes[0].qf = tf;
      g->lanes[0].index = 0;
      g->lanes[0].lock = &g->locks[0];
      g->lanes[1] = g->lanes[0];
      const char* pq = vramshareEnv("NCCL_VRAMSHARE_PULL_QUEUE");  // "compute": the pull lane on a compute queue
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
      bool hasFd = false, hasDmaBuf = false;
      for (auto& e : eps) {
        if (strcmp(e.extensionName, VK_EXT_QUEUE_FAMILY_FOREIGN_EXTENSION_NAME) == 0) g->foreign = true;
        if (strcmp(e.extensionName, VK_KHR_EXTERNAL_MEMORY_FD_EXTENSION_NAME) == 0) hasFd = true;
        if (strcmp(e.extensionName, VK_EXT_EXTERNAL_MEMORY_DMA_BUF_EXTENSION_NAME) == 0) hasDmaBuf = true;
      }
      if (!hasDmaBuf || !hasFd) {
        // NVIDIA's Vulkan offers dma-bufs only to a process that can open the GPU's DRM render node
        why = !hasDmaBuf ? "its Vulkan device offers no VK_EXT_external_memory_dma_buf: this process cannot open the GPU's "
                           "render node (/dev/dri/renderD*): add the user to the render group, or in a container give it "
                           "the render node (NVIDIA_DRIVER_CAPABILITIES with graphics)"
                         : "its Vulkan device offers no VK_KHR_external_memory_fd";
        delete g;
        g = nullptr;
        break;
      }
      VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
      dci.queueCreateInfoCount = nqci;
      dci.pQueueCreateInfos = qci;
      dci.enabledExtensionCount = g->foreign ? 3 : 2;
      dci.ppEnabledExtensionNames = ext;
      VkResult cr = tf == UINT32_MAX ? VK_ERROR_FEATURE_NOT_PRESENT : vkCreateDevice(pd, &dci, nullptr, &g->dev);
      if (cr != VK_SUCCESS) {
        static char buf[96];
        snprintf(buf, sizeof buf, "creating its Vulkan device failed (VkResult %d)", (int)cr);
        why = buf;
        delete g;
        g = nullptr;
        break;
      }
      for (auto& l : g->lanes) vkGetDeviceQueue(g->dev, l.qf, l.index, &l.q);
      g->getFd = (PFN_vkGetMemoryFdKHR)vkGetDeviceProcAddr(g->dev, "vkGetMemoryFdKHR");
      g->getFdProps = (PFN_vkGetMemoryFdPropertiesKHR)vkGetDeviceProcAddr(g->dev, "vkGetMemoryFdPropertiesKHR");
      INFO(NCCL_INIT, "VRAMShare: CUDA device %d = Vulkan %s, copy queues: push family %u #%u, pull family %u #%u%s%s", dev,
           p2.properties.deviceName, g->lanes[0].qf, g->lanes[0].index, g->lanes[1].qf, g->lanes[1].index,
           g->lanes[1].lock == g->lanes[0].lock ? " (one queue)" : "", g->foreign ? ", foreign queue family" : "");
      break;
    }
  }
  if (g == nullptr) VRAMSHARE_FALLBACK("VRAMShare: no Vulkan device for CUDA device %d: %s. Its pairs go through host memory", dev, why);
  g_gpus[dev] = g;
  return g;
}

uint32_t pickType(VramshareGpu* g, uint32_t bits) {
  for (uint32_t i = 0; i < g->mp.memoryTypeCount; i++)
    if ((bits & (1u << i)) && (g->mp.memoryTypes[i].propertyFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) &&
        !(g->mp.memoryTypes[i].propertyFlags & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT))
      return i;
  for (uint32_t i = 0; i < g->mp.memoryTypeCount; i++)
    if ((bits & (1u << i)) && (g->mp.memoryTypes[i].propertyFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)) return i;
  return UINT32_MAX;
}

void freeMem(VramshareGpu* g, VramshareMem& m) {
  if (m.b) vkDestroyBuffer(g->dev, m.b, nullptr);
  if (m.m) vkFreeMemory(g->dev, m.m, nullptr);
  m = VramshareMem{};
}

VkResult makeBuffer(VramshareGpu* g, VkDeviceSize size, VkExternalMemoryHandleTypeFlags types, VkBuffer* b) {
  VkExternalMemoryBufferCreateInfo ext{VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO};
  ext.handleTypes = types;
  VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
  bci.pNext = &ext;
  bci.size = size;
  bci.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
  return vkCreateBuffer(g->dev, &bci, nullptr, b);
}

// Video memory exportable as `types`.
VkResult allocExportable(VramshareGpu* g, VkDeviceSize size, VkExternalMemoryHandleTypeFlags types, VramshareMem& out) {
  out = VramshareMem{};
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

VkResult exportFd(VramshareGpu* g, const VramshareMem& m, VkExternalMemoryHandleTypeFlagBits type, int* fd) {
  VkMemoryGetFdInfoKHR gfi{VK_STRUCTURE_TYPE_MEMORY_GET_FD_INFO_KHR};
  gfi.memory = m.m;
  gfi.handleType = type;
  *fd = -1;
  return g->getFd(g->dev, &gfi, fd);
}

// Imports the dma-buf `fd` (memory of another GPU, through VRAMShare). The driver owns fd on success; closed otherwise.
VkResult importDmaBuf(VramshareGpu* g, int fd, VkDeviceSize size, VramshareMem& out) {
  out = VramshareMem{};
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
    out = VramshareMem{};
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
ncclResult_t cudaMapVk(VramshareGpu* g, const VramshareMem& m, cudaExternalMemory_t* ext, void** ptr) {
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

// ------------------------------------------------------------ direct mode: a CUDA pointer into the other card's memory
// NCCL_VRAMSHARE_DIRECT=1 (every rank): the receiver's buffers (NCCL's ncclRecvMem with the tail, then the LL, LL128 and
// Simple buffers, laid out as the P2P transport lays them out) are one Vulkan allocation exported as a dma-buf; the
// sender's nvidia-drm imports it through VRAMShare, nvidia-drm's own DRM_IOCTL_NVIDIA_GEM_EXPORT_DMABUF_MEMORY puts the
// RM object behind that import into an empty /dev/nvidiactl fd (as NVIDIA's Vulkan driver does to map an imported
// dma-buf), and CUDA imports that fd as an opaque fd. NCCL's kernels on the sender then store into the receiver's memory
// directly, every protocol, no proxy (as the P2P transport's write mode does). Measured with plain kernels on NVIDIA's
// closed 580 (Tesla V100, RTX 3090, RTX 2060) and 615 (RTX 3090s): every word right, as fast as CUDA P2P where both
// exist (2026-12-01). Not CUDA peer access: cudaDeviceCanAccessPeer stays 0.
// (vramshareDirectSetting, before the anonymous namespace: init.cc reads it)
struct DrmPrimeHandle {  // struct drm_prime_handle (drm.h)
  uint32_t handle, flags;
  int32_t fd;
};
struct DrmGemClose {  // struct drm_gem_close
  uint32_t handle, pad;
};
struct NvDrmExportDmabufMemory {  // struct drm_nvidia_gem_export_dmabuf_memory_params (nv_drm_common_ioctl.h)
  uint32_t handle, pad;
  uint64_t nvkmsParamsPtr, nvkmsParamsSize;
};
struct NvKmsExportMemoryParams {  // struct NvKmsKapiPrivExportMemoryParams (nvkms-kapi-private.h)
  int memFd;
};
#define VRAMSHARE_IOCTL_PRIME_FD_TO_HANDLE _IOWR('d', 0x2e, DrmPrimeHandle)
#define VRAMSHARE_IOCTL_GEM_CLOSE _IOW('d', 0x09, DrmGemClose)
#define VRAMSHARE_IOCTL_NV_EXPORT_DMABUF_MEMORY _IOWR('d', 0x40 + 0x0d, NvDrmExportDmabufMemory)

// The render node of a CUDA device (by PCI address), opened once per process and GPU; -1 when there is none.
int vramshareRenderFd(int cudaDev) {
  static std::mutex mu;
  static std::map<int, int> fds;
  std::lock_guard<std::mutex> lk(mu);
  auto it = fds.find(cudaDev);
  if (it != fds.end()) return it->second;
  int fd = -1;
  char bus[32] = "";
  if (cudaDeviceGetPCIBusId(bus, sizeof bus, cudaDev) == cudaSuccess) {
    for (char* c = bus; *c; c++) *c = (char)tolower((unsigned char)*c);
    if (DIR* d = opendir("/sys/class/drm")) {
      while (dirent* e = readdir(d)) {
        if (strncmp(e->d_name, "renderD", 7) != 0) continue;
        char real[PATH_MAX];
        if (realpath((std::string("/sys/class/drm/") + e->d_name + "/device").c_str(), real) == nullptr) continue;
        const char* base = strrchr(real, '/');
        if (base && strcmp(base + 1, bus) == 0) {
          fd = open((std::string("/dev/dri/") + e->d_name).c_str(), O_RDWR | O_CLOEXEC);
          break;
        }
      }
      closedir(d);
    }
  }
  fds[cudaDev] = fd;
  return fd;
}

struct VramshareCudaImport {
  int renderFd = -1;
  uint32_t gem = 0;
  cudaExternalMemory_t ext = nullptr;
  void* ptr = nullptr;
  size_t size = 0;
};

// Maps the dma-buf `dmabufFd` (another GPU's memory, exported through VRAMShare) for the current CUDA device `cudaDev`.
// The fd stays the caller's. On failure *why says what failed and nothing is left behind.
ncclResult_t vramshareCudaImport(int cudaDev, int dmabufFd, size_t size, VramshareCudaImport* out, std::string* why) {
  *out = VramshareCudaImport{};
  out->renderFd = vramshareRenderFd(cudaDev);
  if (out->renderFd < 0) {
    *why = "no DRM render node for this GPU (is the user in the render group?)";
    return ncclSystemError;
  }
  DrmPrimeHandle ph{0, 0, dmabufFd};
  if (ioctl(out->renderFd, VRAMSHARE_IOCTL_PRIME_FD_TO_HANDLE, &ph) < 0) {
    *why = std::string("PRIME_FD_TO_HANDLE: ") + strerror(errno) + " (VRAMShare's nvidia-drm with peer_vidmem_dmabuf=1?)";
    return ncclSystemError;
  }
  out->gem = ph.handle;
  int xfd = open("/dev/nvidiactl", O_RDWR | O_CLOEXEC);
  NvKmsExportMemoryParams kp{xfd};
  NvDrmExportDmabufMemory ep{ph.handle, 0, (uint64_t)(uintptr_t)&kp, sizeof kp};
  if (xfd < 0 || ioctl(out->renderFd, VRAMSHARE_IOCTL_NV_EXPORT_DMABUF_MEMORY, &ep) < 0) {
    *why = std::string(xfd < 0 ? "open /dev/nvidiactl: " : "NVIDIA_GEM_EXPORT_DMABUF_MEMORY: ") + strerror(errno);
    if (xfd >= 0) close(xfd);
    DrmGemClose gc{out->gem, 0};
    ioctl(out->renderFd, VRAMSHARE_IOCTL_GEM_CLOSE, &gc);
    *out = VramshareCudaImport{};
    return ncclSystemError;
  }
  off_t whole = lseek(dmabufFd, 0, SEEK_END);  // the import takes the object's exact size; `size` is mapped
  (void)lseek(dmabufFd, 0, SEEK_SET);
  cudaExternalMemoryHandleDesc d;
  memset(&d, 0, sizeof d);
  d.type = cudaExternalMemoryHandleTypeOpaqueFd;
  d.handle.fd = xfd;  // CUDA owns it on success
  d.size = whole >= (off_t)size ? (size_t)whole : size;
  cudaError_t e = cudaImportExternalMemory(&out->ext, &d);
  if (e == cudaSuccess) {
    cudaExternalMemoryBufferDesc bd;
    memset(&bd, 0, sizeof bd);
    bd.size = size;
    e = cudaExternalMemoryGetMappedBuffer(&out->ptr, out->ext, &bd);
    if (e != cudaSuccess) cudaDestroyExternalMemory(out->ext);
  } else {
    close(xfd);
  }
  if (e != cudaSuccess) {
    *why = std::string("CUDA's import: ") + cudaGetErrorString(e);
    (void)cudaGetLastError();
    DrmGemClose gc{out->gem, 0};
    ioctl(out->renderFd, VRAMSHARE_IOCTL_GEM_CLOSE, &gc);
    *out = VramshareCudaImport{};
    return ncclSystemError;
  }
  out->size = size;
  return ncclSuccess;
}

void vramshareCudaRelease(VramshareCudaImport* im) {
  if (im->ptr) (void)cudaFree(im->ptr);
  if (im->ext) (void)cudaDestroyExternalMemory(im->ext);
  if (im->gem && im->renderFd >= 0) {
    DrmGemClose gc{im->gem, 0};
    ioctl(im->renderFd, VRAMSHARE_IOCTL_GEM_CLOSE, &gc);
  }
  *im = VramshareCudaImport{};
}

// Direct mode's part of the pair check: CUDA device `cudaDev` imports the dma-buf `fd` (another GPU's memory, `size`
// bytes; the fd stays the caller's) the way a direct connection does, stores into it and releases it. Empty: it
// works. A pair where it fails goes through host memory instead of failing at its first connection (the import needs
// VRAMShare's nvidia-drm, NVIDIA_GEM_EXPORT_DMABUF_MEMORY and CUDA's external memory; not every driver has all three).
// For testing the fallback: NCCL_VRAMSHARE_TEST_NO_IMPORT=<CUDA device> fails it for imports by that device.
std::string probeCudaImport(int cudaDev, int fd, size_t size) {
  const char* t = vramshareEnv("NCCL_VRAMSHARE_TEST_NO_IMPORT");
  if (t && atoi(t) == cudaDev) return "refused by NCCL_VRAMSHARE_TEST_NO_IMPORT";
  int saved = -1;
  (void)cudaGetDevice(&saved);
  if (cudaSetDevice(cudaDev) != cudaSuccess) {
    (void)cudaGetLastError();
    return "cudaSetDevice failed";
  }
  VramshareCudaImport im;
  std::string why;
  if (vramshareCudaImport(cudaDev, fd, size, &im, &why) == ncclSuccess) {
    cudaStream_t st = nullptr;  // its own non-blocking stream: the program's streams may hold work at this point
    cudaError_t e = cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking);
    if (e == cudaSuccess) e = cudaMemsetAsync(im.ptr, 0x5a, 4096 < size ? 4096 : size, st);
    if (e == cudaSuccess) e = cudaStreamSynchronize(st);
    if (st) (void)cudaStreamDestroy(st);
    if (e != cudaSuccess) {
      why = std::string("CUDA's stores into it: ") + cudaGetErrorString(e);
      (void)cudaGetLastError();
    }
    vramshareCudaRelease(&im);
  }
  if (saved >= 0) (void)cudaSetDevice(saved);
  return why;
}

// The receiver's block in direct mode: [ncclRecvMem][LL][LL128][SIMPLE], as the P2P transport (write mode) lays it out.
size_t vramshareDirectBlockSize(struct ncclComm* comm) {
  size_t s = sizeof(struct ncclRecvMem);
  for (int p = 0; p < NCCL_NUM_PROTOCOLS; p++) s += comm->buffSizes[p];
  return (s + (2u << 20) - 1) & ~(size_t)((2u << 20) - 1);
}
void vramshareDirectBuffs(struct ncclComm* comm, char* block, struct ncclConnInfo* conn) {
  char* buff = block + sizeof(struct ncclRecvMem);
  for (int p = 0; p < NCCL_NUM_PROTOCOLS; p++) {
    conn->buffs[p] = buff;
    buff += comm->buffSizes[p];
  }
  conn->stepSize = comm->buffSizes[NCCL_PROTO_SIMPLE] / NCCL_STEPS;
}

// ------------------------------------------------------------ shared state (one process: plain pointers)
struct vramshareShared {  // pinned host memory: sendMem.head (receiver's kernel -> sender's kernel), recvMem.tail (sender's
  struct ncclSendMem sendMem;  //   proxy -> receiver's kernel)
  struct ncclRecvMem recvMem;
};

struct vramshareRecvBuff {  // receiver side, lives until recvFree
  VramshareGpu* gpu = nullptr;
  VramshareMem mem;                  // dma-buf (pushed into by the sender) + opaque fd (CUDA)
  cudaExternalMemory_t ext = nullptr;
  void* devPtr = nullptr;       // NCCL's Simple receive buffer for the receiver's kernel
};

// Push: the sender's proxy copies into the receiver's memory, then reads 4 bytes back from it (a PCIe read does not pass
// earlier writes, even with relaxed ordering on: the role of GPUDirect's flush), then raises the receiver's tail.
// Pull: for a receiver whose memory must not be read across (NCCL_VRAMSHARE_NOREAD, e.g. the Tesla V100 behind an AMD
// chipset: VRAMShare's stress campaign, S4), the receiver's proxy copies from the sender's buffer with its own copy
// engine; its reads complete only with the data, and its own fence covers its local writes.
enum { VRAMSHARE_PUSH = 1, VRAMSHARE_PULL = 2, VRAMSHARE_DIRECT = 3 };  // DIRECT: CUDA stores, no copier (above)

// How a step is known to have landed before the receiver's tail is raised (NCCL_VRAMSHARE_ORDER):
//   readback (the default since 2026-11-27): push with a 4-byte read-back (a PCIe read does not pass earlier writes),
//            pull into a NOREAD receiver (above). 0 wrong in every test on five GPU generations, slow links included;
//            0.5 % slower than release in llama.cpp on a V100 + RTX 3090 (857 against 862 tokens/s on prompts). The
//            read-back is one 4-byte read per step: small reads never stopped a V100 behind an AMD chipset in
//            VRAMShare's stress campaign (S4 needs bursts of 1 MiB);
//   release: every connection pushes (no memory is read across), each copy followed by a release of the destination
//            range to the foreign queue family (VK_EXT_queue_family_foreign; else VK_QUEUE_FAMILY_EXTERNAL), the
//            Vulkan way of handing memory to another device. The default from 2026-11-26 to 2026-11-27. It lets wrong
//            values through whenever any PCIe link that carries peer writes in the machine is slow: on that link (a
//            USB x1 riser at 2.5 GT/s: every run; a splitter cable held at 2.5 GT/s: every probe), and on pairs whose
//            own links are fast while other cards push through the slow one, even from another process (an RTX 3090 +
//            V100 at 8 GT/s: 25,376 wrong under such load, 0 alone; an AMD B550 board). No check inside one process can
//            rule that out, so release is only for machines where every card's link is fast;
//   none: push and nothing else (the first version: can raise the tail early; for the reproducer only).
enum { VRAMSHARE_ORDER_READBACK = 0, VRAMSHARE_ORDER_RELEASE = 1, VRAMSHARE_ORDER_NONE = 2 };
const char* vramshareOrderName(int o) {
  return o == VRAMSHARE_ORDER_RELEASE ? "release" : o == VRAMSHARE_ORDER_READBACK ? "readback" : "none";
}
int vramshareOrderSetting() {
  static int order = -1;
  if (order < 0) {
    const char* o = vramshareEnv("NCCL_VRAMSHARE_ORDER");
    order = (o && strcmp(o, "release") == 0) ? VRAMSHARE_ORDER_RELEASE
            : (o && strcmp(o, "none") == 0)  ? VRAMSHARE_ORDER_NONE
                                             : VRAMSHARE_ORDER_READBACK;
    if (o && o[0] && strcmp(o, vramshareOrderName(order)) != 0)
      WARN("VRAMShare: NCCL_VRAMSHARE_ORDER=%s is not known (readback, release or none): using readback", o);
    INFO(NCCL_INIT, "VRAMShare: ordering %s%s", vramshareOrderName(order),
         order == VRAMSHARE_ORDER_RELEASE ? " (NCCL_VRAMSHARE_ORDER: only safe when every card in the machine has a fast link)"
         : order == VRAMSHARE_ORDER_NONE  ? " (unsafe: nothing after the copy)" : "");
  }
  return order;
}

// ------------------------------------------------------------ the pair check (canConnect)
// Before the first connection between two cards: each card writes 4 MiB into the other's memory through VRAMShare and
// reads the last 16 bytes back across, and the other card reads its own memory to see whether every word landed. A pair
// that fails goes through host memory instead (two cards behind one AMD or Intel chipset: their writes to each other
// vanish without an error; a card whose memory cannot be imported: the stock nvidia-drm). NCCL_VRAMSHARE_CHECK=0 skips
// the writes. The links are read for the log, and for a warning when release is forced on a slow one.
uint32_t pickHostType(VramshareGpu* g, uint32_t bits) {
  // Cached first: the check's CPU reads 4 MiB, and an uncached (write-combined) type reads at a few hundred MB/s.
  const VkMemoryPropertyFlags want = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
  for (uint32_t i = 0; i < g->mp.memoryTypeCount; i++)
    if ((bits & (1u << i)) && (g->mp.memoryTypes[i].propertyFlags & (want | VK_MEMORY_PROPERTY_HOST_CACHED_BIT)) ==
                                  (want | VK_MEMORY_PROPERTY_HOST_CACHED_BIT))
      return i;
  for (uint32_t i = 0; i < g->mp.memoryTypeCount; i++)
    if ((bits & (1u << i)) && (g->mp.memoryTypes[i].propertyFlags & want) == want) return i;
  return UINT32_MAX;
}

// Memory of one card only: video memory (host == false) or host-visible, coherent and mapped at *map (host == true).
VkResult allocPlain(VramshareGpu* g, VkDeviceSize size, bool host, VramshareMem& out, void** map) {
  out = VramshareMem{};
  VkResult r = makeBuffer(g, size, 0, &out.b);
  if (r != VK_SUCCESS) return r;
  VkMemoryRequirements req;
  vkGetBufferMemoryRequirements(g->dev, out.b, &req);
  uint32_t type = host ? pickHostType(g, req.memoryTypeBits) : pickType(g, req.memoryTypeBits);
  if (type == UINT32_MAX) {
    freeMem(g, out);
    return VK_ERROR_FEATURE_NOT_PRESENT;
  }
  VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
  mai.allocationSize = req.size;
  mai.memoryTypeIndex = type;
  r = vkAllocateMemory(g->dev, &mai, nullptr, &out.m);
  if (r == VK_SUCCESS) r = vkBindBufferMemory(g->dev, out.b, out.m, 0);
  if (r == VK_SUCCESS && host) r = vkMapMemory(g->dev, out.m, 0, VK_WHOLE_SIZE, 0, map);
  if (r != VK_SUCCESS) {
    freeMem(g, out);
    return r;
  }
  out.size = size;
  out.allocSize = req.size;
  return VK_SUCCESS;
}

void transferBarrier(VkCommandBuffer cb, VkAccessFlags dstAccess, VkPipelineStageFlags dstStage) {
  VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
  mb.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
  mb.dstAccessMask = dstAccess;
  vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, dstStage, 0, 1, &mb, 0, nullptr, 0, nullptr);
}

// Records one command buffer with `rec`, runs it on g's push lane and waits for it (10 s at most). On VK_TIMEOUT the
// commands may still be running: the pool, the fence and the buffers they use are left alone (leaked).
template <typename F>
VkResult runOnce(VramshareGpu* g, F rec) {
  VramshareLane* l = &g->lanes[0];
  VkCommandPool pool{};
  VkCommandBuffer cb{};
  VkFence fence{};
  VkCommandPoolCreateInfo cpi{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
  cpi.queueFamilyIndex = l->qf;
  VkResult r = vkCreateCommandPool(g->dev, &cpi, nullptr, &pool);
  if (r != VK_SUCCESS) return r;
  VkCommandBufferAllocateInfo ai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
  ai.commandPool = pool;
  ai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
  ai.commandBufferCount = 1;
  r = vkAllocateCommandBuffers(g->dev, &ai, &cb);
  VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
  if (r == VK_SUCCESS) r = vkCreateFence(g->dev, &fci, nullptr, &fence);
  if (r == VK_SUCCESS) {
    VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    vkBeginCommandBuffer(cb, &bi);
    rec(cb);
    vkEndCommandBuffer(cb);
    VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
    si.commandBufferCount = 1;
    si.pCommandBuffers = &cb;
    {
      std::lock_guard<std::mutex> lk(*l->lock);
      r = vkQueueSubmit(l->q, 1, &si, fence);
    }
    if (r == VK_SUCCESS) r = vkWaitForFences(g->dev, 1, &fence, VK_TRUE, 10ull * 1000 * 1000 * 1000);
  }
  if (r == VK_TIMEOUT) return r;
  if (fence) vkDestroyFence(g->dev, fence, nullptr);
  vkDestroyCommandPool(g->dev, pool, nullptr);
  return r;
}

// Card w writes `pattern` over 4 MiB of card r's memory through VRAMShare and reads the last 16 bytes back across; card r
// then reads its own memory. Returns "" when every word landed and the read-back saw them, else what went wrong.
std::string probeDirection(VramshareGpu* w, VramshareGpu* r, uint32_t pattern) {
  const VkDeviceSize P = 4 << 20;
  VramshareMem rmem, imp, src, wHost, rHost;
  void *wMap = nullptr, *rMap = nullptr;
  std::string why;
  char buf[160];
  bool stuck = false;  // a command buffer did not finish: leave its memory alone
  VkResult vr = allocExportable(r, P, VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT, rmem);
  if (vr != VK_SUCCESS) {
    snprintf(buf, sizeof buf, "allocating 4 MiB to share failed (VkResult %d)", (int)vr);
    why = buf;
  }
  if (why.empty() && (vr = runOnce(r, [&](VkCommandBuffer cb) { vkCmdFillBuffer(cb, rmem.b, 0, P, 0); })) != VK_SUCCESS) {
    snprintf(buf, sizeof buf, "clearing it failed (VkResult %d)", (int)vr);
    why = buf;
    stuck = vr == VK_TIMEOUT;
  }
  int fd = -1;
  if (why.empty() && (vr = exportFd(r, rmem, VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT, &fd)) != VK_SUCCESS) {
    snprintf(buf, sizeof buf, "exporting it as a dma-buf failed (VkResult %d)", (int)vr);
    why = buf;
  }
  if (why.empty() && (vr = importDmaBuf(w, fd, P, imp)) != VK_SUCCESS) {  // importDmaBuf owns fd
    snprintf(buf, sizeof buf, "importing it failed (VkResult %d%s)", (int)vr,
             vr == VK_ERROR_INVALID_EXTERNAL_HANDLE ? ": no common memory type, is VRAMShare's nvidia-drm with "
                                                      "peer_vidmem_dmabuf=1 loaded?" : "");
    why = buf;
  }
  if (why.empty() && ((vr = allocPlain(w, P, false, src, nullptr)) != VK_SUCCESS ||
                      (vr = allocPlain(w, 256, true, wHost, &wMap)) != VK_SUCCESS ||
                      (vr = allocPlain(r, P, true, rHost, &rMap)) != VK_SUCCESS)) {
    snprintf(buf, sizeof buf, "allocating the check's buffers failed (VkResult %d)", (int)vr);
    why = buf;
  }
  if (why.empty()) {
    memset(wMap, 0, 256);
    vr = runOnce(w, [&](VkCommandBuffer cb) {
      vkCmdFillBuffer(cb, src.b, 0, P, pattern);
      transferBarrier(cb, VK_ACCESS_TRANSFER_READ_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT);
      VkBufferCopy across{0, 0, P};
      vkCmdCopyBuffer(cb, src.b, imp.b, 1, &across);
      transferBarrier(cb, VK_ACCESS_TRANSFER_READ_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT);
      VkBufferCopy back{P - 16, 0, 16};
      vkCmdCopyBuffer(cb, imp.b, wHost.b, 1, &back);
      transferBarrier(cb, VK_ACCESS_HOST_READ_BIT, VK_PIPELINE_STAGE_HOST_BIT);
    });
    if (vr != VK_SUCCESS) {
      snprintf(buf, sizeof buf, "the copy across did not finish (VkResult %d)", (int)vr);
      why = buf;
      stuck = vr == VK_TIMEOUT;
    }
  }
  if (why.empty()) {
    vr = runOnce(r, [&](VkCommandBuffer cb) {
      VkBufferCopy all{0, 0, P};
      vkCmdCopyBuffer(cb, rmem.b, rHost.b, 1, &all);
      transferBarrier(cb, VK_ACCESS_HOST_READ_BIT, VK_PIPELINE_STAGE_HOST_BIT);
    });
    if (vr != VK_SUCCESS) {
      snprintf(buf, sizeof buf, "reading the result back failed (VkResult %d)", (int)vr);
      why = buf;
      stuck = vr == VK_TIMEOUT;
    }
  }
  if (why.empty()) {
    const uint32_t* got = (const uint32_t*)rMap;
    size_t words = P / 4, missing = 0;
    for (size_t i = 0; i < words; i++) missing += got[i] != pattern;
    const uint32_t* back = (const uint32_t*)wMap;
    int badBack = 0;
    for (int i = 0; i < 4; i++) badBack += back[i] != pattern;
    if (missing) {
      snprintf(buf, sizeof buf, "%zu of %zu words written across did not land", missing, words);
      why = buf;
    } else if (badBack) {
      snprintf(buf, sizeof buf, "every word landed, but reading them back across gave other values (0x%08x)", back[0]);
      why = buf;
    }
  }
  if (!stuck) {
    freeMem(w, imp);
    freeMem(w, src);
    freeMem(w, wHost);
    freeMem(r, rHost);
    freeMem(r, rmem);
  }
  return why;
}

// The slowest PCIe link between a card and its root port: every device on its sysfs path (the card, any switch or
// chipset ports, the root port), each one's current speed and width. Unknown values count as slow.
struct VramshareLink {
  bool known = false;
  double gts = 0, maxGts = 0;  // current speed of the slowest link, and the most that link could run at
  int width = 0;
  char at[16] = "";            // the device that reported it
};
VramshareLink vramshareLinkBus(const char* busId) {
  VramshareLink l;
  char bus[32] = "";
  snprintf(bus, sizeof bus, "%s", busId);
  for (char* c = bus; *c; c++) *c = (char)tolower((unsigned char)*c);
  char real[PATH_MAX];
  if (realpath((std::string("/sys/bus/pci/devices/") + bus).c_str(), real) == nullptr) return l;
  std::string path(real);
  size_t pos = 0;
  while (pos < path.size()) {
    size_t next = path.find('/', pos + 1);
    if (next == std::string::npos) next = path.size();
    std::string comp = path.substr(pos + 1, next - pos - 1);
    pos = next;
    if (comp.size() != 12 || comp[4] != ':' || comp[7] != ':' || comp[10] != '.') continue;  // 0000:2b:00.0
    auto readFile = [&](const char* name, char* out, size_t n) {
      out[0] = 0;
      FILE* f = fopen(("/sys/bus/pci/devices/" + comp + "/" + name).c_str(), "r");
      if (f == nullptr) return false;
      bool ok = fgets(out, (int)n, f) != nullptr;
      fclose(f);
      return ok;
    };
    char sp[64], wd[64], mx[64];
    if (!readFile("current_link_speed", sp, sizeof sp)) continue;  // no link of its own
    readFile("current_link_width", wd, sizeof wd);
    readFile("max_link_speed", mx, sizeof mx);
    double gts = atof(sp), maxGts = atof(mx);
    int width = atoi(wd);
    if (!l.known || gts < l.gts || (gts == l.gts && width < l.width)) {
      l.gts = gts;
      l.maxGts = maxGts;
      snprintf(l.at, sizeof l.at, "%s", comp.c_str());
    }
    if (!l.known || width < l.width) l.width = width;
    l.known = true;
  }
  return l;
}
VramshareLink vramshareLink(int cudaDev) {
  char bus[32] = "";
  if (cudaDeviceGetPCIBusId(bus, sizeof bus, cudaDev) != cudaSuccess) return VramshareLink{};
  return vramshareLinkBus(bus);
}
bool vramshareLinkFast(const VramshareLink& l) { return l.known && l.gts >= 8.0 && l.width >= 4; }

// ------------------------------------------------------------ read or write: the automatic choice
// On some boards a card cannot write into another one faster than through host memory, while reading across is fast:
// two cards on CPU ports of an x16 slot split four ways on an AMD B550 with a Ryzen 3000 (2026-11-29: writes 2.11 GB/s,
// as host memory, reads 2.76). The pair check then times both ways, both cards at once as a ring moves data, and lets
// both receivers pull (fetch their data) when reading is clearly faster (NCCL_VRAMSHARE_AUTO_PULL, default 1) and
// every other pair of the communicator's GPUs on this host reads faster too (vramshareMachineMode). Only between two
// cards that sit directly on CPU root ports: reads through an AMD chipset are slow (0.9 GB/s), and two cards reading
// each other through a B550's chipset reset the machine (2026-11-29), so the read timing never runs there. Never with
// NCCL_VRAMSHARE_NOREAD set (the user decides), NCCL_VRAMSHARE_CHECK=0 or an ordering other than readback.
const double VRAMSHARE_PULL_MARGIN = 1.15;  // reading must be at least this much faster
const VkDeviceSize VRAMSHARE_TIME_BYTES = 4 << 20;
// 128 MiB per card per timing: with 32 MiB the writes on the split slot varied between runs (read/write 1.04-1.22,
// the same pair choosing differently); with 128 MiB 1.24-1.28 in every run, one process or several, against 1.31 in
// the all-reduce itself (2026-11-29). Two timed rounds after a warm-up round; about 0.3 s per pair that qualifies.
const int VRAMSHARE_TIME_COPIES = 32;
const int VRAMSHARE_TIME_ROUNDS = 2;
// NCCL_VRAMSHARE_AUTO_PULL: 1 (the default) read mode only when every pair of the communicator's GPUs on the machine
// reads faster (vramshareReadMode), 2 each pair on its own (a card may then pull on one pair and push on another),
// 0 never. 0 here also when the automatic choice cannot run (NOREAD, CHECK=0, release ordering).
int vramshareAutoPullSetting() {
  static int v = -1;
  if (v < 0) {
    const char* e = vramshareEnv("NCCL_VRAMSHARE_AUTO_PULL");
    const char* nr = vramshareEnv("NCCL_VRAMSHARE_NOREAD");
    const char* ck = vramshareEnv("NCCL_VRAMSHARE_CHECK");
    int s = e ? atoi(e) : 1;
    if (s != 0 && s != 2) s = 1;
    v = (!(nr && nr[0]) && !(ck && strcmp(ck, "0") == 0) && vramshareOrderSetting() == VRAMSHARE_ORDER_READBACK) ? s : 0;
  }
  return v;
}
bool vramshareAutoPullAllowed() { return vramshareAutoPullSetting() != 0; }
// Directly on a CPU root port: the card's sysfs path holds one PCI bridge (the root port) above it; a chipset or a
// PCIe switch adds more (0000:00:01.2/0000:02:00.2/0000:03:00.0/0000:04:00.0 for a card behind a B550's chipset).
bool vramshareOnRootPort(const char* busId) {
  char bus[32] = "";
  snprintf(bus, sizeof bus, "%s", busId);
  for (char* c = bus; *c; c++) *c = (char)tolower((unsigned char)*c);
  char real[PATH_MAX];
  if (realpath((std::string("/sys/bus/pci/devices/") + bus).c_str(), real) == nullptr) return false;
  std::string path(real);
  int devices = 0;
  size_t pos = 0;
  while (pos < path.size()) {
    size_t next = path.find('/', pos + 1);
    if (next == std::string::npos) next = path.size();
    std::string comp = path.substr(pos + 1, next - pos - 1);
    pos = next;
    if (comp.size() == 12 && comp[4] == ':' && comp[7] == ':' && comp[10] == '.') devices++;
  }
  return devices == 2;
}

// ------------------------------------------------------------ two cards on two older Intel CPU sockets
// Cards under two Intel I/O hubs, one per CPU socket, of the X58/5520 IOH and the Sandy Bridge-EP to Broadwell-EP/EX
// generations (dual-socket X79 / X99 / C602 / C612 boards, Xeon E5 / E7 v1-v4): these hubs pass peer traffic between
// each other very slowly, and NVIDIA's driver refuses CUDA P2P between them for that reason (IOH_TOPOLOGY_NOT_SUPPORTED,
// "TNS" in nvidia-smi topo -p2p; its _kp2pCapsGetStatusOverPcie, the same root ports and test as here). VRAMShare
// across two X99 sockets: writes 0.30 GB/s, reads 0.95 GB/s, against 11.4 GB/s through host memory (two Tesla P40s,
// VRAMShare issue 2, 2026-12-03); CUDA P2P forced across four Broadwell-EX sockets: 0.24 / 1.3 GB/s. Such a pair goes
// through host memory like a refused one; NCCL_VRAMSHARE_CROSS_SOCKET=1 takes it anyway (for measuring).
struct VramshareRootPort {
  bool known = false;
  int domain = 0, bus = 0;
  unsigned vendor = 0, device = 0;
  char at[16] = "";
};
// The card's root port: the first PCI device below the root bus in its sysfs path (pci0000:80/0000:80:02.0/...).
// NCCL_VRAMSHARE_TEST_SYSFS=<dir> reads <dir>/<bus id> instead of /sys/bus/pci/devices/<bus id> here (and only here):
// a made-up two-socket layout around a machine's real cards, for testing the refusal without such a machine.
VramshareRootPort vramshareRootPort(const char* busId) {
  VramshareRootPort r;
  const char* ts = vramshareEnv("NCCL_VRAMSHARE_TEST_SYSFS");
  const std::string devs = ts && ts[0] ? std::string(ts) + "/" : std::string("/sys/bus/pci/devices/");
  char bus[32] = "";
  snprintf(bus, sizeof bus, "%s", busId);
  for (char* c = bus; *c; c++) *c = (char)tolower((unsigned char)*c);
  char real[PATH_MAX];
  if (realpath((devs + bus).c_str(), real) == nullptr) return r;
  std::string path(real);
  size_t pos = 0;
  while (pos < path.size()) {
    size_t next = path.find('/', pos + 1);
    if (next == std::string::npos) next = path.size();
    std::string comp = path.substr(pos + 1, next - pos - 1);
    pos = next;
    unsigned d, b, dev, fn;
    char x;
    if (comp.size() != 12 || sscanf(comp.c_str(), "%x:%x:%x.%x%c", &d, &b, &dev, &fn, &x) != 4) continue;
    if (comp == bus) return r;  // the card itself sits on the root bus: no root port of its own
    auto hex = [&](const char* name, unsigned* v) {
      FILE* f = fopen((devs + comp + "/" + name).c_str(), "r");
      bool ok = f && fscanf(f, "%x", v) == 1;
      if (f) fclose(f);
      return ok;
    };
    if (!hex("vendor", &r.vendor) || !hex("device", &r.device)) return r;
    r.domain = (int)d;
    r.bus = (int)b;
    snprintf(r.at, sizeof r.at, "%s", comp.c_str());
    r.known = true;
    return r;
  }
  return r;
}
bool vramshareIntelIohPort(const VramshareRootPort& r) {
  if (!r.known || r.vendor != 0x8086) return false;
  unsigned d = r.device;
  return (d >= 0x3408 && d <= 0x3411) || d == 0x3420 || d == 0x3421 || (d >= 0x3c02 && d <= 0x3c0b) ||
         (d >= 0x0e02 && d <= 0x0e0b) || (d >= 0x2f01 && d <= 0x2f0b) || (d >= 0x6f01 && d <= 0x6f0b);
}
bool vramshareCrossSocketAllowed() {
  static int v = -1;
  if (v < 0) {
    const char* e = vramshareEnv("NCCL_VRAMSHARE_CROSS_SOCKET");
    v = e && atoi(e) == 1;
  }
  return v == 1;
}
// Two cards under such root ports on different root buses (two sockets): true with the reason in *why, unless
// NCCL_VRAMSHARE_CROSS_SOCKET=1. Both ends of a pair read the same sysfs, so they decide the same.
bool vramshareAcrossIntelIoh(const char* busA, const char* busB, std::string* why) {
  if (vramshareCrossSocketAllowed()) return false;
  VramshareRootPort ra = vramshareRootPort(busA), rb = vramshareRootPort(busB);
  if (!vramshareIntelIohPort(ra) || !vramshareIntelIohPort(rb) || (ra.domain == rb.domain && ra.bus == rb.bus)) return false;
  char buf[256];
  snprintf(buf, sizeof buf, "the cards sit on two Intel CPU sockets (root ports %s [8086:%04x] and %s [8086:%04x]), "
           "which pass peer traffic slower than host memory does (CUDA P2P is refused there too); "
           "NCCL_VRAMSHARE_CROSS_SOCKET=1 takes the pair anyway", ra.at, ra.device, rb.at, rb.device);
  *why = buf;
  return true;
}

// Like runOnce, on two cards at once: both command buffers submitted, then both waited for. *sec: from the first
// submission until both fences.
template <typename FA, typename FB>
VkResult runTwo(VramshareGpu* ga, FA recA, VramshareGpu* gb, FB recB, double* sec) {
  struct One { VramshareGpu* g; VkCommandPool pool; VkCommandBuffer cb; VkFence fence; } o[2] = {{ga, {}, {}, {}}, {gb, {}, {}, {}}};
  VkResult r = VK_SUCCESS;
  for (int i = 0; i < 2 && r == VK_SUCCESS; i++) {
    VkCommandPoolCreateInfo cpi{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
    cpi.queueFamilyIndex = o[i].g->lanes[0].qf;
    r = vkCreateCommandPool(o[i].g->dev, &cpi, nullptr, &o[i].pool);
    VkCommandBufferAllocateInfo ai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    ai.commandPool = o[i].pool;
    ai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    ai.commandBufferCount = 1;
    if (r == VK_SUCCESS) r = vkAllocateCommandBuffers(o[i].g->dev, &ai, &o[i].cb);
    VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
    if (r == VK_SUCCESS) r = vkCreateFence(o[i].g->dev, &fci, nullptr, &o[i].fence);
    if (r == VK_SUCCESS) {
      VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
      bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
      vkBeginCommandBuffer(o[i].cb, &bi);
      if (i == 0) recA(o[i].cb); else recB(o[i].cb);
      vkEndCommandBuffer(o[i].cb);
    }
  }
  uint64_t t0 = clockNano();
  for (int i = 0; i < 2 && r == VK_SUCCESS; i++) {
    VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
    si.commandBufferCount = 1;
    si.pCommandBuffers = &o[i].cb;
    std::lock_guard<std::mutex> lk(*o[i].g->lanes[0].lock);
    r = vkQueueSubmit(o[i].g->lanes[0].q, 1, &si, o[i].fence);
  }
  for (int i = 0; i < 2 && r == VK_SUCCESS; i++)
    r = vkWaitForFences(o[i].g->dev, 1, &o[i].fence, VK_TRUE, 10ull * 1000 * 1000 * 1000);
  *sec = (clockNano() - t0) / 1e9;
  if (r == VK_TIMEOUT) return r;  // the copies may still run: leave everything alone
  for (int i = 0; i < 2; i++) {
    if (o[i].fence) vkDestroyFence(o[i].g->dev, o[i].fence, nullptr);
    if (o[i].pool) vkDestroyCommandPool(o[i].g->dev, o[i].pool, nullptr);
  }
  return r;
}

// `n` copies of `bytes` from `from` to `to`, recorded into cb (no barrier between them: one stream of traffic).
void recordCopies(VkCommandBuffer cb, VkBuffer from, VkBuffer to, VkDeviceSize bytes, int n) {
  VkBufferCopy c{0, 0, bytes};
  for (int i = 0; i < n; i++) vkCmdCopyBuffer(cb, from, to, 1, &c);
}

// Times both ways between two cards of this process, both at once: each writes into the other's memory, then each
// reads from the other's. A warm-up round (idle cards run their links slow), then the best of VRAMSHARE_TIME_ROUNDS; GB/s over both cards' bytes. false if anything failed (then: write mode).
bool vramshareTimePair(VramshareGpu* ga, VramshareGpu* gb, double* wGBs, double* rGBs) {
  const VkDeviceSize T = VRAMSHARE_TIME_BYTES;
  const int N = VRAMSHARE_TIME_COPIES;
  VramshareMem regA, regB, impA, impB, srcA, srcB;  // impA: a's region imported by b; impB: b's region in a
  int fdA = -1, fdB = -1;
  bool ok = allocExportable(ga, T, VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT, regA) == VK_SUCCESS &&
            allocExportable(gb, T, VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT, regB) == VK_SUCCESS &&
            exportFd(ga, regA, VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT, &fdA) == VK_SUCCESS &&
            importDmaBuf(gb, fdA, T, impA) == VK_SUCCESS &&
            exportFd(gb, regB, VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT, &fdB) == VK_SUCCESS &&
            importDmaBuf(ga, fdB, T, impB) == VK_SUCCESS && allocPlain(ga, T, false, srcA, nullptr) == VK_SUCCESS &&
            allocPlain(gb, T, false, srcB, nullptr) == VK_SUCCESS;
  bool stuck = false;
  double bestW = 1e30, bestR = 1e30, sec = 0;
  for (int round = 0; ok && round < 1 + VRAMSHARE_TIME_ROUNDS; round++) {
    VkResult r1 = runTwo(ga, [&](VkCommandBuffer cb) { recordCopies(cb, srcA.b, impB.b, T, N); },
                         gb, [&](VkCommandBuffer cb) { recordCopies(cb, srcB.b, impA.b, T, N); }, &sec);
    if (r1 == VK_SUCCESS && round > 0 && sec < bestW) bestW = sec;
    VkResult r2 = r1 != VK_SUCCESS ? r1
                  : runTwo(ga, [&](VkCommandBuffer cb) { recordCopies(cb, impB.b, srcA.b, T, N); },
                           gb, [&](VkCommandBuffer cb) { recordCopies(cb, impA.b, srcB.b, T, N); }, &sec);
    if (r2 == VK_SUCCESS && round > 0 && sec < bestR) bestR = sec;
    if (r1 != VK_SUCCESS || r2 != VK_SUCCESS) {
      ok = false;
      stuck = r1 == VK_TIMEOUT || r2 == VK_TIMEOUT;
    }
  }
  if (!stuck) {
    freeMem(ga, impB);
    freeMem(gb, impA);
    freeMem(ga, srcA);
    freeMem(gb, srcB);
    freeMem(ga, regA);
    freeMem(gb, regB);
  }
  if (!ok) return false;
  *wGBs = 2.0 * N * T / bestW / 1e9;
  *rGBs = 2.0 * N * T / bestR / 1e9;
  return true;
}

struct VramsharePair {
  bool done = false, ok = false;
  int order = VRAMSHARE_ORDER_READBACK;
  bool pull = false;          // both receivers fetch their data (the automatic choice)
  int direct = -1;            // direct mode's CUDA import both ways (vramsharePairDirect): -1 not tried, 0 fails, 1 works
};
std::mutex g_pairMu;
std::map<std::pair<int, int>, VramsharePair> g_pairs;
const VkDeviceSize VRAMSHARE_PROBE_BYTES_DIRECT = 2 << 20;  // direct mode's import check (vramsharePairDirect)

// The check and the ordering for CUDA devices a and b (either order: both ends of a connection get the same answer).
VramsharePair vramsharePair(int devA, int devB) {
  int a = devA < devB ? devA : devB, b = devA < devB ? devB : devA;
  std::lock_guard<std::mutex> lk(g_pairMu);
  VramsharePair& p = g_pairs[std::make_pair(a, b)];
  if (p.done) return p;
  p.done = true;
  char busA[32] = "?", busB[32] = "?";
  cudaDeviceGetPCIBusId(busA, sizeof busA, a);
  cudaDeviceGetPCIBusId(busB, sizeof busB, b);
  VramshareGpu* ga = vramshareGpu(a);
  VramshareGpu* gb = vramshareGpu(b);
  if (ga == nullptr || gb == nullptr) {
    VRAMSHARE_FALLBACK("VRAMShare: CUDA devices %d (%s) and %d (%s): no Vulkan device for one of them; this pair goes through host "
         "memory", a, busA, b, busB);
    return p;
  }
  std::string ioh;
  if (vramshareAcrossIntelIoh(busA, busB, &ioh)) {
    VRAMSHARE_FALLBACK("VRAMShare: CUDA devices %d (%s) and %d (%s): %s. This pair goes through host memory instead", a, busA,
         b, busB, ioh.c_str());
    return p;
  }
  const char* ck = vramshareEnv("NCCL_VRAMSHARE_CHECK");
  bool check = !(ck && strcmp(ck, "0") == 0);
  // For testing the fallback on a machine where every pair works: NCCL_VRAMSHARE_TEST_REFUSE=<a>,<b> (CUDA devices)
  // refuses that pair as if its check had failed.
  const char* tr = vramshareEnv("NCCL_VRAMSHARE_TEST_REFUSE");
  int ra = -1, rb = -1;
  if (tr && sscanf(tr, "%d,%d", &ra, &rb) == 2 && ((ra == a && rb == b) || (ra == b && rb == a))) {
    VRAMSHARE_FALLBACK("VRAMShare: CUDA devices %d (%s) and %d (%s): refused by NCCL_VRAMSHARE_TEST_REFUSE; this pair goes through "
         "host memory instead", a, busA, b, busB);
    return p;
  }
  uint32_t pattern = 0x5d3a0000u ^ ((uint32_t)a << 12) ^ ((uint32_t)b << 4) ^ (uint32_t)getpid();
  if (pattern == 0) pattern = 0x5d3a5d3a;
  if (check) {
    std::string why = probeDirection(ga, gb, pattern);
    int from = a, to = b;
    if (why.empty()) {
      why = probeDirection(gb, ga, ~pattern);
      from = b;
      to = a;
    }
    if (!why.empty()) {
      bool lost = why.find("did not land") != std::string::npos || why.find("reading them back") != std::string::npos;
      VRAMSHARE_FALLBACK("VRAMShare: CUDA device %d (%s) -> %d (%s): %s. This pair goes through host memory instead%s", from,
           from == a ? busA : busB, to, to == a ? busA : busB, why.c_str(),
           lost ? " (two cards behind one chipset cannot reach each other)" : "");
      return p;
    }
  }
  p.ok = true;
  p.order = vramshareOrderSetting();
  if (check && vramshareAutoPullAllowed()) {
    if (vramshareOnRootPort(busA) && vramshareOnRootPort(busB)) {
      double w = 0, r = 0;
      if (vramshareTimePair(ga, gb, &w, &r)) {
        p.pull = r >= VRAMSHARE_PULL_MARGIN * w;
        INFO(NCCL_INIT, "VRAMShare: CUDA devices %d and %d, both ways at once: writing across %.2f GB/s, reading across "
             "%.2f GB/s: %s", a, b, w, r, p.pull ? "read mode (each card fetches its data; NCCL_VRAMSHARE_AUTO_PULL=0 "
             "turns it off)" : "write mode");
      } else {
        INFO(NCCL_INIT, "VRAMShare: CUDA devices %d and %d: timing both ways failed: write mode", a, b);
      }
    } else {
      INFO(NCCL_INIT, "VRAMShare: CUDA devices %d and %d: write mode (read mode only between two cards directly on CPU "
           "root ports; %s has a chipset or switch in between)", a, b, vramshareOnRootPort(busA) ? busB : busA);
    }
  }
  VramshareLink la = vramshareLink(a), lb = vramshareLink(b);
  if (p.order == VRAMSHARE_ORDER_RELEASE) {
    // release forced: warn about what is known to break it on this pair. A card that saves power runs its link slow
    // when idle and speeds it up under load: more traffic before believing a slow reading.
    for (int i = 0; check && i < 3 && (!vramshareLinkFast(la) || !vramshareLinkFast(lb)) &&
                    ((la.known && la.gts < 8.0 && la.maxGts >= 8.0) || (lb.known && lb.gts < 8.0 && lb.maxGts >= 8.0));
         i++) {
      probeDirection(ga, gb, pattern);
      probeDirection(gb, ga, ~pattern);
      la = vramshareLink(a);
      lb = vramshareLink(b);
    }
    cudaDeviceProp pa, pb;
    memset(&pa, 0, sizeof pa);
    memset(&pb, 0, sizeof pb);
    cudaGetDeviceProperties(&pa, a);
    cudaGetDeviceProperties(&pb, b);
    if (!vramshareLinkFast(la) || !vramshareLinkFast(lb)) {
      const VramshareLink& s = !vramshareLinkFast(la) ? la : lb;
      WARN("VRAMShare: NCCL_VRAMSHARE_ORDER=release with a slow link at %s (%.1f GT/s x%d), CUDA devices %d and %d: "
           "release lets wrong values through on slow links; use readback (the default)", s.at, s.gts, s.width, a, b);
    } else if (pa.major < 6 || pb.major < 6) {
      WARN("VRAMShare: NCCL_VRAMSHARE_ORDER=release with %s (older than Pascal): it let wrong values through on a "
           "GTX 750 Ti; use readback (the default)", pa.major < 6 ? pa.name : pb.name);
    }
  }
  INFO(NCCL_INIT, "VRAMShare: CUDA devices %d (%s) and %d (%s): %s; slowest links %.1f GT/s x%d (%s), %.1f GT/s x%d (%s); "
       "ordering %s%s", a, busA, b, busB, check ? "writes and read-backs across checked both ways" : "not checked",
       la.gts, la.width, la.at, lb.gts, lb.width, lb.at, vramshareOrderName(p.order), p.pull ? ", read mode" : "");
  return p;
}

// Direct mode for CUDA devices a and b in this process: each imports a region of the other's memory with CUDA
// (probeCudaImport), once per pair. Asked only for communicators in direct mode (vramshareCanConnect).
bool vramsharePairDirect(int devA, int devB) {
  int a = devA < devB ? devA : devB, b = devA < devB ? devB : devA;
  std::lock_guard<std::mutex> lk(g_pairMu);
  VramsharePair& p = g_pairs[std::make_pair(a, b)];
  if (p.direct >= 0) return p.direct == 1;
  p.direct = 0;
  VramshareGpu* ga = vramshareGpu(a);
  VramshareGpu* gb = vramshareGpu(b);
  if (ga == nullptr || gb == nullptr) return false;
  std::string why;
  int from = a, to = b;
  for (int k = 0; k < 2 && why.empty(); k++) {
    VramshareGpu* owner = k == 0 ? gb : ga;
    from = k == 0 ? a : b;
    to = k == 0 ? b : a;
    VramshareMem m;
    int fd = -1;
    VkResult vr = allocExportable(owner, VRAMSHARE_PROBE_BYTES_DIRECT, VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT, m);
    if (vr == VK_SUCCESS) vr = exportFd(owner, m, VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT, &fd);
    if (vr != VK_SUCCESS) {
      why = "sharing 2 MiB of its memory failed (VkResult " + std::to_string((int)vr) + ")";
    } else {
      why = probeCudaImport(from, fd, VRAMSHARE_PROBE_BYTES_DIRECT);
    }
    if (fd >= 0) close(fd);
    if (m.m != VK_NULL_HANDLE) freeMem(owner, m);
  }
  if (!why.empty()) {
    char busF[32] = "?", busT[32] = "?";
    cudaDeviceGetPCIBusId(busF, sizeof busF, from);
    cudaDeviceGetPCIBusId(busT, sizeof busT, to);
    VRAMSHARE_FALLBACK("VRAMShare: CUDA device %d (%s) -> %d (%s): direct mode cannot map the other card's memory: %s. "
         "This pair goes through host memory instead", from, busF, to, busT, why.c_str());
    return false;
  }
  p.direct = 1;
  INFO(NCCL_INIT, "VRAMShare: CUDA devices %d and %d: direct mode's CUDA import checked both ways", a, b);
  return true;
}

// ------------------------------------------------------------ the pair check across processes (helpers)
// For GPUs driven by different processes the two halves of probeDirection run in different processes: the owner
// exports a region of its memory to the writer's process, the writer writes and reads back (probeWrite), and after a
// barrier the owner checks its own memory (probeOwn). ncclVramshareInitPairs runs both, collectively.
const VkDeviceSize VRAMSHARE_PROBE_BYTES = 4 << 20;
uint32_t vramshareProbePattern(uint64_t commHash, int writer, int owner) {
  uint32_t p = 0x5d3a0000u ^ ((uint32_t)writer << 12) ^ ((uint32_t)owner << 4) ^ (uint32_t)(commHash ^ (commHash >> 32));
  return p ? p : 0x5d3a5d3a;
}

// Writer half: imports `fd` (the owner's region; owned here from now on), writes `pattern` over it with w's copy
// engine and reads the last 16 bytes back across. "" when the read-back saw the pattern.
std::string probeWrite(VramshareGpu* w, int fd, uint32_t pattern) {
  const VkDeviceSize P = VRAMSHARE_PROBE_BYTES;
  VramshareMem imp, src, wHost;
  void* wMap = nullptr;
  char buf[192];
  bool stuck = false;
  std::string why;
  VkResult vr = importDmaBuf(w, fd, P, imp);
  if (vr != VK_SUCCESS) {
    snprintf(buf, sizeof buf, "importing its memory failed (VkResult %d%s)", (int)vr,
             vr == VK_ERROR_INVALID_EXTERNAL_HANDLE ? ": no common memory type, is VRAMShare's nvidia-drm with "
                                                      "peer_vidmem_dmabuf=1 loaded?" : "");
    return buf;
  }
  if ((vr = allocPlain(w, P, false, src, nullptr)) != VK_SUCCESS || (vr = allocPlain(w, 256, true, wHost, &wMap)) != VK_SUCCESS) {
    snprintf(buf, sizeof buf, "allocating the check's buffers failed (VkResult %d)", (int)vr);
    why = buf;
  }
  if (why.empty()) {
    memset(wMap, 0, 256);
    vr = runOnce(w, [&](VkCommandBuffer cb) {
      vkCmdFillBuffer(cb, src.b, 0, P, pattern);
      transferBarrier(cb, VK_ACCESS_TRANSFER_READ_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT);
      VkBufferCopy across{0, 0, P};
      vkCmdCopyBuffer(cb, src.b, imp.b, 1, &across);
      transferBarrier(cb, VK_ACCESS_TRANSFER_READ_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT);
      VkBufferCopy back{P - 16, 0, 16};
      vkCmdCopyBuffer(cb, imp.b, wHost.b, 1, &back);
      transferBarrier(cb, VK_ACCESS_HOST_READ_BIT, VK_PIPELINE_STAGE_HOST_BIT);
    });
    if (vr != VK_SUCCESS) {
      snprintf(buf, sizeof buf, "the copy across did not finish (VkResult %d)", (int)vr);
      why = buf;
      stuck = vr == VK_TIMEOUT;
    }
  }
  if (why.empty()) {
    const uint32_t* back = (const uint32_t*)wMap;
    int bad = 0;
    for (int i = 0; i < 4; i++) bad += back[i] != pattern;
    if (bad) {
      snprintf(buf, sizeof buf, "reading back across gave other values (0x%08x)", back[0]);
      why = buf;
    }
  }
  if (!stuck) {
    freeMem(w, imp);
    freeMem(w, src);
    freeMem(w, wHost);
  }
  return why;
}

// Owner half: copies its own region out and counts the words that are not `pattern`. "" when every word landed.
std::string probeOwn(VramshareGpu* r, const VramshareMem& region, uint32_t pattern) {
  const VkDeviceSize P = VRAMSHARE_PROBE_BYTES;
  VramshareMem rHost;
  void* rMap = nullptr;
  char buf[192];
  VkResult vr = allocPlain(r, P, true, rHost, &rMap);
  if (vr != VK_SUCCESS) {
    snprintf(buf, sizeof buf, "allocating the check's buffers failed (VkResult %d)", (int)vr);
    return buf;
  }
  vr = runOnce(r, [&](VkCommandBuffer cb) {
    VkBufferCopy all{0, 0, P};
    vkCmdCopyBuffer(cb, region.b, rHost.b, 1, &all);
    transferBarrier(cb, VK_ACCESS_HOST_READ_BIT, VK_PIPELINE_STAGE_HOST_BIT);
  });
  if (vr != VK_SUCCESS) {
    snprintf(buf, sizeof buf, "reading the result back failed (VkResult %d)", (int)vr);
    if (vr != VK_TIMEOUT) freeMem(r, rHost);
    return buf;
  }
  const uint32_t* got = (const uint32_t*)rMap;
  size_t words = P / 4, missing = 0;
  for (size_t i = 0; i < words; i++) missing += got[i] != pattern;
  freeMem(r, rHost);
  if (missing) {
    snprintf(buf, sizeof buf, "%zu of %zu words written across did not land", missing, words);
    return buf;
  }
  return "";
}

bool vramshareSameProcess(const struct ncclPeerInfo* a, const struct ncclPeerInfo* b) {
  return a->hostHash == b->hostHash && a->pidHash == b->pidHash;
}

// The ordering for a connection, decided by the receiver: the in-process pair check's answer, or (another process:
// the collective check passed, or canConnect would have refused) this process's setting.
int vramshareOrderFor(const struct ncclPeerInfo* me, const struct ncclPeerInfo* peer) {
  return vramshareSameProcess(me, peer) ? vramsharePair(me->cudaDev, peer->cudaDev).order : vramshareOrderSetting();
}

// Hands `fd` (this process) to `peer`'s proxy process; returns its number there, or -1. Closes fd in any case.
int vramshareSendFd(struct ncclComm* comm, int peer, int fd) {
  if (fd < 0) return -1;
  int out = -1;
  if (comm->gproxyConn[peer].initialized ||
      ncclProxyConnect(comm, TRANSPORT_P2P, 1, peer, &comm->gproxyConn[peer]) == ncclSuccess) {
    ncclIpcFd local = fd, remote = NCCL_INVALID_IPC_FD;
    if (ncclProxyClientBatchQueryFdBlocking(comm, &comm->gproxyConn[peer], &local, &remote, 1) == ncclSuccess)
      out = (int)remote;
  }
  close(fd);
  return out;
}

struct vramshareCopier {  // the proxy side that copies (the sender's when pushing, the receiver's when pulling)
  VramshareGpu* gpu = nullptr;
  VramshareLane* lane = nullptr;     // gpu->lanes[0] when pushing, [1] when pulling (copierInit)
  VramshareMem src, dst;             // one of them imported through VRAMShare
  VramshareMem scratch;              // push: the read-back target
  VkDeviceSize dstOff = 0, srcOff = 0;
  struct ncclRecvMem* posted = nullptr;  // the sender's kernel posts its tail / sizes here (pinned)
  struct vramshareShared* shared = nullptr;   // pinned: head (receiver's kernel) and tail (raised after each copy)
  int mode = 0;
  int order = VRAMSHARE_ORDER_READBACK;  // push: the pair's ordering (vramsharePair, sent by the receiver)
  VkCommandPool pool{};
  VkCommandBuffer cbs[NCCL_STEPS]{};
  VkFence fences[NCCL_STEPS]{};
  int units[NCCL_STEPS]{};          // steps (in sliceSteps) carried by the submission whose first step is in this slot
  uint64_t step = 0;
  // NCCL_VRAMSHARE_PROFILE=1: what each step costs, printed when the connection closes (copierFree)
  bool profile = false;
  int peerRank = -1;
  uint64_t subNs[NCCL_STEPS]{};     // when the submission in this slot went to the queue
  uint64_t nSub = 0, nSteps = 0, bytes = 0, recordNs = 0, latNs = 0, latMaxNs = 0, firstNs = 0, lastNs = 0;
  uint64_t polls = 0;               // fence checks that found it not done yet
};

struct vramshareProxyBase {  // what the progress loop finds in connection->transportResources (both proxies)
  vramshareCopier* copier = nullptr;
};

struct vramshareSendProxy : vramshareProxyBase {  // the sender's proxy: owns the sender's buffer and the pinned control memory
  VramshareGpu* gpu = nullptr;
  VramshareMem local;                // the sender's Simple buffer (dma-buf for a pulling receiver + opaque fd for CUDA)
  cudaExternalMemory_t ext = nullptr;
  void* devPtr = nullptr;       // for the sender's kernel
  struct ncclRecvMem* ceRecvMem = nullptr;  // pinned: the sender's kernel posts tail / connFifo here (host view)
  struct vramshareShared* shared = nullptr;      // pinned: head and the receiver's tail (host view)
  struct ncclRecvMem* ceRecvMemDev = nullptr;   // the same two as the kernels see them (equal to the host views except
  struct vramshareShared* sharedDev = nullptr;   //   for /dev/shm memory registered with CUDA)
  int xproc = 0;                // the receiver is in another process: both live in one shareable block
  ncclShmIpcDesc_t shmDesc;     // xproc: that block
  size_t buffSize = 0;          // the copier (push mode) is in vramshareProxyBase
};

struct vramshareRecvProxy : vramshareProxyBase {  // the receiver's proxy (pull mode only)
};

struct vramshareConnectInfo {  // CONNECT_SIZE bytes at most
  uint64_t magic;
  int mode;                   // recv -> send: VRAMSHARE_PUSH or VRAMSHARE_PULL
  int order;                  // recv -> send: the pair's ordering (VRAMSHARE_ORDER_*)
  int fd;                    // recv -> send (push): the receive buffer; send -> recv: the send buffer (pull). Another
                             //   process: already handed over, the number is valid in the reader's process
  int xproc;                 // the two ends are in different processes
  int rank;                  // the writer of this info (the sender's proxy rank, for the shareable block's import)
  uint64_t size;
  struct vramshareShared* shared;  // send -> recv (one process)
  struct ncclRecvMem* posted; // send -> recv (pull, one process): where the sender's kernel posts steps
  ncclShmIpcDesc_t shmDesc;   // send -> recv (another process): the block holding both, right after it posted
};
static_assert(sizeof(vramshareConnectInfo) <= CONNECT_SIZE, "VRAMShare connect info too large");
const uint64_t VRAMSHARE_MAGIC = 0x44524d5354524e53ull;  // "DRMSTRNS"

struct vramshareSendResources {
  vramshareSendProxy* proxy = nullptr;
  int direct = 0;               // direct mode: the receiver's block mapped for this GPU's CUDA (imp)
  VramshareCudaImport imp;
};
struct vramshareRecvResources {
  vramshareRecvBuff* buff = nullptr;
  struct vramshareShared* shared = nullptr;     // host view (one process: also what the kernel uses)
  struct vramshareShared* sharedDev = nullptr;  // another process: the imported block as the kernel sees it
  int mode = VRAMSHARE_PUSH;
  int xproc = 0;
  ncclShmIpcDesc_t shmDesc;                    // another process: the import, closed in recvFree
};

bool vramshareNoRead(int cudaDev) {
  const char* nr = vramshareEnv("NCCL_VRAMSHARE_NOREAD");
  if (nr == nullptr || nr[0] == 0) return false;
  char bus[32] = "";
  if (cudaDeviceGetPCIBusId(bus, sizeof bus, cudaDev) != cudaSuccess) return false;
  return strcasestr(bus, nr) != nullptr;
}

// NCCL_VRAMSHARE_SPREAD=1: push copiers take the GPU's two copy lanes in turn (each NCCL channel's copies on its own
// queue, so on their own copy engine where the driver maps queues to engines), instead of all on the push lane.
int vramshareSpreadSetting() {
  static int v = -1;
  if (v < 0) {
    const char* e = vramshareEnv("NCCL_VRAMSHARE_SPREAD");
    v = e ? (atoi(e) != 0) : 0;
  }
  return v;
}

ncclResult_t copierInit(vramshareCopier* c) {
  c->lane = &c->gpu->lanes[c->mode == VRAMSHARE_PULL ? 1 : 0];
  if (c->mode == VRAMSHARE_PUSH && vramshareSpreadSetting()) {
    std::lock_guard<std::mutex> lk(g_mu);
    c->lane = &c->gpu->lanes[(c->gpu->pushes++) & 1];
  }
  const char* pf = vramshareEnv("NCCL_VRAMSHARE_PROFILE");
  c->profile = pf && atoi(pf) != 0;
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
  if (c->mode == VRAMSHARE_PUSH) {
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

// src and dst borrowed (freed by their owners) except the one imported through VRAMShare: `importedDst` says which
void copierFree(vramshareCopier* c, bool importedDst) {
  if (c == nullptr) return;
  if (c->profile && c->nSub) {
    double span = (c->lastNs - c->firstNs) / 1e3;
    INFO(NCCL_INIT | NCCL_PROXY, "VRAMShare profile: %s to rank %d: %lu submissions, %lu steps, %.1f MiB; record+submit %.2f "
         "us each; submit->fence seen %.1f us average, %.1f max; %lu polls not done; %.1f GB/s over %.0f us from the first "
         "submission to the last completion", c->mode == VRAMSHARE_PUSH ? "push" : "pull", c->peerRank,
         (unsigned long)c->nSub, (unsigned long)c->nSteps, c->bytes / 1048576.0, c->recordNs / 1e3 / c->nSub,
         c->latNs / 1e3 / c->nSub, c->latMaxNs / 1e3, (unsigned long)c->polls, span > 0 ? c->bytes / span / 1e3 : 0.0, span);
  }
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
ncclResult_t copierSubmit(vramshareCopier* c, int slot, int stepSize, int size) {
  VkCommandBuffer cb = c->cbs[slot];
  vkResetCommandBuffer(cb, 0);
  vkResetFences(c->gpu->dev, 1, &c->fences[slot]);
  VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
  bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
  vkBeginCommandBuffer(cb, &bi);
  if (size > 0) {
    VkDeviceSize off = (VkDeviceSize)slot * stepSize;
    VkBufferCopy cp{c->srcOff + off, c->dstOff + off, (VkDeviceSize)size};
    bool release = c->mode == VRAMSHARE_PUSH && c->order == VRAMSHARE_ORDER_RELEASE;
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
    if (c->mode == VRAMSHARE_PUSH && c->order == VRAMSHARE_ORDER_READBACK) {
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
    WARN("VRAMShare: vkQueueSubmit: VkResult %d", (int)r);
    return ncclSystemError;
  }
  return ncclSuccess;
}

// Up to NCCL_VRAMSHARE_BATCH steps in one submission (push with readback only): one copy per step in one command
// buffer, then a single 4-byte read-back of the last one. A PCIe read does not pass any earlier write on its path,
// relaxed ordering or not, so one read-back covers every copy before it, and the slow part of a step on links where
// reads across are slow (a read round trip through the CPU's root complex) is paid once per batch. The tail for all of
// them is raised when the batch's fence signals. 1 (the default) = one submission per step, as before.
int vramshareBatchSetting() {
  static int b = -1;
  if (b < 0) {
    const char* e = vramshareEnv("NCCL_VRAMSHARE_BATCH");
    b = e ? atoi(e) : 1;
    if (b < 1) b = 1;
    if (b > NCCL_STEPS) b = NCCL_STEPS;
    if (b > 1) INFO(NCCL_INIT, "VRAMShare: NCCL_VRAMSHARE_BATCH=%d: up to %d steps per copy-engine submission, one read-back each", b, b);
  }
  return b;
}

ncclResult_t copierSubmitBatch(vramshareCopier* c, const int* slots, const int* sizes, int n, int stepSize) {
  VkCommandBuffer cb = c->cbs[slots[0]];
  vkResetCommandBuffer(cb, 0);
  vkResetFences(c->gpu->dev, 1, &c->fences[slots[0]]);
  VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
  bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
  vkBeginCommandBuffer(cb, &bi);
  VkBufferCopy cps[NCCL_STEPS];
  int ncp = 0, last = -1;
  for (int i = 0; i < n; i++) {
    if (sizes[i] <= 0) continue;
    VkDeviceSize off = (VkDeviceSize)slots[i] * stepSize;
    cps[ncp++] = VkBufferCopy{c->srcOff + off, c->dstOff + off, (VkDeviceSize)sizes[i]};
    last = i;
  }
  if (ncp > 0) {
    vkCmdCopyBuffer(cb, c->src.b, c->dst.b, ncp, cps);
    VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    mb.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    mb.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
    vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1, &mb, 0, nullptr, 0, nullptr);
    VkDeviceSize sz = (VkDeviceSize)sizes[last], nb = sz < 4 ? sz : 4;
    VkBufferCopy rb{c->dstOff + (VkDeviceSize)slots[last] * stepSize + sz - nb, 0, nb};
    vkCmdCopyBuffer(cb, c->dst.b, c->scratch.b, 1, &rb);
  }
  vkEndCommandBuffer(cb);
  VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
  si.commandBufferCount = 1;
  si.pCommandBuffers = &cb;
  VkResult r;
  {
    std::lock_guard<std::mutex> lk(*c->lane->lock);
    r = vkQueueSubmit(c->lane->q, 1, &si, c->fences[slots[0]]);
  }
  if (r != VK_SUCCESS) {
    WARN("VRAMShare: vkQueueSubmit: VkResult %d", (int)r);
    return ncclSystemError;
  }
  return ncclSuccess;
}

// The progress loop (both modes): like p2pSendProxyProgress in copy-engine mode. No CUDA call here.
ncclResult_t copierProgress(struct ncclProxyState* proxyState, struct ncclProxyArgs* args) {
  if (args->state == ncclProxyOpReady) {
    for (int s = 0; s < args->nsubs; s++) {
      struct ncclProxySubArgs* sub = args->subs + s;
      vramshareCopier* c = ((vramshareProxyBase*)sub->connection->transportResources)->copier;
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
      vramshareCopier* c = ((vramshareProxyBase*)sub->connection->transportResources)->copier;
      if (proto != NCCL_PROTO_SIMPLE) {
        WARN("VRAMShare: protocol %d is not carried (Simple only); NCCL_VRAMSHARE_NET_SIMPLE must be on", proto);
        return ncclInternalError;
      }
      volatile struct ncclConnFifo* connFifo = c->posted->connFifo;
      volatile uint64_t* postedTail = &c->posted->tail;
      int batch = (c->mode == VRAMSHARE_PUSH && c->order == VRAMSHARE_ORDER_READBACK) ? vramshareBatchSetting() : 1;
      if (batch == 1) {
        if (sub->transmitted < sub->done + NCCL_STEPS && sub->transmitted < sub->nsteps) {
          int buffSlot = (sub->base + sub->transmitted) % NCCL_STEPS;
          if (*postedTail > sub->base + sub->transmitted) {  // the sender's kernel has posted this step
            uint64_t t0 = c->profile ? clockNano() : 0;
            NCCLCHECK(copierSubmit(c, buffSlot, stepSize, connFifo[buffSlot].size));
            if (c->profile) {
              uint64_t t1 = clockNano();
              c->recordNs += t1 - t0;
              c->subNs[buffSlot] = t1;
              c->nSub++;
              c->nSteps++;
              c->bytes += connFifo[buffSlot].size;
              if (!c->firstNs) c->firstNs = t0;
            }
            c->units[buffSlot] = 1;
            sub->transmitted += args->sliceSteps;
            args->idle = 0;
          }
        }
      } else {
        // every step the kernel has posted, up to `batch`, in one submission
        int slots[NCCL_STEPS], sizes[NCCL_STEPS], n = 0;
        uint64_t posted = *postedTail;
        while (n < batch && sub->transmitted + (uint64_t)n * args->sliceSteps < sub->done + NCCL_STEPS &&
               sub->transmitted + (uint64_t)n * args->sliceSteps < (uint64_t)sub->nsteps &&
               posted > sub->base + sub->transmitted + (uint64_t)n * args->sliceSteps) {
          slots[n] = (sub->base + sub->transmitted + (uint64_t)n * args->sliceSteps) % NCCL_STEPS;
          sizes[n] = connFifo[slots[n]].size;
          n++;
        }
        if (n > 0) {
          uint64_t t0 = c->profile ? clockNano() : 0;
          NCCLCHECK(copierSubmitBatch(c, slots, sizes, n, stepSize));
          if (c->profile) {
            uint64_t t1 = clockNano();
            c->recordNs += t1 - t0;
            c->subNs[slots[0]] = t1;
            c->nSub++;
            c->nSteps += n;
            for (int i = 0; i < n; i++) c->bytes += sizes[i];
            if (!c->firstNs) c->firstNs = t0;
          }
          c->units[slots[0]] = n;
          sub->transmitted += (uint64_t)n * args->sliceSteps;
          args->idle = 0;
        }
      }
      if (sub->done < sub->transmitted) {
        int buffSlot = (sub->base + sub->done) % NCCL_STEPS;
        VkResult r = vkGetFenceStatus(c->gpu->dev, c->fences[buffSlot]);
        if (c->profile) {
          if (r == VK_SUCCESS) {
            uint64_t now = clockNano(), lat = now - c->subNs[buffSlot];
            c->latNs += lat;
            if (lat > c->latMaxNs) c->latMaxNs = lat;
            c->lastNs = now;
          } else {
            c->polls++;
          }
        }
        if (r == VK_SUCCESS) {
          sub->done += (uint64_t)(c->units[buffSlot] > 0 ? c->units[buffSlot] : 1) * args->sliceSteps;
          __sync_synchronize();
          c->shared->recvMem.tail = sub->base + sub->done;  // the receiver's kernel polls this
          args->idle = 0;
        } else if (r != VK_NOT_READY) {
          WARN("VRAMShare: fence: VkResult %d", (int)r);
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

// Times both ways with the GPU of rank q (another process), both processes at once: each shares a region with the
// other, then (after a handshake) writes into the other's region, then (another handshake) reads from it. Every step
// exchanges a status, so a failure on either side ends both the same way. *wGBs / *rGBs: over both GPUs' bytes, the
// slower process's time of each phase (the same numbers on both ends). false: write mode.
static const int VRAMSHARE_TIME_TAG = 0x5d3a0110;
bool vramshareTimeAcross(struct ncclComm* comm, int q, VramshareGpu* g, double* wGBs, double* rGBs) {
  void* bs = comm->bootstrap;
  const VkDeviceSize T = VRAMSHARE_TIME_BYTES;
  const int N = VRAMSHARE_TIME_COPIES;
  VramshareMem region, imp, local;
  int fd = -1, fdOut = -1, fdIn = -1;
  int8_t ok = allocExportable(g, T, VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT, region) == VK_SUCCESS &&
              exportFd(g, region, VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT, &fd) == VK_SUCCESS;
  if (ok) fdOut = vramshareSendFd(comm, q, fd);  // closes fd
  if (bootstrapSend(bs, q, VRAMSHARE_TIME_TAG, &fdOut, sizeof fdOut) != ncclSuccess ||
      bootstrapRecv(bs, q, VRAMSHARE_TIME_TAG, &fdIn, sizeof fdIn) != ncclSuccess)
    return false;
  ok = fdOut >= 0 && fdIn >= 0 && importDmaBuf(g, fdIn, T, imp) == VK_SUCCESS &&  // importDmaBuf owns fdIn
       allocPlain(g, T, false, local, nullptr) == VK_SUCCESS;
  if (!(fdOut >= 0 && fdIn >= 0) && fdIn >= 0) close(fdIn);
  int8_t theirs = 0;
  if (bootstrapSend(bs, q, VRAMSHARE_TIME_TAG + 1, &ok, 1) != ncclSuccess ||
      bootstrapRecv(bs, q, VRAMSHARE_TIME_TAG + 1, &theirs, 1) != ncclSuccess)
    return false;
  bool stuck = false;
  double best[2] = {1e30, 1e30};  // write, read: this process
  for (int round = 0; ok && theirs && round < 1 + VRAMSHARE_TIME_ROUNDS; round++) {
    for (int phase = 0; phase < 2; phase++) {
      int8_t go = 1, peerGo = 0;
      if (bootstrapSend(bs, q, VRAMSHARE_TIME_TAG + 2, &go, 1) != ncclSuccess ||
          bootstrapRecv(bs, q, VRAMSHARE_TIME_TAG + 2, &peerGo, 1) != ncclSuccess)
        return false;  // the bootstrap itself failed: nothing more to agree on
      uint64_t t0 = clockNano();
      VkResult vr = runOnce(g, [&](VkCommandBuffer cb) {
        if (phase == 0) recordCopies(cb, local.b, imp.b, T, N);  // write into the other GPU
        else recordCopies(cb, imp.b, local.b, T, N);             // read from it
      });
      double sec = (clockNano() - t0) / 1e9;
      int8_t done = vr == VK_SUCCESS, peerDone = 0;
      stuck |= vr == VK_TIMEOUT;
      if (bootstrapSend(bs, q, VRAMSHARE_TIME_TAG + 3, &done, 1) != ncclSuccess ||
          bootstrapRecv(bs, q, VRAMSHARE_TIME_TAG + 3, &peerDone, 1) != ncclSuccess)
        return false;
      if (!done || !peerDone) ok = theirs = 0;
      else if (round > 0 && sec < best[phase]) best[phase] = sec;
      if (!ok) break;
    }
  }
  double peerBest[2] = {0, 0};
  int8_t both = ok && theirs;
  if (bootstrapSend(bs, q, VRAMSHARE_TIME_TAG + 4, best, sizeof best) != ncclSuccess ||
      bootstrapRecv(bs, q, VRAMSHARE_TIME_TAG + 4, peerBest, sizeof peerBest) != ncclSuccess)
    return false;
  if (!stuck) {
    freeMem(g, imp);
    freeMem(g, local);
    freeMem(g, region);
  }
  if (!both || best[0] >= 1e29 || peerBest[0] >= 1e29 || peerBest[0] <= 0) return false;
  double w = best[0] > peerBest[0] ? best[0] : peerBest[0], r = best[1] > peerBest[1] ? best[1] : peerBest[1];
  *wGBs = 2.0 * N * T / w / 1e9;
  *rGBs = 2.0 * N * T / r / 1e9;
  return true;
}

// ------------------------------------------------------------ read or write: one choice for the host
// The timing decides per pair whether reading across is faster. A GPU whose pairs disagree pulls its incoming data on
// one pair and pushes its outgoing data on another: in a ring its copy engine then carries two hops while a
// neighbour's carries none (a B550 board, 2026-11-29: RTX 2060 behind the chipset, RTX 3090 and Tesla V100 on the split
// CPU slot, only 3090 + V100 reading faster; the V100 pulled from the 3090 and pushed to the 2060, and all three ran
// 1-6 % behind write mode). So (NCCL_VRAMSHARE_AUTO_PULL=1, the default) read mode only when every VRAMShare pair of the
// communicator's GPUs on this host reads faster: every copy engine then carries its incoming hops, as in write mode
// its outgoing ones. Pairs the pair check refused go through host memory (no copy engine of theirs) and do not count.
static int vramsharePairCode(const VramsharePair& p) { return !p.ok ? 0 : p.pull ? 2 : 1; }

// ranks: this host's GPUs in the communicator; at(a, b): vramsharePairCode of ranks a and b, or -1 (no such pair).
// Returns 2 (read mode) or 1 (write mode).
template <typename F>
static int vramshareMachineMode(struct ncclComm* comm, const std::vector<int>& ranks, F at) {
  int usable = 0, faster = 0, slowA = -1, slowB = -1;
  for (size_t i = 0; i < ranks.size(); i++)
    for (size_t j = i + 1; j < ranks.size(); j++) {
      int c = at(ranks[i], ranks[j]);
      if (c <= 0) continue;
      usable++;
      if (c == 2) faster++;
      else if (slowA < 0) slowA = ranks[i], slowB = ranks[j];
    }
  int mode = usable > 0 && faster == usable ? 2 : 1;
  if (mode == 2)
    INFO(NCCL_INIT, "VRAMShare: rank %d: read mode on every pair (all %d pairs of this host's %zu GPUs read faster; "
         "NCCL_VRAMSHARE_AUTO_PULL=0 turns it off)", comm->rank, usable, ranks.size());
  else if (faster > 0)
    INFO(NCCL_INIT, "VRAMShare: rank %d: write mode on every pair: %d of %d pairs of this host's %zu GPUs read faster, "
         "ranks %d and %d do not (a GPU pulling on one pair and pushing on another carries two hops of a ring; "
         "NCCL_VRAMSHARE_AUTO_PULL=2 lets each pair choose)", comm->rank, faster, usable, ranks.size(), slowA, slowB);
  return mode;
}

// ------------------------------------------------------------ the pair check across processes (at init)
// Called from initTransportsRank once the proxies run, before any connection. For every GPU on this host that another
// process drives (and whose rank runs the transport: ncclPeerInfo::vramshare), both directions are checked as
// vramsharePair does within one process, pairwise over the bootstrap (no collective, nothing all-gathered: the cost
// grows with the GPUs of one host, not with the job):
//   1. a token each way: both have their proxy running;
//   2. each exports a 4 MiB region of its memory to the other's process (the peer proxy's Unix socket) and sends the fd
//      number there;
//   3. each writes its pattern into the other's region with its copy engine and reads the end back, then tells the
//      other "my writes are done" (and whether its read-back was right);
//   4. each checks every word of its own region and tells the other whether the writes landed.
// Both ends then hold the same four answers and decide the same; canConnect reads the result. A rank without the
// transport is never a peer here, so it cannot leave the others waiting. NCCL_VRAMSHARE_TEST_REFUSE=<a>,<b> names ranks
// here (in one process it names CUDA devices).
static const int VRAMSHARE_TAG = 0x5d3a0100;
ncclResult_t ncclVramshareInitPairs(struct ncclComm* comm) {
  if (ncclParamVramshareTransport() == 0) return ncclSuccess;
  const int n = comm->nRanks, me = comm->rank;
  struct ncclPeerInfo* pi = comm->peerInfo;
  std::vector<int> peers;
  for (int q = 0; q < n; q++)
    if (q != me && pi[q].vramshare && pi[q].hostHash == pi[me].hostHash && pi[q].pidHash != pi[me].pidHash &&
        pi[q].busId != pi[me].busId)
      peers.push_back(q);
  if (peers.empty()) return ncclSuccess;
  uint64_t t0 = clockNano();
  NCCLCHECK(ncclCalloc(&comm->vramsharePairs, n));
  VramshareGpu* g = vramshareGpu(comm->cudaDev);
  void* bs = comm->bootstrap;
  std::vector<std::string> why(n);    // what failed on this side, per peer
  std::vector<VramshareMem> region(n); // my region for each peer
  std::vector<int> fdOut(n, -1), fdIn(n, -1);
  std::vector<int8_t> wrote(n, 0), theyWrote(n, 0), landed(n, 0), mineLanded(n, 0);
  int token = 1, got = 0;
  for (int q : peers) NCCLCHECK(bootstrapSend(bs, q, VRAMSHARE_TAG, &token, sizeof token));
  for (int q : peers) NCCLCHECK(bootstrapRecv(bs, q, VRAMSHARE_TAG, &got, sizeof got));
  char buf[160];
  char meBus[32] = "?";
  int64ToBusId(pi[me].busId, meBus);
  for (int q : peers) {
    if (g == nullptr) {
      why[q] = "no Vulkan device for this GPU";
      continue;
    }
    char peerBus[32] = "?";
    int64ToBusId(pi[q].busId, peerBus);
    std::string ioh;
    if (vramshareAcrossIntelIoh(meBus, peerBus, &ioh)) {  // nothing shared: the other end refuses the pair too
      why[q] = ioh;
      continue;
    }
    VkResult vr = allocExportable(g, VRAMSHARE_PROBE_BYTES, VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT, region[q]);
    if (vr == VK_SUCCESS)
      vr = runOnce(g, [&](VkCommandBuffer cb) { vkCmdFillBuffer(cb, region[q].b, 0, VRAMSHARE_PROBE_BYTES, 0); });
    int fd = -1;
    if (vr == VK_SUCCESS) vr = exportFd(g, region[q], VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT, &fd);
    if (vr != VK_SUCCESS) {
      snprintf(buf, sizeof buf, "sharing 4 MiB of its memory failed (VkResult %d)", (int)vr);
      why[q] = buf;
      if (vr != VK_TIMEOUT) freeMem(g, region[q]);
      region[q] = VramshareMem{};
      continue;
    }
    fdOut[q] = vramshareSendFd(comm, q, fd);
    if (fdOut[q] < 0) why[q] = "handing its memory to the other process failed (the proxy's Unix socket)";
  }
  for (int q : peers) NCCLCHECK(bootstrapSend(bs, q, VRAMSHARE_TAG + 1, &fdOut[q], sizeof(int)));
  for (int q : peers) NCCLCHECK(bootstrapRecv(bs, q, VRAMSHARE_TAG + 1, &fdIn[q], sizeof(int)));
  const bool wantDirect = ncclVramshareCommDirect(comm);
  for (int q : peers) {  // writer half
    if (fdIn[q] < 0) {
      if (why[q].empty()) why[q] = "the other process could not share its memory (see its warning)";
      continue;
    }
    if (g == nullptr) {
      close(fdIn[q]);
      continue;
    }
    if (wantDirect) {  // direct mode: CUDA must map the other card's memory too, else the pair goes through host memory
      std::string d = probeCudaImport(comm->cudaDev, fdIn[q], VRAMSHARE_PROBE_BYTES);
      if (!d.empty()) {
        if (why[q].empty()) why[q] = "direct mode cannot map its memory: " + d;
        close(fdIn[q]);
        continue;
      }
    }
    std::string w = probeWrite(g, fdIn[q], vramshareProbePattern(comm->commHash, me, q));
    if (w.empty()) wrote[q] = 1;
    else if (why[q].empty()) why[q] = "writing into its memory: " + w;
  }
  for (int q : peers) NCCLCHECK(bootstrapSend(bs, q, VRAMSHARE_TAG + 2, &wrote[q], 1));
  for (int q : peers) {  // owner half, once q's writes are done
    NCCLCHECK(bootstrapRecv(bs, q, VRAMSHARE_TAG + 2, &theyWrote[q], 1));
    if (region[q].m == VK_NULL_HANDLE) continue;
    std::string o = probeOwn(g, region[q], vramshareProbePattern(comm->commHash, q, me));
    if (o.empty()) landed[q] = 1;
    else if (why[q].empty()) why[q] = "its writes into this GPU: " + o;
    freeMem(g, region[q]);
  }
  for (int q : peers) NCCLCHECK(bootstrapSend(bs, q, VRAMSHARE_TAG + 3, &landed[q], 1));
  for (int q : peers) NCCLCHECK(bootstrapRecv(bs, q, VRAMSHARE_TAG + 3, &mineLanded[q], 1));
  const char* tr = vramshareEnv("NCCL_VRAMSHARE_TEST_REFUSE");
  int ra = -1, rb = -1;
  if (tr == nullptr || sscanf(tr, "%d,%d", &ra, &rb) != 2) ra = rb = -1;
  int order = vramshareOrderSetting(), nOk = 0;
  char myBus[32] = "?";
  int64ToBusId(pi[me].busId, myBus);
  for (int q : peers) {
    bool refused = (me == ra && q == rb) || (me == rb && q == ra);
    bool ok = wrote[q] && mineLanded[q] && theyWrote[q] && landed[q] && !refused;  // the same four answers on both ends
    comm->vramsharePairs[q] = ok ? 1 : 0;
    char qBus[32] = "?";
    int64ToBusId(pi[q].busId, qBus);
    if (ok) {
      nOk++;
      VramshareLink la = vramshareLinkBus(myBus), lb = vramshareLinkBus(qBus);
      if (me < q)
        INFO(NCCL_INIT, "VRAMShare: rank %d (%s) and rank %d (%s), another process: writes and read-backs across checked "
             "both ways; slowest links %.1f GT/s x%d (%s), %.1f GT/s x%d (%s); ordering %s", me, myBus, q, qBus, la.gts,
             la.width, la.at, lb.gts, lb.width, lb.at, vramshareOrderName(order));
      if (order == VRAMSHARE_ORDER_RELEASE && (!vramshareLinkFast(la) || !vramshareLinkFast(lb))) {
        const VramshareLink& s = !vramshareLinkFast(la) ? la : lb;
        WARN("VRAMShare: NCCL_VRAMSHARE_ORDER=release with a slow link at %s (%.1f GT/s x%d), ranks %d and %d: release lets "
             "wrong values through on slow links; use readback (the default)", s.at, s.gts, s.width, me, q);
      }
    } else {
      if (why[q].empty())
        why[q] = refused ? "refused by NCCL_VRAMSHARE_TEST_REFUSE"
                 : !theyWrote[q] ? "the other process could not write into this GPU (see its warning)"
                                 : "this GPU's writes did not land in the other one (see its warning)";
      bool lost = why[q].find("did not land") != std::string::npos || why[q].find("reading back") != std::string::npos;
      VRAMSHARE_FALLBACK("VRAMShare: rank %d (%s) and rank %d (%s), another process: %s. This pair goes through host memory instead%s",
           me, myBus, q, qBus, why[q].c_str(), lost ? " (two cards behind one chipset cannot reach each other)" : "");
    }
  }
  // Ranks of this process on this host with the transport (mixed layouts, e.g. two GPUs in one process and a third in
  // another): with one read/write choice for the host (NCCL_VRAMSHARE_AUTO_PULL=1) their pairs are checked and timed
  // here (vramsharePair, once per process) instead of at their first connection, before the timing across processes
  // below, so that no timing across processes runs on one of their GPUs at the same time.
  std::vector<int> mates;
  for (int q = 0; q < n; q++)
    if (q != me && pi[q].vramshare && pi[q].hostHash == pi[me].hostHash && pi[q].pidHash == pi[me].pidHash &&
        pi[q].busId != pi[me].busId)
      mates.push_back(q);
  bool machine = vramshareAutoPullSetting() == 1;
  if (machine) {
    std::vector<int> local{me};
    local.insert(local.end(), mates.begin(), mates.end());
    for (size_t i = 0; i < local.size(); i++)
      for (size_t j = i + 1; j < local.size(); j++) vramsharePair(pi[local[i]].cudaDev, pi[local[j]].cudaDev);
  }
  // Read or write (NCCL_VRAMSHARE_AUTO_PULL): every usable pair whose GPUs both sit on CPU root ports is timed both
  // ways, pairwise in one global order of pairs (lower rank, then higher: no two processes wait on each other in a
  // circle). A usable pair is usable on both ends, so both ends walk the same pairs.
  if (g && vramshareAutoPullAllowed()) {
    std::vector<int> order;
    for (int q : peers) if (q < me && comm->vramsharePairs[q]) order.push_back(q);
    for (int q : peers) if (q > me && comm->vramsharePairs[q]) order.push_back(q);
    for (int q : order) {
      char qBus[32] = "?";
      int64ToBusId(pi[q].busId, qBus);
      int8_t mine = vramshareOnRootPort(myBus) && vramshareOnRootPort(qBus), theirs = 0;
      NCCLCHECK(bootstrapSend(bs, q, VRAMSHARE_TIME_TAG + 5, &mine, 1));
      NCCLCHECK(bootstrapRecv(bs, q, VRAMSHARE_TIME_TAG + 5, &theirs, 1));
      if (!mine || !theirs) {
        if (me < q)
          INFO(NCCL_INIT, "VRAMShare: rank %d and rank %d: write mode (read mode only between two GPUs directly on CPU "
               "root ports; %s has a chipset or switch in between)", me, q, vramshareOnRootPort(myBus) ? qBus : myBus);
        continue;
      }
      double w = 0, r = 0;
      bool timed = vramshareTimeAcross(comm, q, g, &w, &r);
      bool pull = timed && r >= VRAMSHARE_PULL_MARGIN * w;
      if (pull) comm->vramsharePairs[q] = 2;
      if (me < q) {
        if (timed)
          INFO(NCCL_INIT, "VRAMShare: rank %d and rank %d, both ways at once: writing across %.2f GB/s, reading across "
               "%.2f GB/s: %s", me, q, w, r, !pull ? "write mode"
               : vramshareAutoPullSetting() == 2 ? "read mode (each GPU fetches its data; NCCL_VRAMSHARE_AUTO_PULL=0 "
                                                  "turns it off)"
                                                : "reading is faster (read mode if every pair on this host is)");
        else
          INFO(NCCL_INIT, "VRAMShare: rank %d and rank %d: timing both ways failed: write mode", me, q);
      }
    }
  }
  // One choice for the host (vramshareMachineMode): every rank sends every peer its row (each of its pairs: 0 refused,
  // 1 usable, 2 usable and reading faster, -1 none; the GPUs of this process included), pairwise, before anyone
  // applies the rule. Every process then sees every pair of this host's GPUs and decides the same. Always exchanged
  // (a few bytes), so a setting or a GPU without Vulkan on one side cannot leave the other waiting.
  std::vector<std::vector<int8_t>> rows(n);
  rows[me].assign(n, -1);
  for (int q : peers) rows[me][q] = comm->vramsharePairs[q];
  if (machine)
    for (int q : mates) rows[me][q] = vramsharePairCode(vramsharePair(comm->cudaDev, pi[q].cudaDev));
  for (int q : peers) NCCLCHECK(bootstrapSend(bs, q, VRAMSHARE_TIME_TAG + 6, rows[me].data(), n));
  for (int q : peers) {
    rows[q].assign(n, -1);
    NCCLCHECK(bootstrapRecv(bs, q, VRAMSHARE_TIME_TAG + 6, rows[q].data(), n));
  }
  if (machine) {
    std::vector<int> ranks{me};  // this host's GPUs in this communicator that run the transport
    ranks.insert(ranks.end(), peers.begin(), peers.end());
    ranks.insert(ranks.end(), mates.begin(), mates.end());
    std::sort(ranks.begin(), ranks.end());
    auto isPeer = [&](int r) { return !rows[r].empty() && r != me; };
    auto at = [&](int a, int b) -> int {  // what the pair check decided for ranks a and b, wherever it ran
      if (a == me) return rows[me][b];
      if (b == me) return rows[me][a];
      if (isPeer(a)) return rows[a][b];
      if (isPeer(b)) return rows[b][a];
      return vramsharePairCode(vramsharePair(pi[a].cudaDev, pi[b].cudaDev));  // both in this process
    };
    comm->vramshareReadMode = vramshareMachineMode(comm, ranks, at);
    if (comm->vramshareReadMode != 2)
      for (int q : peers) if (comm->vramsharePairs[q] == 2) comm->vramsharePairs[q] = 1;
  }
  INFO(NCCL_INIT, "VRAMShare: pair check across processes on rank %d: %d of %zu pairs usable, %.2f s", me, nOk,
       peers.size(), (clockNano() - t0) / 1e9);
  return ncclSuccess;
}

// Read or write for this communicator's VRAMShare connections (vramshareMachineMode: 2 read mode, 1 write mode). With a
// GPU of this host driven by another process, ncclVramshareInitPairs decided at init; otherwise it is decided here at
// the first connection, from the in-process pair check of every two of this host's GPUs in the communicator.
static int vramshareReadMode(struct ncclComm* comm) {
  if (comm->vramshareReadMode) return comm->vramshareReadMode;
  struct ncclPeerInfo* pi = comm->peerInfo;
  const int me = comm->rank;
  std::vector<int> ranks;
  for (int q = 0; q < comm->nRanks; q++) {
    if (!pi[q].vramshare || !vramshareSameProcess(&pi[q], &pi[me])) continue;
    bool dup = false;
    for (int r : ranks) dup |= pi[r].busId == pi[q].busId;
    if (!dup) ranks.push_back(q);
  }
  comm->vramshareReadMode = vramshareMachineMode(comm, ranks, [&](int a, int b) {
    return vramsharePairCode(vramsharePair(pi[a].cudaDev, pi[b].cudaDev));
  });
  return comm->vramshareReadMode;
}

// The automatic choice (NCCL_VRAMSHARE_AUTO_PULL) for the connection from peerInfo's GPU to this one: does this
// receiver pull?
static bool vramshareAutoPull(struct ncclComm* comm, struct ncclPeerInfo* myInfo, struct ncclPeerInfo* peerInfo) {
  int s = vramshareAutoPullSetting();
  if (s == 0) return false;
  bool faster = vramshareSameProcess(myInfo, peerInfo)
                    ? vramsharePair(myInfo->cudaDev, peerInfo->cudaDev).pull
                    : (comm->vramsharePairs && comm->vramsharePairs[peerInfo->rank] == 2);
  return faster && (s == 2 || vramshareReadMode(comm) == 2);
}

// ------------------------------------------------------------ transport functions
static ncclResult_t vramshareCanConnect(int* ret, struct ncclComm* comm, struct ncclTopoGraph* graph,
                                   struct ncclPeerInfo* info1, struct ncclPeerInfo* info2) {
  *ret = 0;
  if (ncclParamVramshareTransport() == 0) return ncclSuccess;
  if (info1->hostHash != info2->hostHash || info1->busId == info2->busId) return ncclSuccess;  // one host, two GPUs
  if (vramshareSameProcess(info1, info2)) {
    if (info1->cudaDev == info2->cudaDev) return ncclSuccess;
    *ret = vramsharePair(info1->cudaDev, info2->cudaDev).ok ? 1 : 0;  // the pair check (once per pair)
    // direct mode: the pair also needs CUDA's import of the other card's memory, else host memory (SHM) for it
    if (*ret && ncclVramshareCommDirect(comm) && !vramsharePairDirect(info1->cudaDev, info2->cudaDev)) *ret = 0;
    return ncclSuccess;
  }
  // another process: the collective pair check at init (ncclVramshareInitPairs) decided for both ends
  *ret = (comm->vramsharePairs && info1->rank == comm->rank && comm->vramsharePairs[info2->rank]) ? 1 : 0;
  return ncclSuccess;
}

// Where CUDA P2P works too (the P2P guide's patched driver with VRAMShare's nvidia-drm), whether the large lane tries
// VRAMShare before P2P between two GPUs (NCCL_VRAMSHARE_OVER_P2P). The small lane's companion always takes P2P: for small
// calls the GPU's own stores into the other card beat a copy engine's start (tens of µs). NCCL's P2P transport writes
// into the other card over PCIe (it reads only over NVLink); VRAMShare in read mode lets each card fetch its data, which
// the pair check timed at least 15 % faster than writing across (NCCL_VRAMSHARE_AUTO_PULL). Two RTX 3090s on CPU lanes
// of an X570 (2026-11-29): large all-reduces 10.99 GB/s in read mode against 8.87 over P2P, vLLM prompts +7 %, training
// +4 %, decode level; write mode only matched P2P. Stock NCCL's own P2P read (NCCL_P2P_READ_ENABLE=1) gets as far on
// that pair (10.54 GB/s; the same in vLLM and training) but is 43 % slower than P2P's writes through the X570's
// chipset; here the pair check decides per pair.
//   auto (the default): VRAMShare first only where the automatic choice reads (vramshareAutoPull: the pair reads
//         faster and the host is in read mode); P2P first everywhere else;
//   0: P2P first everywhere (VRAMShare only where P2P is refused, as before);
//   1: VRAMShare first on every pair its check passes, read or write mode (for measuring).
// Both ends of a connection must get the same answer, or one end sets up P2P and the other VRAMShare (the connect fails
// on the magic number): the in-process pair check and the collective one across processes give both ends one answer,
// and two ranks whose settings differ (ncclPeerInfo::vramshareOverP2p) keep P2P first between them.
int vramshareOverP2pSetting() {
  static int v = -2;
  if (v == -2) {
    const char* e = vramshareEnv("NCCL_VRAMSHARE_OVER_P2P");
    v = (e == nullptr || e[0] == 0 || strcasecmp(e, "auto") == 0) ? -1 : (atoi(e) != 0 ? 1 : 0);
  }
  return v;
}
const char* vramshareOverP2pName() {
  int s = vramshareOverP2pSetting();
  return s < 0 ? "auto" : s ? "1" : "0";
}
bool ncclVramshareBeforeP2p(struct ncclComm* comm, struct ncclPeerInfo* info1, struct ncclPeerInfo* info2) {
  if (ncclParamVramshareTransport() == 0) return false;
  if (info1->hostHash != info2->hostHash || info1->busId == info2->busId) return false;
  int s = info1->vramshareOverP2p;
  if (info2->vramshareOverP2p != s) {
    static bool warned = false;  // once per process
    if (!warned) {
      warned = true;
      WARN("VRAMShare: NCCL_VRAMSHARE_OVER_P2P differs between rank %d and rank %d: CUDA P2P first between them (set it "
           "the same on every rank)", info1->rank, info2->rank);
    }
    return false;
  }
  if (ncclVramshareIsSmallLane(comm)) return false;  // the companion keeps CUDA P2P first (its stores = direct mode's)
  if (s == 0) return false;
  if (s == 1) return true;  // canConnect still refuses a pair whose check failed: P2P (then SHM) takes it
  if (vramshareSameProcess(info1, info2) && info1->cudaDev == info2->cudaDev) return false;
  if (!vramshareSameProcess(info1, info2) && info1->rank != comm->rank) return false;
  // the automatic choice's final answer for this pair (the host's read or write mode included): the same on both ends
  return vramshareAutoPull(comm, info1, info2);
}

// Sender: its proxy allocates the local buffer and the pinned control memory; the peer gets the shared head/tail, the
// posted-steps memory and (for pulling) the send buffer as a dma-buf.
static ncclResult_t vramshareSendSetup(struct ncclComm* comm, struct ncclTopoGraph* graph, struct ncclPeerInfo* myInfo,
                                  struct ncclPeerInfo* peerInfo, struct ncclConnect* connectInfo,
                                  struct ncclConnector* send, int channelId, int connIndex) {
  vramshareSendResources* res = new vramshareSendResources;
  send->transportResources = res;
  int xproc = vramshareSameProcess(myInfo, peerInfo) ? 0 : 1;
  res->direct = ncclVramshareCommDirect(comm) ? 1 : 0;  // the receiver decides the same
  int req[2] = {xproc, res->direct};
  NCCLCHECK(ncclProxyConnect(comm, TRANSPORT_VRAMSHARE, 1, myInfo->rank, &send->proxyConn));
  NCCLCHECK(ncclProxyCallBlocking(comm, &send->proxyConn, ncclProxyMsgSetup, req, sizeof req, &res->proxy, sizeof(void*)));
  vramshareSendProxy* p = res->proxy;
  vramshareConnectInfo* info = (vramshareConnectInfo*)connectInfo;
  memset(info, 0, sizeof *info);
  info->magic = VRAMSHARE_MAGIC;
  info->xproc = xproc;
  info->rank = myInfo->rank;
  info->size = p->buffSize;
  if (xproc) {
    info->shmDesc = p->shmDesc;
  } else {
    info->shared = p->shared;
    info->posted = p->ceRecvMem;
  }
  // the send buffer as a dma-buf, for a receiver that pulls (it closes it when it pushes); none in direct mode
  info->fd = -1;
  if (!res->direct &&
      exportFd(p->gpu, p->local, VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT, &info->fd) != VK_SUCCESS)
    info->fd = -1;
  if (xproc) info->fd = vramshareSendFd(comm, peerInfo->rank, info->fd);  // into the receiver's process
  INFO(NCCL_INIT | NCCL_P2P, "Channel %02d/%d : %d[%d] -> %d[%d] via VRAM (%s, VRAMShare%s)", channelId, connIndex,
       myInfo->rank, myInfo->cudaDev, peerInfo->rank, peerInfo->cudaDev,
       res->direct ? "CUDA stores into the peer's memory" : "Vulkan copy engine", xproc ? ", other process" : "");
  return ncclSuccess;
}

// Receiver: the Simple buffer as Vulkan memory (dma-buf for a pushing sender, opaque fd for CUDA).
static ncclResult_t vramshareRecvSetup(struct ncclComm* comm, struct ncclTopoGraph* graph, struct ncclPeerInfo* myInfo,
                                  struct ncclPeerInfo* peerInfo, struct ncclConnect* connectInfo,
                                  struct ncclConnector* recv, int channelId, int connIndex) {
  vramshareRecvResources* res = new vramshareRecvResources;
  recv->transportResources = res;
  vramshareRecvBuff* b = new vramshareRecvBuff;
  res->buff = b;
  res->xproc = vramshareSameProcess(myInfo, peerInfo) ? 0 : 1;
  int order = vramshareOrderFor(myInfo, peerInfo);
  bool noRead = vramshareNoRead(myInfo->cudaDev);
  bool direct = ncclVramshareCommDirect(comm);  // the sender decides the same
  bool autoPull = !direct && vramshareAutoPull(comm, myInfo, peerInfo);
  res->mode = direct ? VRAMSHARE_DIRECT
              : (order == VRAMSHARE_ORDER_READBACK && (noRead || autoPull)) ? VRAMSHARE_PULL : VRAMSHARE_PUSH;
  b->gpu = vramshareGpu(myInfo->cudaDev);
  if (b->gpu == nullptr) return ncclSystemError;
  // direct mode: the whole block (tail, LL, LL128, Simple); otherwise the Simple buffer
  size_t size = direct ? vramshareDirectBlockSize(comm) : comm->buffSizes[NCCL_PROTO_SIMPLE];
  VkResult vr = allocExportable(b->gpu, size,
                                VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT | VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT,
                                b->mem);
  if (vr != VK_SUCCESS) {
    WARN("VRAMShare: receive buffer (%zu bytes) on CUDA device %d: VkResult %d", size, myInfo->cudaDev, (int)vr);
    return ncclSystemError;
  }
  NCCLCHECK(cudaMapVk(b->gpu, b->mem, &b->ext, &b->devPtr));
  if (direct) {  // the tail and the LL flags start at zero (Vulkan memory comes uncleared)
    cudaStream_t st;
    CUDACHECK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
    CUDACHECK(cudaMemsetAsync(b->devPtr, 0, size, st));
    CUDACHECK(cudaStreamSynchronize(st));
    CUDACHECK(cudaStreamDestroy(st));
  }
  vramshareConnectInfo* info = (vramshareConnectInfo*)connectInfo;
  memset(info, 0, sizeof *info);
  info->magic = VRAMSHARE_MAGIC;
  info->mode = res->mode;
  info->order = order;
  info->fd = -1;
  info->xproc = res->xproc;
  info->rank = myInfo->rank;
  info->size = size;
  bool exported = res->mode == VRAMSHARE_PUSH || res->mode == VRAMSHARE_DIRECT;
  if (exported && exportFd(b->gpu, b->mem, VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT, &info->fd) != VK_SUCCESS)
    return ncclSystemError;
  if (exported && res->xproc) {  // into the sender's process, where its proxy (push) or its CUDA (direct) imports it
    info->fd = vramshareSendFd(comm, peerInfo->rank, info->fd);
    if (info->fd < 0) {
      WARN("VRAMShare: handing the receive buffer of rank %d to rank %d's process failed", myInfo->rank, peerInfo->rank);
      return ncclSystemError;
    }
  }
  if (res->mode == VRAMSHARE_PULL) {
    NCCLCHECK(ncclProxyConnect(comm, TRANSPORT_VRAMSHARE, 0, myInfo->rank, &recv->proxyConn));
    INFO(NCCL_INIT, "VRAMShare: CUDA device %d pulls from rank %d (%s)", myInfo->cudaDev, peerInfo->rank,
         noRead ? "NCCL_VRAMSHARE_NOREAD: its memory is never read across"
                : vramshareAutoPullSetting() == 2 ? "read mode: reading across measured faster than writing"
                                                 : "read mode: reading across measured faster on every pair of this host");
  }
  return ncclSuccess;
}

static ncclResult_t vramshareSendConnect(struct ncclComm* comm, struct ncclConnect* connectInfo, int nranks, int rank,
                                    struct ncclConnector* send) {
  vramshareSendResources* res = (vramshareSendResources*)send->transportResources;
  vramshareConnectInfo* info = (vramshareConnectInfo*)connectInfo;
  if (info->magic != VRAMSHARE_MAGIC) return ncclInternalError;
  vramshareSendProxy* p = res->proxy;
  if (info->mode == VRAMSHARE_DIRECT) {  // the receiver's block mapped here: NCCL's kernels store into it
    if (!res->direct) {
      if (info->fd >= 0) close(info->fd);
      return ncclInternalError;
    }
    std::string why;
    ncclResult_t r = vramshareCudaImport(comm->cudaDev, info->fd, info->size, &res->imp, &why);
    if (info->fd >= 0) close(info->fd);
    if (r != ncclSuccess) {
      WARN("VRAMShare: direct mode: mapping rank %d's receive buffers for CUDA device %d failed: %s", info->rank,
           comm->cudaDev, why.c_str());
      return r;
    }
    struct ncclRecvMem* remote = (struct ncclRecvMem*)res->imp.ptr;
    vramshareDirectBuffs(comm, (char*)remote, &send->conn);
    send->conn.tail = &remote->tail;  // in the receiver's memory, after the data on the same path
    send->conn.head = &p->sharedDev->sendMem.head;
    send->conn.ptrExchange = &p->sharedDev->sendMem.ptrExchange;
    send->conn.redOpArgExchange = p->sharedDev->sendMem.redOpArgExchange;
    send->proxyConn.proxyProgress = NULL;  // no copier
    return ncclSuccess;
  }
  send->conn.buffs[NCCL_PROTO_SIMPLE] = (char*)p->devPtr;
  send->conn.tail = &p->ceRecvMemDev->tail;
  send->conn.connFifo = p->ceRecvMemDev->connFifo;
  send->conn.head = &p->sharedDev->sendMem.head;
  send->conn.stepSize = comm->buffSizes[NCCL_PROTO_SIMPLE] / NCCL_STEPS;
  if (info->mode == VRAMSHARE_PUSH) {
    vramshareConnectInfo req = *info;
    NCCLCHECK(ncclProxyCallBlocking(comm, &send->proxyConn, ncclProxyMsgConnect, &req, sizeof(req), NULL, 0));
    send->proxyConn.proxyProgress = vramshareTransport.send.proxyProgress;
  } else {
    send->proxyConn.proxyProgress = NULL;  // the receiver's proxy pulls
  }
  return ncclSuccess;
}

static ncclResult_t vramshareRecvConnect(struct ncclComm* comm, struct ncclConnect* connectInfo, int nranks, int rank,
                                    struct ncclConnector* recv) {
  vramshareRecvResources* res = (vramshareRecvResources*)recv->transportResources;
  vramshareConnectInfo* info = (vramshareConnectInfo*)connectInfo;
  if (info->magic != VRAMSHARE_MAGIC || info->xproc != res->xproc) return ncclInternalError;
  if (res->xproc) {  // the sender's shareable block: head, tail, then where its kernel posts steps
    void *host = nullptr, *dptr = nullptr;
    NCCLCHECK(ncclShmImportShareableBuffer(comm, info->rank, &info->shmDesc, &host, &dptr, &res->shmDesc));
    res->shared = (struct vramshareShared*)host;
    res->sharedDev = (struct vramshareShared*)(dptr ? dptr : host);
  } else {
    if (info->shared == nullptr) return ncclInternalError;
    res->shared = res->sharedDev = info->shared;
  }
  if (res->mode == VRAMSHARE_DIRECT) {  // the block is local: the sender's kernels store into it
    struct ncclRecvMem* local = (struct ncclRecvMem*)res->buff->devPtr;
    vramshareDirectBuffs(comm, (char*)local, &recv->conn);
    recv->conn.tail = &local->tail;
    recv->conn.head = &res->sharedDev->sendMem.head;
    recv->conn.ptrExchange = &res->sharedDev->sendMem.ptrExchange;
    recv->conn.redOpArgExchange = res->sharedDev->sendMem.redOpArgExchange;
    if (info->fd >= 0) close(info->fd);
    return ncclSuccess;
  }
  recv->conn.buffs[NCCL_PROTO_SIMPLE] = (char*)res->buff->devPtr;
  recv->conn.tail = &res->sharedDev->recvMem.tail;
  recv->conn.head = &res->sharedDev->sendMem.head;
  recv->conn.stepSize = comm->buffSizes[NCCL_PROTO_SIMPLE] / NCCL_STEPS;
  if (res->mode == VRAMSHARE_PULL) {
    struct {
      vramshareConnectInfo info;
      vramshareRecvBuff* buff;
    } req = {*info, res->buff};
    if (res->xproc) {  // the receiver's proxy reads and writes them through this process's mapping
      req.info.shared = res->shared;
      req.info.posted = (struct ncclRecvMem*)(res->shared + 1);
    }
    NCCLCHECK(ncclProxyCallBlocking(comm, &recv->proxyConn, ncclProxyMsgConnect, &req, sizeof(req), NULL, 0));
    recv->proxyConn.proxyProgress = vramshareTransport.recv.proxyProgress;
  } else if (info->fd >= 0) {
    close(info->fd);  // the send buffer's dma-buf is only for pulling
  }
  return ncclSuccess;
}

static ncclResult_t vramshareSendFree(struct ncclComm* comm, struct ncclConnector* send) {
  vramshareSendResources* res = (vramshareSendResources*)send->transportResources;
  if (res) vramshareCudaRelease(&res->imp);
  delete res;
  send->transportResources = nullptr;
  return ncclSuccess;
}

static ncclResult_t vramshareRecvFree(struct ncclComm* comm, struct ncclConnector* recv) {
  vramshareRecvResources* res = (vramshareRecvResources*)recv->transportResources;
  if (res) {
    if (res->buff) {
      if (res->buff->devPtr) cudaFree(res->buff->devPtr);
      if (res->buff->ext) cudaDestroyExternalMemory(res->buff->ext);
      if (res->buff->gpu) freeMem(res->buff->gpu, res->buff->mem);
      delete res->buff;
    }
    if (res->xproc && res->shared) (void)ncclShmIpcClose(&res->shmDesc);
    delete res;
  }
  recv->transportResources = nullptr;
  return ncclSuccess;
}

// ------------------------------------------------------------ proxies
static ncclResult_t vramshareSendProxySetup(struct ncclProxyConnection* connection, struct ncclProxyState* proxyState,
                                       void* reqBuff, int reqSize, void* respBuff, int respSize, int* done) {
  if (respSize != sizeof(void*)) return ncclInternalError;
  vramshareSendProxy* p = new vramshareSendProxy;
  connection->transportResources = p;
  const int* rq = (const int*)reqBuff;
  p->xproc = (reqSize >= (int)sizeof(int) && rq && rq[0]) ? 1 : 0;
  int direct = (reqSize >= 2 * (int)sizeof(int) && rq && rq[1]) ? 1 : 0;  // direct mode: no local buffer, no copier
  int dev = -1;
  CUDACHECK(cudaGetDevice(&dev));
  p->gpu = vramshareGpu(dev);
  if (p->gpu == nullptr) return ncclSystemError;
  p->buffSize = proxyState->buffSizes[NCCL_PROTO_SIMPLE];
  if (!direct) {
    VkResult vr = allocExportable(p->gpu, p->buffSize,
                                  VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT | VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT,
                                  p->local);
    if (vr != VK_SUCCESS) {
      WARN("VRAMShare: send buffer (%zu bytes) on CUDA device %d: VkResult %d", p->buffSize, dev, (int)vr);
      return ncclSystemError;
    }
    NCCLCHECK(cudaMapVk(p->gpu, p->local, &p->ext, &p->devPtr));
  }
  if (p->xproc) {
    // One block the receiver's process maps too (as the P2P transport's copy-engine mode shares its head and tail):
    // [vramshareShared: head, tail][ncclRecvMem: the sender kernel's posted tail and step sizes, read by a pulling receiver]
    size_t bytes = sizeof(struct vramshareShared) + sizeof(struct ncclRecvMem);
    void *host = nullptr, *dptr = nullptr;
    NCCLCHECK(ncclShmAllocateShareableBuffer(bytes, !proxyState->cuMemHostEnabled, &p->shmDesc, &host, &dptr));
    memset(host, 0, bytes);
    p->shared = (struct vramshareShared*)host;
    p->ceRecvMem = (struct ncclRecvMem*)(p->shared + 1);
    p->sharedDev = (struct vramshareShared*)(dptr ? dptr : host);
    p->ceRecvMemDev = (struct ncclRecvMem*)(p->sharedDev + 1);
  } else {
    NCCLCHECK(ncclCudaHostCalloc(&p->ceRecvMem, 1));
    NCCLCHECK(ncclCudaHostCalloc(&p->shared, 1));
    p->ceRecvMemDev = p->ceRecvMem;
    p->sharedDev = p->shared;
  }
  memcpy(respBuff, &p, sizeof(void*));
  *done = 1;
  return ncclSuccess;
}

// Push: import the receiver's buffer, the copier reads the local buffer.
static ncclResult_t vramshareSendProxyConnect(struct ncclProxyConnection* connection, struct ncclProxyState* proxyState,
                                         void* reqBuff, int reqSize, void* respBuff, int respSize, int* done) {
  vramshareSendProxy* p = (vramshareSendProxy*)connection->transportResources;
  if (reqSize != sizeof(vramshareConnectInfo) || p == nullptr) return ncclInternalError;
  vramshareConnectInfo* info = (vramshareConnectInfo*)reqBuff;
  vramshareCopier* c = new vramshareCopier;
  p->copier = c;
  c->gpu = p->gpu;
  c->mode = VRAMSHARE_PUSH;
  c->order = info->order;
  c->peerRank = info->rank;  // the receiver (for the profile line)
  c->src = p->local;
  c->posted = p->ceRecvMem;
  c->shared = p->shared;
  VkResult vr = importDmaBuf(p->gpu, info->fd, info->size, c->dst);
  if (vr != VK_SUCCESS) {
    WARN("VRAMShare: importing the peer's receive buffer failed: VkResult %d%s", (int)vr,
         vr == VK_ERROR_INVALID_EXTERNAL_HANDLE ? " (no common memory type: VRAMShare's nvidia-drm with "
                                                  "peer_vidmem_dmabuf=1 loaded?)" : "");
    return ncclSystemError;
  }
  NCCLCHECK(copierInit(c));
  connection->proxyAppendPtr = &connection->proxyAppend;
  *done = 1;
  return ncclSuccess;
}

static ncclResult_t vramshareSendProxyFree(struct ncclProxyConnection* connection, struct ncclProxyState* proxyState) {
  vramshareSendProxy* p = (vramshareSendProxy*)connection->transportResources;
  if (p == nullptr) return ncclSuccess;
  copierFree(p->copier, /*importedDst=*/true);
  if (p->devPtr) cudaFree(p->devPtr);
  if (p->ext) cudaDestroyExternalMemory(p->ext);
  if (p->gpu) freeMem(p->gpu, p->local);
  if (p->xproc) {
    if (p->shared) (void)ncclShmIpcClose(&p->shmDesc);
  } else {
    if (p->ceRecvMem) ncclCudaHostFree(p->ceRecvMem);
    if (p->shared) ncclCudaHostFree(p->shared);
  }
  delete p;
  connection->transportResources = nullptr;
  return ncclSuccess;
}

// Pull: the receiver's proxy imports the sender's buffer through VRAMShare and copies into its own receive buffer.
static ncclResult_t vramshareRecvProxyConnect(struct ncclProxyConnection* connection, struct ncclProxyState* proxyState,
                                         void* reqBuff, int reqSize, void* respBuff, int respSize, int* done) {
  struct Req {
    vramshareConnectInfo info;
    vramshareRecvBuff* buff;
  };
  if (reqSize != sizeof(Req)) return ncclInternalError;
  Req* req = (Req*)reqBuff;
  vramshareRecvProxy* p = new vramshareRecvProxy;
  connection->transportResources = p;
  vramshareCopier* c = new vramshareCopier;
  p->copier = c;
  c->gpu = req->buff->gpu;
  c->mode = VRAMSHARE_PULL;
  c->peerRank = req->info.rank;  // the sender (for the profile line)
  c->dst = req->buff->mem;  // borrowed: freed by vramshareRecvFree
  c->posted = req->info.posted;
  c->shared = req->info.shared;
  if (req->info.fd < 0) return ncclSystemError;
  VkResult vr = importDmaBuf(c->gpu, req->info.fd, req->info.size, c->src);
  if (vr != VK_SUCCESS) {
    WARN("VRAMShare: importing the peer's send buffer failed: VkResult %d%s", (int)vr,
         vr == VK_ERROR_INVALID_EXTERNAL_HANDLE ? " (no common memory type: VRAMShare's nvidia-drm with "
                                                  "peer_vidmem_dmabuf=1 loaded?)" : "");
    return ncclSystemError;
  }
  NCCLCHECK(copierInit(c));
  connection->proxyAppendPtr = &connection->proxyAppend;
  *done = 1;
  return ncclSuccess;
}

static ncclResult_t vramshareRecvProxyFree(struct ncclProxyConnection* connection, struct ncclProxyState* proxyState) {
  vramshareRecvProxy* p = (vramshareRecvProxy*)connection->transportResources;
  if (p == nullptr) return ncclSuccess;
  copierFree(p->copier, /*importedDst=*/false);  // the imported side is src; dst belongs to vramshareRecvFree
  delete p;
  connection->transportResources = nullptr;
  return ncclSuccess;
}

static ncclResult_t vramshareProxyProgress(struct ncclProxyState* proxyState, struct ncclProxyArgs* args) {
  return copierProgress(proxyState, args);
}

struct ncclTransport vramshareTransport = {
  "VRAM",  // NCCL allows 7 characters: "via VRAM" in its log lines (before the rename: "via DRM")
  vramshareCanConnect,
  {vramshareSendSetup, vramshareSendConnect, vramshareSendFree, NULL, vramshareSendProxySetup, vramshareSendProxyConnect, vramshareSendProxyFree,
   vramshareProxyProgress, NULL, NULL},
  {vramshareRecvSetup, vramshareRecvConnect, vramshareRecvFree, NULL, NULL, vramshareRecvProxyConnect, vramshareRecvProxyFree,
   vramshareProxyProgress, NULL, NULL}};


// ------------------------------------------------------------ the one-shot all-reduce on the direct lane
// VRAMShare fork: the two-rank one-shot all-reduce (misc/vramshare_oneshot.cc) between two cards that VRAMShare's direct
// transport carries (cards without CUDA P2P, such as a Tesla V100 and an RTX 3090 on NVIDIA's closed driver). Each
// rank's buffer is Vulkan video memory, exportable as a dma-buf and mapped by its own CUDA; the other rank maps it
// through VRAMShare's import, as direct mode maps NCCL's receive buffers (vramshareCudaImport), so the kernel's stores
// and flags take the same path as NCCL's own in direct mode.

extern ncclResult_t p2pCanConnect(int* ret, struct ncclComm* comm, struct ncclTopoGraph* graph,
                                  struct ncclPeerInfo* info1, struct ncclPeerInfo* info2);

// 1 when this rank and `peer` talk through VRAMShare's direct transport on this communicator: direct mode on (every
// rank, this lane), CUDA P2P not possible between them (NCCL tries its P2P transport first), and VRAMShare's pair check
// passed with CUDA's import both ways. The same checks the transports make, so both ranks get the same answer (and
// the setup compares them anyway). Otherwise 0 and *why says why.
int ncclVramshareDirectPair(struct ncclComm* comm, int peer, const char** why) {
  *why = nullptr;
  if (!ncclVramshareCommDirect(comm)) {
    *why = "the communicator is not on VRAMShare's direct lane";
    return 0;
  }
  struct ncclPeerInfo* me = comm->peerInfo + comm->rank;
  struct ncclPeerInfo* pe = comm->peerInfo + peer;
  int p2p = 0;
  if (p2pCanConnect(&p2p, comm, NULL, me, pe) != ncclSuccess) {
    (void)cudaGetLastError();
    *why = "NCCL's P2P check failed";
    return 0;
  }
  if (p2p) {
    *why = "CUDA P2P carries this pair";
    return 0;
  }
  int vs = 0;
  if (vramshareCanConnect(&vs, comm, NULL, me, pe) != ncclSuccess || !vs) {
    *why = "VRAMShare's pair check did not pass for this pair";
    return 0;
  }
  return 1;
}

struct ncclVramshareOneShotVk {
  VramshareGpu* gpu = nullptr;
  VramshareMem mem;
  cudaExternalMemory_t ext = nullptr;
  void* mine = nullptr;     // this card's mapping of its own buffer
  VramshareCudaImport imp;  // this card's mapping of the other rank's buffer
};

void ncclVramshareOneShotVkFree(struct ncclVramshareOneShotVk* vk) {
  if (vk == nullptr) return;
  vramshareCudaRelease(&vk->imp);
  if (vk->mine) (void)cudaFree(vk->mine);
  if (vk->ext) (void)cudaDestroyExternalMemory(vk->ext);
  if (vk->gpu) freeMem(vk->gpu, vk->mem);
  delete vk;
}

// This rank's buffer: `size` bytes of video memory, zeroed, mapped by this card's CUDA (*mine), and exported for rank
// `peer` as a dma-buf (*fdForPeer: its number in the peer's process, which is this one when both ranks share it). On
// failure *out stays null, *why says what failed, and nothing is left behind.
void ncclVramshareOneShotVkAlloc(struct ncclComm* comm, int peer, size_t size, struct ncclVramshareOneShotVk** out,
                                 void** mine, int* fdForPeer, std::string* why) {
  *out = nullptr;
  *mine = nullptr;
  *fdForPeer = -1;
  ncclVramshareOneShotVk* vk = new ncclVramshareOneShotVk;
  vk->gpu = vramshareGpu(comm->cudaDev);
  if (vk->gpu == nullptr) {
    *why = "no Vulkan device for this GPU";
    delete vk;
    return;
  }
  VkResult vr = allocExportable(vk->gpu, size,
                                VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT | VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT,
                                vk->mem);
  if (vr != VK_SUCCESS) {
    *why = "allocating " + std::to_string(size) + " bytes of video memory failed (VkResult " + std::to_string((int)vr) + ")";
    vk->gpu = nullptr;  // nothing to free
    ncclVramshareOneShotVkFree(vk);
    return;
  }
  if (cudaMapVk(vk->gpu, vk->mem, &vk->ext, &vk->mine) != ncclSuccess) {
    (void)cudaGetLastError();
    *why = "CUDA could not map the buffer on its own card";
    ncclVramshareOneShotVkFree(vk);
    return;
  }
  // flags and call counters start at zero (Vulkan memory comes uncleared); done before the other rank sees it
  cudaStream_t st = nullptr;
  cudaError_t e = cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking);
  if (e == cudaSuccess) e = cudaMemsetAsync(vk->mine, 0, size, st);
  if (e == cudaSuccess) e = cudaStreamSynchronize(st);
  if (st) (void)cudaStreamDestroy(st);
  if (e != cudaSuccess) {
    (void)cudaGetLastError();
    *why = std::string("clearing the buffer: ") + cudaGetErrorString(e);
    ncclVramshareOneShotVkFree(vk);
    return;
  }
  int fd = -1;
  if (exportFd(vk->gpu, vk->mem, VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT, &fd) != VK_SUCCESS || fd < 0) {
    *why = "exporting the buffer as a dma-buf failed";
    ncclVramshareOneShotVkFree(vk);
    return;
  }
  if (!vramshareSameProcess(comm->peerInfo + comm->rank, comm->peerInfo + peer)) {
    fd = vramshareSendFd(comm, peer, fd);  // into the other process (closes this one's)
    if (fd < 0) {
      *why = "handing the buffer to the other rank's process failed (the proxy's Unix socket)";
      ncclVramshareOneShotVkFree(vk);
      return;
    }
  }
  *out = vk;
  *mine = vk->mine;
  *fdForPeer = fd;
}

// Maps the other rank's buffer (`fd`: its dma-buf, a number in this process; closed here in any case) for this card's
// CUDA. Returns the pointer, or null with *why.
void* ncclVramshareOneShotVkImport(struct ncclComm* comm, struct ncclVramshareOneShotVk* vk, int fd, size_t size,
                                   std::string* why) {
  if (fd < 0) {
    *why = "the other rank's buffer did not arrive";
    return nullptr;
  }
  void* p = nullptr;
  if (vk == nullptr) {
    *why = "this rank has no buffer";
  } else if (vramshareCudaImport(comm->cudaDev, fd, size, &vk->imp, why) == ncclSuccess) {
    p = vk->imp.ptr;
  } else {
    *why = "mapping the other rank's buffer: " + *why;
  }
  close(fd);
  return p;
}
