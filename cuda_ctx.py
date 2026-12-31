"""
cuda_ctx.py - Zero-dependency native NVIDIA CUDA Driver API backend (libcuda.so.1 / nvcuda.dll).

Implements the exact Context / Module / Kernel / CUDA Graph / zero-copy mapped-memory /
async copy-engine interface used by run_cascade3.py and serve.py, so Cascade-3 runs directly
on any Linux or Windows/WSL2 NVIDIA GPU with NO PyTorch, NO tinygrad, and NO USB4 dock.
"""
from __future__ import annotations

import ctypes
import ctypes.util
import os
import struct
import sys
from dataclasses import dataclass
import numpy as np

CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT = 16
CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR = 75
CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR = 76
CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN = 97

CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_MEMORY_SIZE = 8

CU_MEMHOSTALLOC_PORTABLE = 0x01
CU_MEMHOSTALLOC_DEVICEMAP = 0x02

CU_STREAM_NON_BLOCKING = 0x01
CU_STREAM_CAPTURE_MODE_THREAD_LOCAL = 1

CU_LAUNCH_PARAM_END = ctypes.c_void_p(0)
CU_LAUNCH_PARAM_BUFFER_POINTER = ctypes.c_void_p(1)
CU_LAUNCH_PARAM_BUFFER_SIZE = ctypes.c_void_p(2)

SHT_SYMTAB = 2


def _load_libcuda() -> ctypes.CDLL:
  candidates = []
  if sys.platform == "win32":
    candidates.extend(["nvcuda.dll"])
  else:
    candidates.extend([
      "libcuda.so.1",
      "libcuda.so",
      "/usr/lib/x86_64-linux-gnu/libcuda.so.1",
      "/usr/lib/aarch64-linux-gnu/libcuda.so.1",
      "/usr/lib64/libcuda.so.1",
      "/usr/local/cuda/lib64/stubs/libcuda.so",
    ])
    found = ctypes.util.find_library("cuda")
    if found:
      candidates.insert(0, found)
  last_err = None
  for path in candidates:
    try:
      return ctypes.CDLL(path)
    except OSError as e:
      last_err = e
  raise RuntimeError(f"Could not load NVIDIA CUDA driver library (libcuda.so.1 / nvcuda.dll): {last_err}")


def cuda_available() -> bool:
  try:
    lib = _load_libcuda()
    if lib.cuInit(0) != 0:
      return False
    cnt = ctypes.c_int(0)
    if lib.cuDeviceGetCount(ctypes.byref(cnt)) != 0:
      return False
    return cnt.value > 0
  except Exception:
    return False


class CudaDriver:
  def __init__(self):
    lib = _load_libcuda()
    self.lib = lib

    def bind(name, argtypes, restype=ctypes.c_int):
      fn = getattr(lib, name)
      fn.argtypes = argtypes
      fn.restype = restype
      return fn

    c_vp, c_u64, c_sz, c_u32, c_i32 = (
      ctypes.c_void_p, ctypes.c_uint64, ctypes.c_size_t, ctypes.c_uint32, ctypes.c_int
    )
    self.cuInit = bind("cuInit", [c_u32])
    self.cuDeviceGetCount = bind("cuDeviceGetCount", [ctypes.POINTER(c_i32)])
    self.cuDeviceGet = bind("cuDeviceGet", [ctypes.POINTER(c_i32), c_i32])
    self.cuDeviceGetName = bind("cuDeviceGetName", [ctypes.c_char_p, c_i32, c_i32])
    self.cuDeviceGetAttribute = bind("cuDeviceGetAttribute", [ctypes.POINTER(c_i32), c_i32, c_i32])
    self.cuDevicePrimaryCtxRetain = bind("cuDevicePrimaryCtxRetain", [ctypes.POINTER(c_vp), c_i32])
    self.cuCtxSetCurrent = bind("cuCtxSetCurrent", [c_vp])
    self.cuMemGetInfo = bind("cuMemGetInfo_v2", [ctypes.POINTER(c_sz), ctypes.POINTER(c_sz)])
    self.cuMemAlloc = bind("cuMemAlloc_v2", [ctypes.POINTER(c_u64), c_sz])
    self.cuMemFree = bind("cuMemFree_v2", [c_u64])
    self.cuMemsetD8 = bind("cuMemsetD8_v2", [c_u64, ctypes.c_uint8, c_sz])
    self.cuMemsetD8Async = bind("cuMemsetD8Async", [c_u64, ctypes.c_uint8, c_sz, c_vp])
    self.cuMemHostAlloc = bind("cuMemHostAlloc", [ctypes.POINTER(c_vp), c_sz, c_u32])
    self.cuMemFreeHost = bind("cuMemFreeHost", [c_vp])
    self.cuMemHostGetDevicePointer = bind("cuMemHostGetDevicePointer_v2", [ctypes.POINTER(c_u64), c_vp, c_u32])
    self.cuMemcpyHtoD = bind("cuMemcpyHtoD_v2", [c_u64, c_vp, c_sz])
    self.cuMemcpyHtoDAsync = bind("cuMemcpyHtoDAsync_v2", [c_u64, c_vp, c_sz, c_vp])
    self.cuMemcpyDtoH = bind("cuMemcpyDtoH_v2", [c_vp, c_u64, c_sz])
    self.cuMemcpyDtoHAsync = bind("cuMemcpyDtoHAsync_v2", [c_vp, c_u64, c_sz, c_vp])
    self.cuMemcpyDtoDAsync = bind("cuMemcpyDtoDAsync_v2", [c_u64, c_u64, c_sz, c_vp])
    self.cuStreamCreate = bind("cuStreamCreate", [ctypes.POINTER(c_vp), c_u32])
    self.cuStreamSynchronize = bind("cuStreamSynchronize", [c_vp])
    self.cuStreamDestroy = bind("cuStreamDestroy_v2", [c_vp])
    self.cuModuleLoadData = bind("cuModuleLoadData", [ctypes.POINTER(c_vp), c_vp])
    self.cuModuleUnload = bind("cuModuleUnload", [c_vp])
    self.cuModuleGetFunction = bind("cuModuleGetFunction", [ctypes.POINTER(c_vp), c_vp, ctypes.c_char_p])
    self.cuFuncSetAttribute = bind("cuFuncSetAttribute", [c_vp, c_i32, c_i32])
    self.cuLaunchKernel = bind(
      "cuLaunchKernel",
      [c_vp, c_u32, c_u32, c_u32, c_u32, c_u32, c_u32, c_u32, c_vp, c_vp, c_vp],
    )
    self.cuStreamBeginCapture = bind("cuStreamBeginCapture_v2", [c_vp, c_i32])
    self.cuStreamEndCapture = bind("cuStreamEndCapture", [c_vp, ctypes.POINTER(c_vp)])
    if hasattr(lib, "cuGraphInstantiateWithFlags"):
      self._graph_inst_flags = True
      self.cuGraphInstantiate = bind("cuGraphInstantiateWithFlags", [ctypes.POINTER(c_vp), c_vp, c_u64])
    else:
      self._graph_inst_flags = False
      self.cuGraphInstantiate = bind("cuGraphInstantiate_v2", [ctypes.POINTER(c_vp), c_vp, ctypes.POINTER(c_vp), ctypes.c_char_p, c_sz])
    self.cuGraphLaunch = bind("cuGraphLaunch", [c_vp, c_vp])
    self.cuGraphDestroy = bind("cuGraphDestroy", [c_vp])
    self.cuGraphExecDestroy = bind("cuGraphExecDestroy", [c_vp])
    self.cuGetErrorName = bind("cuGetErrorName", [c_i32, ctypes.POINTER(ctypes.c_char_p)])
    self.cuGetErrorString = bind("cuGetErrorString", [c_i32, ctypes.POINTER(ctypes.c_char_p)])

  def check(self, code: int, what: str = "CUDA"):
    if code == 0:
      return
    name_p, msg_p = ctypes.c_char_p(), ctypes.c_char_p()
    self.cuGetErrorName(code, ctypes.byref(name_p))
    self.cuGetErrorString(code, ctypes.byref(msg_p))
    name = name_p.value.decode() if name_p.value else str(code)
    msg = msg_p.value.decode() if msg_p.value else ""
    raise RuntimeError(f"{what} failed: {name} ({code}): {msg}")


@dataclass
class Kernel:
  name: str
  func: ctypes.c_void_p
  max_dyn_shared: int = 49152


def _parse_cubin_kernel_names(elf: bytes) -> list[str]:
  """Extract all global kernel names (.text.<name>) from a raw ELF cubin."""
  assert elf[:4] == b"\x7fELF", "not an ELF cubin"
  shoff, = struct.unpack_from("<Q", elf, 0x28)
  shentsize, shnum, shstrndx = struct.unpack_from("<HHH", elf, 0x3a)
  raw = [struct.unpack_from("<IIQQQQIIQQ", elf, shoff + i * shentsize) for i in range(shnum)]
  strtab = raw[shstrndx][4]

  def cstr(o: int) -> str:
    return elf[o:elf.index(0, o)].decode()

  sec_names = [cstr(strtab + r[0]) for r in raw]
  sym_idx = next(i for i, r in enumerate(raw) if r[1] == SHT_SYMTAB)
  sym_off, sym_sz, sym_link = raw[sym_idx][4], raw[sym_idx][5], raw[sym_idx][6]
  symstr_off = raw[sym_link][4]

  names = []
  for i in range(sym_sz // 24):
    st_name, st_info, _, st_shndx, _, _ = struct.unpack_from("<IBBHQQ", elf, sym_off + i * 24)
    if st_shndx == 0 or st_shndx >= shnum:
      continue
    if (st_info & 0xf) == 2 and (st_info >> 4) in (0, 1):
      nm = cstr(symstr_off + st_name)
      if nm and sec_names[st_shndx] == f".text.{nm}":
        names.append(nm)
  return names


class Module:
  def __init__(self, ctx: "Context", elf: bytes):
    self.ctx = ctx
    self.drv = ctx.drv
    self.mod = ctypes.c_void_p()
    buf = ctypes.create_string_buffer(elf)
    self._keep_elf = buf
    self.drv.check(self.drv.cuModuleLoadData(ctypes.byref(self.mod), buf), "cuModuleLoadData")
    self.kernels: dict[str, Kernel] = {}
    for nm in _parse_cubin_kernel_names(elf):
      fn = ctypes.c_void_p()
      rc = self.drv.cuModuleGetFunction(ctypes.byref(fn), self.mod, nm.encode())
      if rc == 0:
        self.kernels[nm] = Kernel(nm, fn)


def _host_ptr_and_len(data) -> tuple[int, int, object]:
  """Zero-copy host pointer + byte length for bytes, bytearray, memoryview, or numpy array."""
  if isinstance(data, np.ndarray):
    arr = np.ascontiguousarray(data).view(np.uint8).ravel()
  else:
    mv = memoryview(data)
    if not mv.c_contiguous:
      mv = memoryview(mv.tobytes())
    arr = np.frombuffer(mv, dtype=np.uint8)
  if arr.nbytes == 0:
    return 0, 0, arr
  return int(arr.ctypes.data), int(arr.nbytes), arr


class _CudaAsyncCopy:
  """Mimics tgcu.AsyncCopy (h2d / d2h / d2h_arm / d2h_collect) over native CUDA streams."""

  def __init__(self, ctx: "Context"):
    self.ctx = ctx
    self.drv = ctx.drv
    self._arm_va = 0
    self._arm_n = 0
    self._pin_cap = 65536
    self._pin_ptr = ctypes.c_void_p()
    self.drv.check(
      self.drv.cuMemHostAlloc(ctypes.byref(self._pin_ptr), self._pin_cap, CU_MEMHOSTALLOC_PORTABLE),
      "cuMemHostAlloc(d2h_pin)",
    )
    self._pin_arr = (ctypes.c_ubyte * self._pin_cap).from_address(self._pin_ptr.value)
    self._pin_mv = memoryview(self._pin_arr).cast("B")

  def _ensure_pin(self, n: int):
    if n <= self._pin_cap:
      return
    self.drv.cuMemFreeHost(self._pin_ptr)
    self._pin_cap = ((n + 65535) // 65536) * 65536
    self._pin_ptr = ctypes.c_void_p()
    self.drv.check(
      self.drv.cuMemHostAlloc(ctypes.byref(self._pin_ptr), self._pin_cap, CU_MEMHOSTALLOC_PORTABLE),
      "cuMemHostAlloc(d2h_pin_grow)",
    )
    self._pin_arr = (ctypes.c_ubyte * self._pin_cap).from_address(self._pin_ptr.value)
    self._pin_mv = memoryview(self._pin_arr).cast("B")

  def h2d(self, va: int, data):
    ptr, n, keep = _host_ptr_and_len(data)
    if n == 0:
      return
    self.drv.check(self.drv.cuMemcpyHtoDAsync(va, ptr, n, self.ctx.stream), "cuMemcpyHtoDAsync")
    self.drv.check(self.drv.cuStreamSynchronize(self.ctx.stream), "cuStreamSynchronize(h2d)")
    del keep

  def d2h(self, va: int, size: int) -> bytes:
    if size == 0:
      return b""
    out = bytearray(size)
    arr = (ctypes.c_char * size).from_buffer(out)
    self.drv.check(self.drv.cuMemcpyDtoHAsync(ctypes.addressof(arr), va, size, self.ctx.stream), "cuMemcpyDtoHAsync")
    self.drv.check(self.drv.cuStreamSynchronize(self.ctx.stream), "cuStreamSynchronize(d2h)")
    return bytes(out)

  def d2h_arm(self, va: int, size: int, sem_va: int = 0, want: int = 0):
    self._arm_va = va
    self._arm_n = size
    self._ensure_pin(size)

  def d2h_collect(self, timeout: int = 20000) -> bytes:
    n = self._arm_n
    if n == 0:
      self.ctx.synchronize()
      return b""
    self.drv.check(
      self.drv.cuMemcpyDtoHAsync(self._pin_ptr.value, self._arm_va, n, self.ctx.stream),
      "cuMemcpyDtoHAsync",
    )
    self.drv.check(self.drv.cuStreamSynchronize(self.ctx.stream), "cuStreamSynchronize")
    return bytes(self._pin_mv[:n])


class Context:
  """Native NVIDIA CUDA Driver API context matching tgcu.Context's surface."""

  backend = "cuda"

  def __init__(self, device_id: int = 0):
    self.drv = CudaDriver()
    self.drv.check(self.drv.cuInit(0), "cuInit")
    self.device_id = int(device_id)
    self.dev = ctypes.c_int(0)
    self.drv.check(self.drv.cuDeviceGet(ctypes.byref(self.dev), self.device_id), f"cuDeviceGet({device_id})")

    name_buf = ctypes.create_string_buffer(256)
    self.drv.check(self.drv.cuDeviceGetName(name_buf, 256, self.dev), "cuDeviceGetName")
    self.gpu_name = name_buf.value.decode(errors="replace")

    maj, mn, sms, max_smem = ctypes.c_int(), ctypes.c_int(), ctypes.c_int(), ctypes.c_int()
    self.drv.check(self.drv.cuDeviceGetAttribute(ctypes.byref(maj), CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, self.dev))
    self.drv.check(self.drv.cuDeviceGetAttribute(ctypes.byref(mn), CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, self.dev))
    self.drv.check(self.drv.cuDeviceGetAttribute(ctypes.byref(sms), CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, self.dev))
    self.drv.cuDeviceGetAttribute(ctypes.byref(max_smem), CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN, self.dev)
    self.cc = (maj.value, mn.value)
    self.sm_count = sms.value
    self.max_optin_smem = max_smem.value or 101376

    self.cu_ctx = ctypes.c_void_p()
    self.drv.check(self.drv.cuDevicePrimaryCtxRetain(ctypes.byref(self.cu_ctx), self.dev), "cuDevicePrimaryCtxRetain")
    self.drv.check(self.drv.cuCtxSetCurrent(self.cu_ctx), "cuCtxSetCurrent")

    free_b, total_b = ctypes.c_size_t(), ctypes.c_size_t()
    self.drv.check(self.drv.cuMemGetInfo(ctypes.byref(free_b), ctypes.byref(total_b)), "cuMemGetInfo")
    self.vram_free = free_b.value
    self.vram_total = total_b.value

    self.stream = ctypes.c_void_p()
    self.cap_stream = ctypes.c_void_p()
    self.drv.check(self.drv.cuStreamCreate(ctypes.byref(self.stream), CU_STREAM_NON_BLOCKING), "cuStreamCreate")
    self.drv.check(self.drv.cuStreamCreate(ctypes.byref(self.cap_stream), CU_STREAM_NON_BLOCKING), "cuStreamCreate(cap)")

    # Zero-copy mapped pinned host slab (matches tgcu mapped_alloc / mapped_mv!)
    self.mapped_size = int(os.getenv("QWEN38_MAPPED_MIB", os.getenv("CASCADE3_MAPPED_MIB", "4"))) << 20
    self._mapped_host_ptr = ctypes.c_void_p()
    self.drv.check(
      self.drv.cuMemHostAlloc(
        ctypes.byref(self._mapped_host_ptr),
        self.mapped_size,
        CU_MEMHOSTALLOC_PORTABLE | CU_MEMHOSTALLOC_DEVICEMAP,
      ),
      "cuMemHostAlloc(mapped)",
    )
    mapped_va = ctypes.c_uint64(0)
    self.drv.check(
      self.drv.cuMemHostGetDevicePointer(ctypes.byref(mapped_va), self._mapped_host_ptr, 0),
      "cuMemHostGetDevicePointer",
    )
    self.mapped_va = mapped_va.value
    self._mapped_arr = (ctypes.c_ubyte * self.mapped_size).from_address(self._mapped_host_ptr.value)
    self.mapped_mv = memoryview(self._mapped_arr).cast("B")
    self.mapped_head = 0

    self.sem_va = 0
    self.sem_value = 0
    self.pending: list = []
    self._allocs: set[int] = set()
    self._graphs: list[ctypes.c_void_p] = []
    self.ace = _CudaAsyncCopy(self)

  def num_sms(self) -> int:
    return self.sm_count

  def malloc(self, size: int) -> int:
    sz = max(256, (int(size) + 255) & ~255)
    dptr = ctypes.c_uint64(0)
    self.drv.check(self.drv.cuMemAlloc(ctypes.byref(dptr), sz), f"cuMemAlloc({sz})")
    self.drv.check(self.drv.cuMemsetD8Async(dptr.value, 0, sz, self.stream), "cuMemsetD8Async")
    self._allocs.add(dptr.value)
    return dptr.value

  def free(self, va: int):
    if va in self._allocs:
      self.synchronize()
      self.drv.check(self.drv.cuMemFree(va), "cuMemFree")
      self._allocs.discard(va)

  def mapped_alloc(self, size: int) -> tuple[int, int]:
    off = self.mapped_head
    self.mapped_head = (off + size + 0xfff) & ~0xfff
    if self.mapped_head > self.mapped_size:
      raise MemoryError("CUDA mapped pinned arena full")
    return self.mapped_va + off, off

  def write_vram(self, va: int, data, ordered: bool | None = True):
    if not data:
      return
    if ordered:
      self.synchronize()
    self.ace.h2d(va, data)

  def read_vram(self, va: int, size: int, ordered: bool = True) -> bytes:
    if ordered:
      self.synchronize()
    return self.ace.d2h(va, size)

  def copy_d2d_batch(self, pairs: list[tuple[int, int, int]]):
    for dst, src, n in pairs:
      if n > 0:
        self.drv.check(self.drv.cuMemcpyDtoDAsync(dst, src, n, self.stream), "cuMemcpyDtoDAsync")
    self.synchronize()

  def _ensure_smem(self, k: Kernel, dyn_shared: int):
    if dyn_shared > k.max_dyn_shared:
      req = min(self.max_optin_smem, max(dyn_shared, 65536))
      self.drv.check(
        self.drv.cuFuncSetAttribute(k.func, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_MEMORY_SIZE, req),
        f"cuFuncSetAttribute({k.name}, smem={dyn_shared})",
      )
      k.max_dyn_shared = req

  def _exec_rec(self, rec, stream: ctypes.c_void_p, keep_alive: list | None = None):
    k, grid, block, dyn_shared, params = rec
    self._ensure_smem(k, dyn_shared)
    pbuf = ctypes.create_string_buffer(params, len(params))
    psize = ctypes.c_size_t(len(params))
    extra = (ctypes.c_void_p * 5)(
      CU_LAUNCH_PARAM_BUFFER_POINTER,
      ctypes.cast(pbuf, ctypes.c_void_p),
      CU_LAUNCH_PARAM_BUFFER_SIZE,
      ctypes.cast(ctypes.byref(psize), ctypes.c_void_p),
      CU_LAUNCH_PARAM_END,
    )
    if keep_alive is not None:
      keep_alive.append((pbuf, psize, extra))
    self.drv.check(
      self.drv.cuLaunchKernel(
        k.func,
        grid[0], grid[1], grid[2],
        block[0], block[1], block[2],
        dyn_shared,
        stream,
        None,
        ctypes.cast(extra, ctypes.c_void_p),
      ),
      f"cuLaunchKernel({k.name}, grid={grid}, block={block}, smem={dyn_shared})",
    )

  def launch(self, k: Kernel, grid: tuple, block: tuple, dyn_shared: int, params: bytes):
    self.pending.append((k, grid, block, int(dyn_shared), params))

  def flush(self):
    if not self.pending:
      return
    recs, self.pending = self.pending, []
    for rec in recs:
      self._exec_rec(rec, self.stream)
    self.sem_value += 1

  def synchronize(self, timeout_s: float = 10.0):
    self.flush()
    self.drv.check(self.drv.cuStreamSynchronize(self.stream), "cuStreamSynchronize")

  def graph_instantiate(self, recs: list) -> ctypes.c_void_p:
    # Ensure dynamic SMEM attributes are set BEFORE entering stream capture!
    for k, _, _, dyn_shared, _ in recs:
      self._ensure_smem(k, dyn_shared)

    keep_alive = []
    self.drv.check(
      self.drv.cuStreamBeginCapture(self.cap_stream, CU_STREAM_CAPTURE_MODE_THREAD_LOCAL),
      "cuStreamBeginCapture",
    )
    try:
      for rec in recs:
        self._exec_rec(rec, self.cap_stream, keep_alive=keep_alive)
    except Exception:
      g_tmp = ctypes.c_void_p()
      self.drv.cuStreamEndCapture(self.cap_stream, ctypes.byref(g_tmp))
      if g_tmp.value:
        self.drv.cuGraphDestroy(g_tmp)
      raise

    graph = ctypes.c_void_p()
    self.drv.check(self.drv.cuStreamEndCapture(self.cap_stream, ctypes.byref(graph)), "cuStreamEndCapture")
    keep_alive.clear()
    gexec = ctypes.c_void_p()
    if self.drv._graph_inst_flags:
      self.drv.check(self.drv.cuGraphInstantiate(ctypes.byref(gexec), graph, 0), "cuGraphInstantiateWithFlags")
    else:
      self.drv.check(self.drv.cuGraphInstantiate(ctypes.byref(gexec), graph, None, None, 0), "cuGraphInstantiate")
    self.drv.check(self.drv.cuGraphDestroy(graph), "cuGraphDestroy")
    self._graphs.append(gexec)
    return gexec

  def graph_launch(self, gexec: ctypes.c_void_p):
    self.flush()
    self.drv.check(self.drv.cuGraphLaunch(gexec, self.stream), "cuGraphLaunch")
    self.sem_value += 1
