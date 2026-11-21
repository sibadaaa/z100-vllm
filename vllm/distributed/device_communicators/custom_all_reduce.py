# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import os
from contextlib import contextmanager
from typing import Literal, cast

import torch
import torch.distributed as dist
from torch.distributed import ProcessGroup

import vllm.envs as envs
from vllm import _custom_ops as ops
from vllm.distributed.device_communicators.all_reduce_utils import (
    CUSTOM_ALL_REDUCE_MAX_SIZES,
    gpu_p2p_access_check,
)
from vllm.distributed.parallel_state import in_the_same_node_as
from vllm.logger import init_logger
from vllm.platforms import current_platform
from vllm.platforms.hygon_dtk import dcu_custom_ar_enabled

try:
    ops.meta_size()
    custom_ar = True
except Exception:
    # For CPUs
    custom_ar = False

try:
    import torch.distributed._symmetric_memory as torch_symm_mem
except ImportError:
    torch_symm_mem = None

logger = init_logger(__name__)

_ReduceScatterBackend = Literal["legacy", "mnnvl_lamport", "mnnvl_multimem"]
_MNNVL_MULTIMEM_REDUCE_SCATTER_WORLD_SIZES = (2, 4, 8)


_DCU_CUSTOM_AR_ALGOS = ("1stage", "oneshot", "2stage", "twoshot")


def _dcu_custom_ar_algo() -> str:
    # Must match the exact strcmp values in csrc/custom_all_reduce.cuh: no
    # strip/lower, so a value the C++ dispatch would reject at runtime is
    # rejected here first and the RCCL all-reduce is kept instead.
    return os.getenv("VLLM_CUSTOM_ALLREDUCE_ALGO", "")


def _has_local_multicast_support(device: torch.device) -> bool:
    """Return whether this CUDA device can allocate multicast memory."""
    if torch_symm_mem is None or not current_platform.is_cuda():
        return False
    if device.index is None:
        return False

    try:
        from torch._C._autograd import DeviceType
        from torch._C._distributed_c10d import _SymmetricMemory

        return _SymmetricMemory.has_multicast_support(
            DeviceType.CUDA,
            device.index,
        )
    except Exception as error:
        logger.debug("MNNVL capability probe failed: %s", error)
        return False


def _all_ranks_true(group: ProcessGroup, local_value: bool) -> bool:
    group_value = torch.tensor(int(local_value), dtype=torch.int32, device="cpu")
    dist.all_reduce(group_value, op=dist.ReduceOp.MIN, group=group)
    return bool(group_value.item())


def _group_can_attempt_mnnvl(
    group: ProcessGroup,
    device: torch.device,
) -> bool:
    """Return whether every rank can enter the cross-node MNNVL path.

    MNNVL is available only on Blackwell-class GPUs. Local multicast support
    is necessary but does not establish that the process group spans an MNNVL
    domain; the symmetric-memory rendezvous below performs that group-level
    check. The CPU all-reduce keeps every rank on the same control-flow path
    when a heterogeneous or partially configured group is encountered.
    """
    device_index = device.index
    local_support = (
        device_index is not None
        and current_platform.has_device_capability(100, device_index)
        and _has_local_multicast_support(device)
    )
    return _all_ranks_true(group, local_support)


def _can_p2p(rank: int, world_size: int) -> bool:
    for i in range(world_size):
        if i == rank:
            continue
        if envs.VLLM_SKIP_P2P_CHECK:
            logger.debug("Skipping P2P check and trusting the driver's P2P report.")
            # can_device_access_peer takes visible device ordinals, while
            # rank and i are logical local IDs.
            return torch.cuda.can_device_access_peer(
                current_platform.logical_device_id_to_visible_device_id(rank),
                current_platform.logical_device_id_to_visible_device_id(i),
            )
        if not gpu_p2p_access_check(rank, i):
            return False
    return True


def _supports_mnnvl_multimem_reduce_scatter(
    device: torch.device, world_size: int
) -> bool:
    return (
        world_size in _MNNVL_MULTIMEM_REDUCE_SCATTER_WORLD_SIZES
        and device.index is not None
        and (
            current_platform.is_device_capability((10, 0), device.index)
            or current_platform.is_device_capability((10, 3), device.index)
        )
        and _has_local_multicast_support(device)
    )


from vllm.distributed.utils import is_weak_contiguous  # noqa: E402


class CustomAllreduce:
    _SUPPORTED_WORLD_SIZES = [2, 4, 6, 8, 16]
    batch_invariant = False
    _DEFAULT_ALL_GATHER_MAX_SIZE = 2 * 1024 * 1024
    _DEFAULT_MNNVL_ALL_GATHER_MAX_SIZES = {
        2: 8 * 1024 * 1024,
        4: 4 * 1024 * 1024,
        6: 2 * 1024 * 1024,
        8: 2 * 1024 * 1024,
        16: 2 * 1024 * 1024,
    }
    _DEFAULT_REDUCE_SCATTER_MAX_SIZE = 16 * 1024 * 1024
    _DEFAULT_MNNVL_REDUCE_SCATTER_MAX_SIZE = 16 * 1024 * 1024
    _DEFAULT_MNNVL_MULTIMEM_REDUCE_SCATTER_MAX_SIZE = 64 * 1024 * 1024
    _MNNVL_MULTIMEM_REDUCE_SCATTER_BLOCKS = 8

    # max_size: max supported allreduce size
    def __init__(
        self,
        group: ProcessGroup,
        device: int | str | torch.device,
        max_size=8192 * 1024,
        max_all_gather_size=_DEFAULT_ALL_GATHER_MAX_SIZE,
        max_mnnvl_all_gather_size=None,
        max_reduce_scatter_size=_DEFAULT_REDUCE_SCATTER_MAX_SIZE,
        max_mnnvl_reduce_scatter_size=_DEFAULT_MNNVL_REDUCE_SCATTER_MAX_SIZE,
        max_mnnvl_multimem_reduce_scatter_size=(
            _DEFAULT_MNNVL_MULTIMEM_REDUCE_SCATTER_MAX_SIZE
        ),
        symm_mem_enabled=False,
        *,
        register_graph_buffers: bool = True,
    ) -> None:
        """Args:
            group: the process group to work on. If None, it will use the
                default process group.
            device: the device to bind the CustomAllreduce to. If None,
                it will be bound to f"cuda:{local_rank}".
            register_graph_buffers: whether graph capture IPC-registers its buffers.
        It is the caller's responsibility to make sure each communicator
        is bind to a unique device, and all communicators in this group
        are in the same node.

        """
        self._IS_CAPTURING = False
        # S33 WP2: on gfx906, P2P reads of peer graph-pool activations (plain
        # cached memory) return stale data -- the PCIe P2P path does not snoop
        # the producer's L2. Graph capture therefore must NOT hand the
        # graph-pool tensor to the peer kernels; force the copy-into-
        # registered-fine-grain-buffer path (registered=False) for captures,
        # which reads fresh data on the producer and writes uncached memory.
        if register_graph_buffers and dcu_custom_ar_enabled():
            logger.warning_once(
                "VLLM_DCU_CUSTOM_AR=1: capturing graphs with "
                "register_graph_buffers=False (copy-into-fine-grain-buffer "
                "path) because gfx906 P2P reads of cached peer memory are "
                "stale."
            )
            register_graph_buffers = False
        self._capture_registered = register_graph_buffers
        self._ptr = 0
        self.disabled = True
        self.mnnvl_buffer = None
        self.mnnvl_handle = None
        self.mnnvl_peer_buffers: list[torch.Tensor] | None = None
        self.mnnvl_multicast_ptr = 0
        self.mnnvl_buffer_size = 0
        self.mnnvl_lamport_ag_local_ptr = 0
        self.mnnvl_lamport_ag_multicast_ptr = 0
        self.mnnvl_lamport_rs_local_ptr = 0
        self.mnnvl_lamport_epochs = None
        self.mnnvl_lamport_ag_epoch_ptr = 0
        self.mnnvl_lamport_rs_epoch_ptr = 0
        self.mnnvl_multimem_rs_supported = False
        self.mnnvl_multimem_rs_initialized = False
        self.mnnvl_multimem_rs_buffer = None
        self.mnnvl_multimem_rs_handle = None
        self.mnnvl_multimem_rs_buffer_size = 0
        self.mnnvl_multimem_rs_local_ptr = 0
        self.mnnvl_multimem_rs_multicast_ptr = 0
        self.mnnvl_only = False
        self.batch_invariant = envs.VLLM_BATCH_INVARIANT

        if not custom_ar:
            # disable because of missing custom allreduce library
            # e.g. in a non-GPU environment
            logger.info_once(
                "Custom allreduce is disabled because "
                "of missing custom allreduce library"
            )
            return

        self.group = group

        assert dist.get_backend(group) != dist.Backend.NCCL, (
            "CustomAllreduce should be attached to a non-NCCL group."
        )

        same_node = all(in_the_same_node_as(group, source_rank=0))
        self.mnnvl_only = not same_node

        rank = dist.get_rank(group=self.group)
        self.rank = rank
        world_size = dist.get_world_size(group=self.group)
        if world_size == 1:
            # No need to initialize custom allreduce for single GPU case.
            return

        if world_size not in CustomAllreduce._SUPPORTED_WORLD_SIZES:
            logger.warning_once(
                "Custom allreduce is disabled due to an unsupported world"
                " size: %d. Supported world sizes: %s. To silence this "
                "warning, specify disable_custom_all_reduce=True explicitly.",
                world_size,
                str(CustomAllreduce._SUPPORTED_WORLD_SIZES),
            )
            return

        if isinstance(device, int):
            device = torch.device(f"cuda:{device}")
        elif isinstance(device, str):
            device = torch.device(device)
        # now `device` is a `torch.device` object
        assert isinstance(device, torch.device)
        self.device = device
        mnnvl_multimem_rs_supported = _supports_mnnvl_multimem_reduce_scatter(
            device, world_size
        )
        if not same_node and not _group_can_attempt_mnnvl(group, device):
            logger.warning(
                "Custom collectives are disabled because this multi-node "
                "group does not have MNNVL-capable GPUs on every rank."
            )
            return
        device_capability = current_platform.get_device_capability()
        if (
            current_platform.is_cuda()
            and symm_mem_enabled
            and device_capability is not None
        ):
            device_capability_str = device_capability.as_version_str()
            if (
                device_capability_str in CUSTOM_ALL_REDUCE_MAX_SIZES
                and world_size in CUSTOM_ALL_REDUCE_MAX_SIZES[device_capability_str]
            ):
                max_size = min(
                    CUSTOM_ALL_REDUCE_MAX_SIZES[device_capability_str][world_size],
                    max_size,
                )
        # device.index is a visible ordinal, not a logical local ID.
        fully_connected = False
        if same_node:
            physical_device_id = (
                current_platform.visible_device_id_to_physical_device_id(device.index)
            )
            tensor = torch.tensor([physical_device_id], dtype=torch.int, device="cpu")
            gather_list = [
                torch.tensor([0], dtype=torch.int, device="cpu")
                for _ in range(world_size)
            ]
            dist.all_gather(gather_list, tensor, group=self.group)
            physical_device_ids = [t.item() for t in gather_list]
            assert current_platform.is_cuda_alike()
            fully_connected = current_platform.is_fully_connected(physical_device_ids)
        if same_node and world_size > 2 and not fully_connected:
            if dcu_custom_ar_enabled():
                # Opt-in for gfx906 PCIe-only groups (WP2). Only warn: the
                # kernels need VLLM_CUSTOM_ALLREDUCE_ALGO to be forced and
                # peer P2P across the PCIe switch to actually work.
                logger.warning(
                    "Custom allreduce: enabling on a %d-rank PCIe-only group "
                    "because VLLM_DCU_CUSTOM_AR=1. If this hangs, fall back "
                    "to RCCL by unsetting the env var.",
                    world_size,
                )
            else:
                logger.warning(
                    "Custom allreduce is disabled because it's not supported on"
                    " more than two PCIe-only GPUs. To silence this warning, "
                    "specify disable_custom_all_reduce=True explicitly."
                )
                return
        # test P2P capability, this checks software/cudaruntime support
        # this is expensive to compute at the first time
        # then we cache the result
        # On AMD GPU, p2p is always enabled between XGMI connected GPUs
        if (
            same_node
            and not current_platform.is_rocm()
            and not _can_p2p(rank, world_size)
        ):
            logger.warning(
                "Custom allreduce is disabled because your platform lacks "
                "GPU P2P capability or P2P test failed. To silence this "
                "warning, specify disable_custom_all_reduce=True explicitly."
            )
            return

        self.disabled = False
        # Buffers memory are owned by this Python class and passed to C++.
        # Metadata composes of two parts: metadata for synchronization and a
        # temporary buffer for storing intermediate allreduce results.
        if same_node:
            self.meta_ptrs = self.create_shared_buffer(
                ops.meta_size() + max_size, group=group, uncached=True
            )
        else:
            meta_ptr, _ = ops.allocate_shared_buffer_and_handle(ops.meta_size())
            self.meta_ptrs = [meta_ptr] * world_size
        # This is a pre-registered IPC buffer. In eager mode, input tensors
        # are first copied into this buffer before the operation is performed
        legacy_buffer_size = max(max_size, max_all_gather_size, max_reduce_scatter_size)
        if same_node:
            self.buffer_ptrs = self.create_shared_buffer(
                legacy_buffer_size,
                group=group,
            )
        else:
            buffer_ptr, _ = ops.allocate_shared_buffer_and_handle(legacy_buffer_size)
            self.buffer_ptrs = [buffer_ptr] * world_size
        # This stores tuples of pointers to IPC buffers from all ranks.
        # Each registered tuple contains at most 16 addresses.
        # Allocating 8MB is enough for 65536 such tuples. The largest model uses
        # fewer than 10000 registered tuples.
        self.rank_data = torch.empty(
            8 * 1024 * 1024, dtype=torch.uint8, device=self.device
        )
        self.max_size = max_size
        self.max_all_gather_size = max_all_gather_size
        if max_mnnvl_all_gather_size is None:
            max_mnnvl_all_gather_size = self._DEFAULT_MNNVL_ALL_GATHER_MAX_SIZES[
                world_size
            ]
        self.max_mnnvl_all_gather_size = max_mnnvl_all_gather_size
        self.max_reduce_scatter_size = max_reduce_scatter_size
        self.max_mnnvl_reduce_scatter_size = max_mnnvl_reduce_scatter_size
        self.max_mnnvl_multimem_reduce_scatter_size = (
            max_mnnvl_multimem_reduce_scatter_size
        )
        self.rank = rank
        self.world_size = world_size
        # S39 B1 probe: one-time log of custom-AR refusals (H1 capture vs H2
        # size-gate verdict).  Active only with VLLM_DCU_CUSTOM_AR_FALLBACK_LOG=1.
        self._fallback_seen: set[tuple] = set()
        self.fully_connected = fully_connected
        self._ptr = ops.init_custom_ar(
            self.meta_ptrs, self.rank_data, rank, self.fully_connected
        )
        ops.register_buffer(self._ptr, self.buffer_ptrs)
        self._init_mnnvl_buffer(
            max(
                max_mnnvl_all_gather_size * world_size,
                max_mnnvl_reduce_scatter_size,
            )
        )
        if world_size in _MNNVL_MULTIMEM_REDUCE_SCATTER_WORLD_SIZES:
            self.mnnvl_multimem_rs_supported = _all_ranks_true(
                self.group,
                mnnvl_multimem_rs_supported and bool(self.mnnvl_multicast_ptr),
            )
        if not same_node and not self.mnnvl_multicast_ptr:
            logger.warning(
                "Custom collectives are disabled because this multi-node "
                "group does not support MNNVL multicast."
            )
            self.close()
            self.disabled = True

    def _init_mnnvl_buffer(self, stage_size: int) -> None:
        if torch_symm_mem is None or not current_platform.is_cuda():
            return
        try:
            buffer_size = stage_size * 6
            buffer = torch_symm_mem.empty(
                buffer_size, dtype=torch.uint8, device=self.device
            )
            handle = torch_symm_mem.rendezvous(buffer, self.group.group_name)
            if handle.multicast_ptr == 0:
                return
            peer_buffers = [
                handle.get_buffer(
                    peer,
                    (buffer_size,),
                    torch.uint8,
                    storage_offset=0,
                )
                for peer in range(self.world_size)
            ]
            ptrs = [peer_buffer.data_ptr() for peer_buffer in peer_buffers]
            lamport_ag_offset = 0
            lamport_rs_offset = stage_size * 3
            lamport_ag_ptrs = [ptr + lamport_ag_offset for ptr in ptrs]
            lamport_rs_ptrs = [ptr + lamport_rs_offset for ptr in ptrs]
            ops.register_buffer(self._ptr, lamport_ag_ptrs)
            ops.register_buffer(self._ptr, lamport_rs_ptrs)

            buffer.view(torch.int32).fill_(-2147483648)
            epochs = torch.zeros(
                (2, 32),
                dtype=torch.int32,
                device=self.device,
            )
            torch.accelerator.synchronize()
            dist.barrier(group=self.group)

            self.mnnvl_buffer = buffer
            self.mnnvl_handle = handle
            self.mnnvl_peer_buffers = peer_buffers
            self.mnnvl_multicast_ptr = handle.multicast_ptr
            self.mnnvl_buffer_size = stage_size
            self.mnnvl_lamport_ag_local_ptr = lamport_ag_ptrs[self.rank]
            self.mnnvl_lamport_ag_multicast_ptr = (
                handle.multicast_ptr + lamport_ag_offset
            )
            self.mnnvl_lamport_rs_local_ptr = lamport_rs_ptrs[self.rank]
            self.mnnvl_lamport_epochs = epochs
            self.mnnvl_lamport_ag_epoch_ptr = epochs[0].data_ptr()
            self.mnnvl_lamport_rs_epoch_ptr = epochs[1].data_ptr()
        except RuntimeError as error:
            logger.debug("MNNVL AG/RS initialization failed: %s", error)

    def _init_mnnvl_multimem_reduce_scatter_buffer(self) -> None:
        if self.mnnvl_multimem_rs_initialized:
            return
        self.mnnvl_multimem_rs_initialized = True
        if not self.mnnvl_multimem_rs_supported:
            return

        assert torch_symm_mem is not None
        buffer = None
        signal_size = ops.meta_size()
        try:
            buffer = torch_symm_mem.empty(
                signal_size + self.max_mnnvl_multimem_reduce_scatter_size,
                dtype=torch.uint8,
                device=self.device,
            )
        except RuntimeError as error:
            logger.debug("MNNVL multimem RS allocation failed: %s", error)
        if not _all_ranks_true(self.group, buffer is not None):
            logger.warning_once(
                "MNNVL multimem reduce-scatter symmetric-memory allocation "
                "failed on at least one rank; falling back to NCCL.",
                scope="global",
            )
            return
        assert buffer is not None

        handle = None
        try:
            handle = torch_symm_mem.rendezvous(buffer, self.group.group_name)
            if handle is not None:
                buffer[:signal_size].zero_()
                torch.accelerator.synchronize()
        except RuntimeError as error:
            logger.debug("MNNVL multimem RS rendezvous failed: %s", error)
        if not _all_ranks_true(
            self.group,
            handle is not None and bool(handle.multicast_ptr),
        ):
            logger.warning_once(
                "MNNVL multimem reduce-scatter symmetric-memory rendezvous "
                "failed on at least one rank; falling back to NCCL.",
                scope="global",
            )
            return
        assert handle is not None

        self.mnnvl_multimem_rs_buffer = buffer
        self.mnnvl_multimem_rs_handle = handle
        self.mnnvl_multimem_rs_buffer_size = self.max_mnnvl_multimem_reduce_scatter_size
        self.mnnvl_multimem_rs_local_ptr = buffer.data_ptr() + signal_size
        self.mnnvl_multimem_rs_multicast_ptr = handle.multicast_ptr + signal_size

    @contextmanager
    def capture(self):
        """The main responsibility of this context manager is the
        `register_graph_buffers` call at the end of the context.
        It records all the buffer addresses used in the CUDA graph.
        """
        try:
            self._IS_CAPTURING = True
            yield
        finally:
            self._IS_CAPTURING = False
            if not self.disabled:
                self.register_graph_buffers()

    def register_graph_buffers(self):
        handle, offset = ops.get_graph_buffer_ipc_meta(self._ptr)
        logger.debug("Registering %d cuda graph addresses", len(offset))
        # We cannot directly use `dist.all_gather_object` here
        # because it is incompatible with `gloo` backend under inference mode.
        # see https://github.com/pytorch/pytorch/issues/126032 for details.
        all_data: list[list[list[int] | None]]
        all_data = [[None, None] for _ in range(dist.get_world_size(group=self.group))]
        all_data[self.rank] = [handle, offset]
        ranks = sorted(dist.get_process_group_ranks(group=self.group))
        for i, rank in enumerate(ranks):
            dist.broadcast_object_list(
                all_data[i], src=rank, group=self.group, device="cpu"
            )
        # Unpack list of tuples to tuple of lists.
        handles = cast(list[list[int]], [d[0] for d in all_data])
        offsets = cast(list[list[int]], [d[1] for d in all_data])
        ops.register_graph_buffers(self._ptr, handles, offsets)

    def _log_refusal(self, inp: torch.Tensor, reason: str) -> None:
        """S39 B1 probe: one-time log of custom-AR refusals per
        (rank, shape, dtype, contiguity, capturing, reason) so one profile
        window decides whether the nccl ring fallback is capture-driven (H1)
        or size-gate-driven (H2).  Active only with
        VLLM_DCU_CUSTOM_AR_FALLBACK_LOG=1."""
        if os.environ.get("VLLM_DCU_CUSTOM_AR_FALLBACK_LOG", "0") != "1":
            return
        capturing = torch.cuda.is_current_stream_capturing()
        key = (
            self.rank,
            tuple(inp.shape),
            str(inp.dtype),
            inp.is_contiguous(),
            capturing,
            reason,
        )
        if key in self._fallback_seen:
            return
        self._fallback_seen.add(key)
        logger.info(
            "S39B1 CUSTOM_AR refusal rank=%d shape=%s dtype=%s contig=%s "
            "capturing=%s size=%dB reason=%s",
            self.rank,
            tuple(inp.shape),
            inp.dtype,
            inp.is_contiguous(),
            capturing,
            inp.numel() * inp.element_size(),
            reason,
        )

    def should_custom_ar(self, inp: torch.Tensor):
        if self.disabled or self.world_size > 8:
            return False
        if inp.dtype not in (torch.float32, torch.float16, torch.bfloat16):
            self._log_refusal(inp, "dtype")
            return False
        inp_size = inp.numel() * inp.element_size()
        # custom allreduce requires input byte size to be multiples of 16
        if inp_size % 16 != 0:
            self._log_refusal(inp, "align16")
            return False
        if not is_weak_contiguous(inp):
            self._log_refusal(inp, "noncontig")
            return False
        # gfx906 is opt-in only (RocmPlatform.use_custom_allreduce), so when
        # this gate is reachable at all VLLM_DCU_CUSTOM_AR=1 is set -- it must
        # sit *above* the world_size==2 / fully_connected early return below,
        # which would otherwise let bf16 through on the same broken kernel.
        # The gfx906 _C build has no bf16 allreduce instantiation: the C++
        # dispatch throws "custom allreduce only supports float32, float16
        # and bfloat16" for it (Z100 e2e 2026-10-21). The DFlash draft tower
        # is bf16, so those tensors keep RCCL; fp16/fp32 use CUSTOM.
        if dcu_custom_ar_enabled() and inp.dtype == torch.bfloat16:
            logger.warning_once(
                "VLLM_DCU_CUSTOM_AR=1: bf16 all-reduce keeps RCCL (gfx906 "
                "custom-AR build has no bf16 kernel); fp16/fp32 use CUSTOM."
            )
            return False
        # for 4 or more non NVLink-capable GPUs, custom allreduce provides
        # little performance improvement over NCCL.
        if self.world_size == 2 or self.fully_connected:
            if self.batch_invariant:
                return True
            # S113 WP-3.3: on the DCU build this branch used to return True
            # for any algorithm. Only the push kernels (oneshot/1stage) read
            # the activation directly; every pull algorithm goes through the
            # registered buffer, and the packaging that used to stage into it
            # was deleted in S33 WP2 while this early return kept selecting
            # it. Refuse (-> RCCL) unless the algorithm is one we can serve.
            if dcu_custom_ar_enabled() and _dcu_custom_ar_algo() not in (
                "oneshot",
                "1stage",
            ):
                logger.warning_once(
                    "VLLM_DCU_CUSTOM_AR=1 needs VLLM_CUSTOM_ALLREDUCE_ALGO="
                    "oneshot (or 1stage) for a %d-rank group; keeping the "
                    "RCCL all-reduce.",
                    self.world_size,
                )
                return False
            # S101 (2026-11-17): push 模式下内核可用区间是注册区按 rank 均分
            # (csrc/custom_all_reduce.hip: chunk_bytes = reg_buffer_sz /
            # world_size)，只按 max_size 过门会把 (max_size/world_size,
            # max_size] 的 payload 送进 TORCH_CHECK(input_size <= chunk_bytes)
            # 直接 abort：TP=2 上一条带 ~800 视觉 token 的请求即在
            # all_reduce hip:279 处崩掉整个引擎。超限的一律回 RCCL。
            limit = self.max_size
            if _dcu_custom_ar_algo() in ("oneshot", "1stage"):
                limit = self.max_size // max(1, self.world_size)
            return inp_size <= limit
        if dcu_custom_ar_enabled():
            # WP2 opt-in for PCIe-only multi-rank groups. Without a forced
            # algorithm the C++ dispatch launches nothing for this topology,
            # which would return garbage instead of a reduction, and world
            # sizes outside (2, 4, 6, 8) throw in the C++ dispatch.
            if self.world_size not in (2, 4, 6, 8):
                logger.warning_once(
                    "VLLM_DCU_CUSTOM_AR=1 does not support a %d-rank "
                    "PCIe-only group (the custom kernels only cover 2/4/6/8 "
                    "GPUs); keeping the RCCL all-reduce.",
                    self.world_size,
                )
                return False
            algo = _dcu_custom_ar_algo()
            # S33 WP2: the DCU push kernel covers oneshot/1stage only; the
            # pull kernels have no staging copy on this path any more.
            if algo not in ("oneshot", "1stage"):
                logger.warning_once(
                    "VLLM_DCU_CUSTOM_AR=1 needs VLLM_CUSTOM_ALLREDUCE_ALGO="
                    "oneshot on a PCIe-only multi-rank group; keeping the "
                    "RCCL all-reduce."
                )
                return False
            # S33 WP2 size gate: only decode-size payloads (<= 64 KiB) take
            # the custom kernel; larger payloads (prefill) stay on RCCL so
            # prefill TTFT keeps its baseline behavior (construction
            # z100-s33-fp8-scope-construction.md WP2). S34 WP2: the gate is
            # env-tunable (default 64 KiB = unchanged behavior) so concurrent
            # MTP verify payloads (4 seqs x 3 tok = 120 KiB) can stay on the
            # push path; kernel-side region chunk is 2 MiB.
            if inp_size > envs.VLLM_DCU_CUSTOM_AR_MAX_KIB * 1024:
                self._log_refusal(inp, "max_kib_gate")
                return False
            return inp_size < self.max_size
        return False

    def all_reduce(
        self, inp: torch.Tensor, *, out: torch.Tensor = None, registered: bool = False
    ):
        """Performs an out-of-place all reduce.

        If registered is True, this assumes inp's pointer is already
        IPC-registered. Otherwise, inp is first copied into a pre-registered
        buffer.
        """
        if out is None:
            out = torch.empty_like(inp)
        chunk_numel = self.max_size // inp.element_size()
        if inp.numel() <= chunk_numel:
            self._all_reduce_chunk(inp, out, registered)
            return out
        # Storage-order views: the gate only admits one contiguous block.
        flat_inp = inp.as_strided((inp.numel(),), (1,), inp.storage_offset())
        flat_out = out.as_strided((out.numel(),), (1,), out.storage_offset())
        for start in range(0, flat_inp.numel(), chunk_numel):
            end = start + chunk_numel
            self._all_reduce_chunk(flat_inp[start:end], flat_out[start:end], registered)
        return out

    def _all_reduce_chunk(
        self, inp: torch.Tensor, out: torch.Tensor, registered: bool
    ) -> None:
        if registered:
            ops.all_reduce(self._ptr, inp, out, 0, 0)
        else:
            ops.all_reduce(
                self._ptr, inp, out, self.buffer_ptrs[self.rank], self.max_size
            )

    def custom_all_reduce(self, input: torch.Tensor) -> torch.Tensor | None:
        """The main allreduce API that provides support for cuda graph."""
        # When custom allreduce is disabled, this will be None.
        # (S39 B1: refusals are logged inside should_custom_ar.)
        if self.disabled or not self.should_custom_ar(input):
            return None
        if self._IS_CAPTURING:
            if torch.cuda.is_current_stream_capturing():
                return self.all_reduce(input, registered=self._capture_registered)
            else:
                # If warm up, mimic the allocation pattern since custom
                # allreduce is out-of-place.
                return torch.empty_like(input)
        else:
            # Note: outside of cuda graph context, custom allreduce incurs a
            # cost of cudaMemcpy, which should be small (<=1% of overall
            # latency) compared to the performance gain of using custom kernels
            return self.all_reduce(input, registered=False)

    def custom_all_reduce_fused(
        self,
        inp: torch.Tensor,
        residual: torch.Tensor,
        norm_weight: torch.Tensor,
        eps: float = 1e-6,
    ) -> tuple[torch.Tensor, torch.Tensor] | None:
        """S37 W4 / S38 A1: push-AR with a fused add-rmsnorm epilogue.

        Returns ``(out, residual)`` with ``residual`` updated in place
        (s = AR(inp) + residual; out = s * rrms * (1 + norm_weight) -- the
        Gemma RMSNorm convention of the Qwen3Next/Qwen3.5 decoder norms, so
        ``norm_weight`` is the RAW weight parameter), or None when the fused
        path is unavailable -- the caller then falls back to the plain AR +
        separate norm kernel.  The gates here are trace-stable (env + static
        shape only); the capture/warmup dance mirrors
        :meth:`custom_all_reduce`.  The kernel keeps the AR reduction order
        bit-identical and re-rounds the fp32 sum to fp16 at the same point
        as the unfused path; only the sum-of-squares tree order is new
        (governed by the logprob board, not torch.equal).
        """
        if self.disabled or not envs.VLLM_DCU_CUSTOM_AR_FUSION:
            return None
        if not self.should_custom_ar(inp):
            return None
        if inp.dim() != 2 or inp.dtype not in (torch.float16, torch.float32):
            return None
        hidden, rows = inp.size(1), inp.size(0)
        # one 1024-thread block per hidden row, 8 elements per packed unit
        if hidden % 16 != 0 or hidden // 8 > 1024:
            return None
        if not 1 <= rows <= 36:
            return None
        out = torch.empty_like(inp)
        if self._IS_CAPTURING:
            if torch.cuda.is_current_stream_capturing():
                ops.all_reduce_fused(
                    self._ptr, inp, out, residual, norm_weight, hidden, eps,
                    self.buffer_ptrs[self.rank], self.max_size)
                return out, residual
            # Capture warmup: outputs are discarded; mimic the allocation
            # pattern and skip the device work (same as custom_all_reduce).
            return out, residual
        return self.all_reduce_fused(inp, out, residual, norm_weight, hidden,
                                     eps)

    def all_reduce_fused(
        self,
        inp: torch.Tensor,
        out: torch.Tensor,
        residual: torch.Tensor,
        norm_weight: torch.Tensor,
        hidden: int,
        eps: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        ops.all_reduce_fused(self._ptr, inp, out, residual, norm_weight,
                             hidden, eps, self.buffer_ptrs[self.rank],
                             self.max_size)
        return out, residual

    def should_custom_all_gather(self, inp: torch.Tensor) -> bool:
        if self.disabled or not current_platform.is_cuda():
            return False
        if self.world_size == 16 and not self.mnnvl_only:
            return False
        inp_size = inp.nbytes
        if inp.dtype not in (
            torch.float32,
            torch.float16,
            torch.bfloat16,
        ):
            return False
        max_size = (
            self.max_mnnvl_all_gather_size
            if self.mnnvl_multicast_ptr
            else self.max_all_gather_size
        )
        return (
            0 < inp_size <= max_size
            and inp_size % 16 == 0
            and is_weak_contiguous(inp)
            and (self.fully_connected or bool(self.mnnvl_multicast_ptr))
        )

    def custom_all_gather(self, inp: torch.Tensor) -> torch.Tensor | None:
        if not self.should_custom_all_gather(inp):
            return None
        out_shape = (inp.shape[0] * self.world_size,) + inp.shape[1:]
        if self.mnnvl_multicast_ptr:
            logger.info_once(
                "Using the MNNVL Lamport all-gather kernel.",
                scope="global",
            )
            out = torch.empty(out_shape, dtype=inp.dtype, device=inp.device)
            ops.mnnvl_lamport_all_gather(
                self._ptr,
                inp,
                out,
                self.mnnvl_lamport_ag_local_ptr,
                self.mnnvl_lamport_ag_multicast_ptr,
                self.mnnvl_lamport_ag_epoch_ptr,
                self.mnnvl_buffer_size,
            )
        else:
            out = torch.empty(out_shape, dtype=inp.dtype, device=inp.device)
            ops.custom_all_gather(
                self._ptr,
                inp,
                out,
                self.buffer_ptrs[self.rank],
                self.max_all_gather_size,
            )
        return out

    def _select_reduce_scatter_backend(
        self, inp: torch.Tensor
    ) -> _ReduceScatterBackend | None:
        if self.disabled or not current_platform.is_cuda():
            return None
        # The size gates below would switch backends per batch.
        if self.batch_invariant:
            return None
        if self.world_size == 16 and not self.mnnvl_only:
            return None
        inp_size = inp.nbytes
        if inp.dtype not in (torch.float32, torch.float16, torch.bfloat16):
            return None
        if inp.shape[0] % self.world_size != 0:
            return None
        output_size = inp_size // self.world_size
        if inp_size <= 0 or output_size % 16 != 0 or not is_weak_contiguous(inp):
            return None

        if self.mnnvl_multicast_ptr:
            if inp_size <= self.max_mnnvl_reduce_scatter_size:
                return "mnnvl_lamport"
            if (
                (
                    self.mnnvl_multimem_rs_multicast_ptr
                    or (
                        self.mnnvl_multimem_rs_supported
                        and not self.mnnvl_multimem_rs_initialized
                    )
                )
                and not envs.VLLM_BATCH_INVARIANT
                and inp_size <= self.max_mnnvl_multimem_reduce_scatter_size
            ):
                return "mnnvl_multimem"
            return None

        if self.fully_connected and inp_size <= self.max_reduce_scatter_size:
            return "legacy"
        return None

    def should_custom_reduce_scatter(self, inp: torch.Tensor) -> bool:
        return self._select_reduce_scatter_backend(inp) is not None

    def should_mnnvl_multimem_reduce_scatter(self, inp: torch.Tensor) -> bool:
        return self._select_reduce_scatter_backend(inp) == "mnnvl_multimem"

    def custom_reduce_scatter(self, inp: torch.Tensor) -> torch.Tensor | None:
        backend = self._select_reduce_scatter_backend(inp)
        if backend is None:
            return None
        if backend == "mnnvl_multimem" and not self.mnnvl_multimem_rs_multicast_ptr:
            if self._IS_CAPTURING:
                return None
            self._init_mnnvl_multimem_reduce_scatter_buffer()
            if not self.mnnvl_multimem_rs_multicast_ptr:
                return None

        out_shape = (inp.shape[0] // self.world_size,) + inp.shape[1:]
        out = torch.empty(out_shape, dtype=inp.dtype, device=inp.device)
        if backend == "mnnvl_multimem":
            logger.info_once(
                "Using the low-SM MNNVL multimem reduce-scatter kernel.",
                scope="global",
            )
            ops.mnnvl_multimem_reduce_scatter(
                self._ptr,
                inp,
                out,
                self.mnnvl_multimem_rs_local_ptr,
                self.mnnvl_multimem_rs_multicast_ptr,
                self.mnnvl_multimem_rs_buffer_size,
                self._MNNVL_MULTIMEM_REDUCE_SCATTER_BLOCKS,
            )
        elif backend == "mnnvl_lamport":
            logger.info_once(
                "Using the MNNVL Lamport reduce-scatter kernel.",
                scope="global",
            )
            ops.mnnvl_lamport_reduce_scatter(
                self._ptr,
                inp,
                out,
                self.mnnvl_lamport_rs_local_ptr,
                self.mnnvl_lamport_rs_epoch_ptr,
                self.mnnvl_buffer_size,
            )
        else:
            ops.custom_reduce_scatter(
                self._ptr,
                inp,
                out,
                self.buffer_ptrs[self.rank],
                self.max_reduce_scatter_size,
            )
        return out

    def close(self):
        if not self.disabled and self._ptr:
            if ops is not None:
                ops.dispose(self._ptr)
            self._ptr = 0
            self.free_shared_buffer(self.meta_ptrs, rank=self.rank)
            self.free_shared_buffer(self.buffer_ptrs, rank=self.rank)
            self.mnnvl_peer_buffers = None
            self.mnnvl_handle = None
            self.mnnvl_buffer = None
            self.mnnvl_lamport_epochs = None
            self.mnnvl_multimem_rs_handle = None
            self.mnnvl_multimem_rs_buffer = None

    def __del__(self):
        self.close()

    @staticmethod
    def create_shared_buffer(
        size_in_bytes: int,
        group: ProcessGroup | None = None,
        uncached: bool | None = False,
    ) -> list[int]:
        pointer, handle = ops.allocate_shared_buffer_and_handle(size_in_bytes)

        world_size = dist.get_world_size(group=group)
        rank = dist.get_rank(group=group)
        handles = [None] * world_size
        dist.all_gather_object(handles, handle, group=group)

        pointers: list[int] = []
        for i, h in enumerate(handles):
            if i == rank:
                pointers.append(pointer)  # type: ignore
            else:
                pointers.append(ops.open_mem_handle(h))
        return pointers

    @staticmethod
    def free_shared_buffer(
        pointers: list[int],
        group: ProcessGroup | None = None,
        rank: int | None = None,
    ) -> None:
        if rank is None:
            rank = dist.get_rank(group=group)
        if ops is not None:
            ops.free_shared_buffer(pointers[rank])
