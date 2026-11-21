# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""W8A8 INT8 scaled-MM kernel for gfx906 (Z100) using `v_dot4_i32_i8`.

The device code lives in ``csrc/rocm/w8a8_sdot4.cu`` and is registered as
``torch.ops._rocm_C.w8a8_sdot4_gemv`` / ``..._gemm``.  It was ported from
the author's earlier out-of-tree ``int8_sdot4`` project (Apache-2.0); see the
provenance note in the .cu file.

Design notes:

* Weights stay ``[N, K]`` int8 exactly as loaded -- not transposed, not
  dequantized.  That differs from ``TritonInt8ScaledMMLinearKernel`` (which
  transposes to ``[K, N]``) and keeps the resident weight footprint identical
  to the checkpoint.
* M <= ``_GEMV_MAX_M`` (decode) takes the GEMV path; larger M takes the tiled
  GEMM path.  Both accumulate in int32 and apply ``x_s``/``w_s`` only in the
  epilogue, in the same order as ``triton_scaled_mm``.
* Scale forms: weight scales per-channel ``[N]`` or per-tensor ``[1]``; input
  scales dynamic per-token ``[M]`` or static per-tensor ``[1]``.  A 1-element
  scale is applied with stride 0 inside the kernel -- the same contract as the
  FP8 emulation kernel (``gfx906_fp8.py``).  Asymmetric activation
  quantization (zero point / azp adjustment) is not implemented here, so
  ``can_implement`` requires symmetric inputs.
* Rollback / A-B switch: ``VLLM_DCU_USE_INT8_SDOT4=1`` opts in.  The repo
  default stays off because enabling it changes greedy tokens numerically
  (S11l/S11m); the production recipe sets ``=1`` explicitly.  The shared master
  switch ``VLLM_DCU_USE_GFX906_EMU=1`` enables it together with the FP8 and
  dense-GEMV kernels, and an explicit per-kernel value wins over the master
  (see ``gfx906_common.py``).  When disabled, or when the shape/quantization
  form is not covered, the ROCm kernel table falls through to
  ``TritonInt8ScaledMMLinearKernel``.
* ``VLLM_DCU_SDOT4_INNER=triton`` is a *diagnostic* override (S11l): it keeps
  the opaque ``custom_op`` in the graph but runs ``triton_scaled_mm`` inside
  its body.  It exists only to separate "the opaque op changed the compiled
  graph" from "the sdot4 kernel math changed the numbers" when attributing
  greedy-token flips; it is not a deployment switch.

``torch.compile`` integration (S11k): the raw ``_rocm_C::w8a8_sdot4_*`` ops are
opaque to Dynamo, which -- at the call site -- pins the symbolic token
dimension with an ``Eq(dim, hint)`` guard and turns it into a constant
(``range_refined_to_singleton``).  vLLM marks that dimension dynamic, so guard
building then fails with ``ConstraintViolationError`` during the profile run.
``torch.library.custom_op`` gives Dynamo an explicit shape contract, so the op
stays an opaque in-graph extern call instead of leaking a specialization.  The
GEMV/GEMM choice also lives *inside* that opaque body: it is a Python-level
branch on the runtime M, and keeping it out of the traced region avoids baking
a symbolic ``M <= 8`` guard into the compiled graph.
"""

import contextlib
import os

import torch

# Register the ROCm extension before the import-time capability probes below:
# the `torch.ops._rocm_C` namespace is lazy, so otherwise the decisions baked in
# here (which custom ops to register, whether W8A16 is engaged) depend on
# whether some earlier import happened to touch the extension.  Same pattern as
# `vllm/platforms/rocm.py` and `gfx906_fp8.py`; a tree without the extension
# keeps the previous (op-missing) behaviour.
with contextlib.suppress(ImportError):
    import vllm._rocm_C  # noqa: F401

from vllm import _custom_ops as ops
from vllm import envs
from vllm.logger import init_logger
from vllm.model_executor.layers.quantization.compressed_tensors.triton_scaled_mm import (  # noqa: E501
    triton_scaled_mm,
)
from vllm.model_executor.layers.quantization.utils import replace_parameter
from vllm.model_executor.layers.quantization.utils.w8a8_utils import (
    convert_to_channelwise,
)
from vllm.platforms import current_platform
from vllm.platforms.rocm import on_gfx906

from .gfx906_common import gfx906_emu_enabled
from .ScaledMMLinearKernel import (
    Int8ScaledMMLinearKernel,
    Int8ScaledMMLinearLayerConfig,
)

logger = init_logger(__name__)


# M <= _GEMV_MAX_M goes to the GEMV kernel (must match kMsMax in the .cu).
# S18: the GEMV cost grows ~linearly with M while the tiled GEMM is M-flat, so
# speculative-decoding verify (M = 1 + num_spec_tokens) is better served by the
# GEMM path.  Default keeps the old policy; set VLLM_DCU_INT8_GEMV_MAX_M=1 to
# route every M >= 2 to the GEMM.
_GEMV_MAX_M = envs.VLLM_DCU_INT8_GEMV_MAX_M
# GEMV threads per block: tuned value from the source project (power of two).
_GEMV_THREADS = 64

# S105 WP-B3: whole-row activation decode arm.  The activation rows are staged
# in LDS once per CTA (MS*K int8 bytes) and each CTA owns `rows` output rows of
# W, so A stops being re-read from L2 for every output row (the plain GEMV's
# M=4 cost).  Off by default; the LDS gate is MS*K <= 56 KiB, which is what
# makes K=5120/M=4 fit three blocks per CU (S104's fp16 arm fit one).
_GEMV_WHOLEA = os.environ.get("VLLM_DCU_INT8_WHOLEA", "0").strip().lower() in (
    "1",
    "true",
    "on",
)
_GEMV_WHOLEA_NT = int(os.environ.get("VLLM_DCU_INT8_WHOLEA_NT", "256"))
_GEMV_WHOLEA_ROWS = int(os.environ.get("VLLM_DCU_INT8_WHOLEA_ROWS", "0"))
_GEMV_WHOLEA_MAX_KIB = int(os.environ.get("VLLM_DCU_INT8_WHOLEA_MAX_KIB", "56"))
_GEMV_WHOLEA_AVAILABLE = hasattr(torch.ops._rocm_C, "w8a8_sdot4_gemv_wholea")


def _wholea_ok(x_q: torch.Tensor, w: torch.Tensor) -> bool:
    """Shape/LDS gate of the S105 whole-row decode arm (opaque body only)."""
    if not (_GEMV_WHOLEA and _GEMV_WHOLEA_AVAILABLE):
        return False
    m, k = x_q.shape[0], x_q.shape[1]
    if m < 2 or m > _GEMV_MAX_M or k % 16 != 0:
        return False
    ms = 2 if m <= 2 else (4 if m <= 4 else 8)
    return ms * k <= _GEMV_WHOLEA_MAX_KIB * 1024


def ops_available() -> bool:
    return hasattr(torch.ops._rocm_C, "w8a8_sdot4_gemm") and hasattr(
        torch.ops._rocm_C, "w8a8_sdot4_gemv"
    )


# S110: W8A16-int8 decode arm.  When enabled (and the loaded extension carries
# the S110 op), the decode path keeps the *activation* in fp16 -- exactly the
# contract the production W8A16 route runs -- and only the weight stays int8,
# dequantized to fp16 inside the kernel and accumulated with `v_dot2_f32_f16`.
# The weight layout is unchanged ([N, K] int8 + per-channel `w_s`), so this is
# a storage-neutral datapath swap, not a new checkpoint format.  Off by
# default: enabling it changes the accumulation order (per-channel fold vs the
# fp8 block-128 fold), which is gated by the S110 numeric + acceptance gates.
_W8A16I = os.environ.get("VLLM_DCU_W8A16_INT8", "0").strip().lower() in (
    "1",
    "true",
    "on",
)
_W8A16I_NT = int(os.environ.get("VLLM_DCU_W8A16_INT8_NT", "512"))
_W8A16I_ROWS = int(os.environ.get("VLLM_DCU_W8A16_INT8_ROWS", "8"))
_W8A16I_AVAILABLE = hasattr(torch.ops._rocm_C, "w8a16_sdot4i_gemv_wholea")

_SDOT4_MM_OP = "vllm::w8a8_sdot4_mm"

# Diagnostic only (S11l): keep the opaque `custom_op` / compiled-graph shape but
# run `triton_scaled_mm` inside its body, so that "opaque(triton)" can be told
# apart from the baseline "bare triton" (`=0`, where the call is traced into the
# graph).  Not a product switch and not part of the int8 kernel selection; the
# default value keeps the sdot4 kernels.
_SDOT4_INNER = os.environ.get("VLLM_DCU_SDOT4_INNER", "sdot4").strip().lower()


def _register_sdot4_mm() -> None:
    """Expose the raw kernels as a ``torch.library.custom_op`` (once).

    Dynamo treats a raw ``TORCH_LIBRARY`` op as opaque *without* a shape
    contract: it emits an ``Eq(size, hint)`` guard for every symbolic argument
    dimension at the call site, which specializes the dynamically-marked token
    dimension and aborts compilation (see the module docstring).  Declaring the
    op through ``torch.library`` (schema + ``register_fake``) removes that
    specialization while keeping the kernel inside the compiled graph.
    """
    if hasattr(torch.ops.vllm, "w8a8_sdot4_mm"):
        return

    @torch.library.custom_op(_SDOT4_MM_OP, mutates_args=())
    def w8a8_sdot4_mm(
        x_q: torch.Tensor,
        w: torch.Tensor,
        x_s: torch.Tensor,
        w_s: torch.Tensor,
        bias: torch.Tensor | None,
        out_dtype: torch.dtype,
    ) -> torch.Tensor:
        # Runs eagerly: the branch is on the concrete runtime M, never traced.
        if _SDOT4_INNER == "triton":
            return triton_scaled_mm(
                x_q,
                w.t(),
                scale_a=x_s,
                scale_b=w_s,
                out_dtype=out_dtype,
                bias=bias,
            )
        if _wholea_ok(x_q, w):
            return torch.ops._rocm_C.w8a8_sdot4_gemv_wholea(
                x_q,
                w,
                x_s,
                w_s,
                bias,
                out_dtype,
                _GEMV_WHOLEA_NT,
                _GEMV_WHOLEA_ROWS,
            )
        if x_q.shape[0] <= _GEMV_MAX_M:
            return torch.ops._rocm_C.w8a8_sdot4_gemv(
                x_q, w, x_s, w_s, bias, out_dtype, _GEMV_THREADS
            )
        return torch.ops._rocm_C.w8a8_sdot4_gemm(x_q, w, x_s, w_s, bias, out_dtype, 0)

    @w8a8_sdot4_mm.register_fake
    def _(
        x_q: torch.Tensor,
        w: torch.Tensor,
        x_s: torch.Tensor,
        w_s: torch.Tensor,
        bias: torch.Tensor | None,
        out_dtype: torch.dtype,
    ) -> torch.Tensor:
        return x_q.new_empty((x_q.shape[0], w.shape[0]), dtype=out_dtype)


if ops_available():
    _register_sdot4_mm()


def _register_w8a16i_mm() -> None:
    """Opaque wrapper for the S110 W8A16-int8 decode op (see S11k).

    Same reason as ``w8a8_sdot4_mm``: a raw ``TORCH_LIBRARY`` op makes Dynamo
    pin the symbolic token dimension at the call site, which aborts vLLM's
    compile.  The runtime-M branch stays inside the body.
    """
    if hasattr(torch.ops.vllm, "w8a16_sdot4i_mm"):
        return

    @torch.library.custom_op("vllm::w8a16_sdot4i_mm", mutates_args=())
    def w8a16_sdot4i_mm(
        a16: torch.Tensor,
        w: torch.Tensor,
        w_s: torch.Tensor,
        bias: torch.Tensor | None,
        out_dtype: torch.dtype,
    ) -> torch.Tensor:
        if a16.shape[0] <= 8:
            return torch.ops._rocm_C.w8a16_sdot4i_gemv_wholea(
                a16, w, w_s, bias, out_dtype, _W8A16I_NT, _W8A16I_ROWS
            )
        # M > 8 (prefill) keeps the int8 tiled path; the caller never routes
        # prefill here, this is only a safety net.
        x_q, x_s, _ = ops.scaled_int8_quant(a16, None, None, symmetric=True)
        return torch.ops._rocm_C.w8a8_sdot4_gemm(
            x_q, w, x_s.reshape(-1), w_s, bias, out_dtype, 0
        )

    @w8a16_sdot4i_mm.register_fake
    def _(
        a16: torch.Tensor,
        w: torch.Tensor,
        w_s: torch.Tensor,
        bias: torch.Tensor | None,
        out_dtype: torch.dtype,
    ) -> torch.Tensor:
        return a16.new_empty((a16.shape[0], w.shape[0]), dtype=out_dtype)


if _W8A16I and _W8A16I_AVAILABLE:
    _register_w8a16i_mm()


def _register_sdot4_dispatch() -> None:
    """S112 WP-A: the one opaque entry the whole int8 kernel family sits behind.

    Before this, ``apply_weights`` carried the W8A16I choice as a Python-level
    ``M <= 8`` branch (S110) and ran ``scaled_int8_quant`` in the traced region.
    Both are host work on symbolic shapes: the branch pins an ``Eq`` guard on the
    token dimension, and the quantization shows up as separate graph nodes.
    Here the whole decision -- W8A16I / wholea / GEMV / GEMM and the activation
    quantization those kernels need -- runs inside one ``custom_op`` body on the
    concrete runtime M, so the compiled graph carries one opaque extern call
    with a shape contract (``register_fake``) and nothing else.

    Body rule: branch on concrete values only.  It must not read tensor data on
    the host and no symbolic shape may reach a Python comparison.
    """
    if hasattr(torch.ops.vllm, "sdot4_dispatch"):
        return

    @torch.library.custom_op("vllm::sdot4_dispatch", mutates_args=())
    def sdot4_dispatch(
        x: torch.Tensor,
        w: torch.Tensor,
        w_s: torch.Tensor,
        bias: torch.Tensor | None,
        out_dtype: torch.dtype,
        a_scale: torch.Tensor | None,
    ) -> torch.Tensor:
        m = x.shape[0]
        if _SDOT4_INNER == "triton":
            x_q, x_s, _ = ops.scaled_int8_quant(
                x.contiguous(), a_scale, None, symmetric=True
            )
            return triton_scaled_mm(
                x_q,
                w.t(),
                scale_a=x_s,
                scale_b=w_s,
                out_dtype=out_dtype,
                bias=bias,
            )
        if (
            _W8A16I
            and _W8A16I_AVAILABLE
            and m <= 8
            and x.shape[1] % 16 == 0
            and x.dtype in (torch.float16, torch.bfloat16, torch.float32)
        ):
            # S110 arm: fp16 activation, int8 weight dequantized in-kernel.
            return torch.ops._rocm_C.w8a16_sdot4i_gemv_wholea(
                x.to(torch.float16).contiguous(),
                w,
                w_s,
                bias,
                out_dtype,
                _W8A16I_NT,
                _W8A16I_ROWS,
            )
        x_q, x_s, _ = ops.scaled_int8_quant(
            x.contiguous(), a_scale, None, symmetric=True
        )
        x_s = x_s.reshape(-1)
        if _wholea_ok(x_q, w):
            return torch.ops._rocm_C.w8a8_sdot4_gemv_wholea(
                x_q,
                w,
                x_s,
                w_s,
                bias,
                out_dtype,
                _GEMV_WHOLEA_NT,
                _GEMV_WHOLEA_ROWS,
            )
        if m <= _GEMV_MAX_M:
            return torch.ops._rocm_C.w8a8_sdot4_gemv(
                x_q, w, x_s, w_s, bias, out_dtype, _GEMV_THREADS
            )
        return torch.ops._rocm_C.w8a8_sdot4_gemm(x_q, w, x_s, w_s, bias, out_dtype, 0)

    @sdot4_dispatch.register_fake
    def _(
        x: torch.Tensor,
        w: torch.Tensor,
        w_s: torch.Tensor,
        bias: torch.Tensor | None,
        out_dtype: torch.dtype,
        a_scale: torch.Tensor | None,
    ) -> torch.Tensor:
        return x.new_empty((x.shape[0], w.shape[0]), dtype=out_dtype)


if ops_available():
    _register_sdot4_dispatch()


class Gfx906Sdot4Int8ScaledMMLinearKernel(Int8ScaledMMLinearKernel):
    @classmethod
    def is_supported(
        cls, compute_capability: int | None = None
    ) -> tuple[bool, str | None]:
        if not current_platform.is_rocm():
            return False, "requires ROCm."
        if not on_gfx906():
            return False, "requires gfx906 (V_DOT4_I32_I8)."
        if not gfx906_emu_enabled("VLLM_DCU_USE_INT8_SDOT4"):
            return False, (
                "disabled by VLLM_DCU_USE_INT8_SDOT4=0 (or unset while "
                "VLLM_DCU_USE_GFX906_EMU=0)."
            )
        if not ops_available():
            return False, "torch.ops._rocm_C.w8a8_sdot4_* is not registered."
        if not hasattr(torch.ops.vllm, "w8a8_sdot4_mm"):
            return False, "torch.ops.vllm.w8a8_sdot4_mm is not registered."
        return True, None

    @classmethod
    def can_implement(cls, c: Int8ScaledMMLinearLayerConfig) -> tuple[bool, str | None]:
        # Scale contract of the kernel (csrc/rocm/w8a8_sdot4.cu):
        #   * x_s: M elements (dynamic per-token) or 1 (static per-tensor);
        #   * w_s: N elements (per-channel) or 1 (per-tensor).
        # Asymmetric activation quantization needs an azp correction term that
        # this kernel does not implement, so symmetric input is required.
        if not c.input_symmetric:
            return False, "supports symmetric input quantization only."
        return True, None

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        w_q_name, w_s_name, i_s_name, i_zp_name, azp_adj_name = self.layer_param_names

        # Keep the native [N, K] layout; only make it contiguous.
        w = getattr(layer, w_q_name)
        if not w.is_contiguous():
            w = w.contiguous()
            replace_parameter(
                layer, w_q_name, torch.nn.Parameter(w, requires_grad=False)
            )

        # Weight scale: per-channel [N] (fused modules with a per-tensor scale
        # are widened to per-channel, exactly like the Triton kernel) or a
        # single per-tensor value, which the kernel applies with stride 0.
        w_s = getattr(layer, w_s_name)
        logical_widths = getattr(layer, "logical_widths", None)
        if (
            logical_widths is not None
            and len(logical_widths) > 1
            and not self.config.is_channelwise
        ):
            w_s = convert_to_channelwise(w_s, logical_widths)
        w_s = w_s.reshape(-1).to(torch.float32).contiguous()
        if w_s.numel() not in (1, w.shape[0]):
            raise RuntimeError(
                f"Gfx906Sdot4Int8ScaledMMLinearKernel: weight_scale has "
                f"{w_s.numel()} elements but N={w.shape[0]} (the kernel "
                f"accepts per-channel [N] or per-tensor [1])"
            )
        replace_parameter(layer, w_s_name, torch.nn.Parameter(w_s, requires_grad=False))

        # Input scale: static per-tensor scales are kept (the kernel applies a
        # 1-element scale with stride 0); dynamic quantization computes x_s per
        # token in apply_weights.  Asymmetric quantization (input zero point /
        # azp adjustment) is not implemented by this kernel, so those are
        # dropped -- can_implement() already requires symmetric inputs.
        i_s = getattr(layer, i_s_name, None)
        if self.config.is_static_input_scheme and i_s is not None:
            i_s = i_s.reshape(-1).to(torch.float32).contiguous()
            if i_s.numel() != 1:
                raise RuntimeError(
                    f"Gfx906Sdot4Int8ScaledMMLinearKernel: static input_scale "
                    f"must be a scalar, got {i_s.numel()} elements"
                )
            replace_parameter(
                layer, i_s_name, torch.nn.Parameter(i_s, requires_grad=False)
            )
        else:
            setattr(layer, i_s_name, None)
        setattr(layer, i_zp_name, None)
        setattr(layer, azp_adj_name, None)

    def _triton_fallback(
        self,
        x_q: torch.Tensor,
        x_s: torch.Tensor,
        w: torch.Tensor,
        w_s: torch.Tensor,
        bias: torch.Tensor | None,
        out_dtype: torch.dtype,
    ) -> torch.Tensor:
        # Triton wants [K, N]; `.t()` is a view, so this costs nothing.
        return triton_scaled_mm(
            x_q, w.t(), scale_a=x_s, scale_b=w_s, out_dtype=out_dtype, bias=bias
        )

    def apply_weights(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        w, w_s, i_s, _i_zp, _azp = self._get_layer_params(layer)
        x_2d = x.reshape(-1, x.shape[-1])
        out_shape = (*x.shape[:-1], w.shape[0])

        # Static per-tensor input scale (kept by process_weights_after_loading)
        # or dynamic per-token quantization.  `ops.scaled_int8_quant` handles
        # both: with a scale it is static, without it computes the per-token
        # scale.
        static_input = (
            self.config.is_static_input_scheme and i_s is not None and i_s.numel() == 1
        )
        a_scale = i_s if static_input else None

        k = w.shape[1]
        supported = (
            w.dtype == torch.int8
            and w_s.dtype == torch.float32
            and w_s.numel() in (1, w.shape[0])
            and k == x_2d.shape[1]
            and k % 4 == 0
            and x_2d.dtype in (torch.float16, torch.bfloat16, torch.float32)
            and x_2d.shape[0] >= 1
        )
        if not supported:
            x_q, x_s, _ = ops.scaled_int8_quant(
                x_2d.contiguous(), a_scale, None, symmetric=True
            )
            return self._triton_fallback(
                x_q, x_s.reshape(-1), w, w_s, bias, x.dtype
            ).view(out_shape)

        if not ops_available():
            x_q, x_s, _ = ops.scaled_int8_quant(
                x_2d.contiguous(), a_scale, None, symmetric=True
            )
            return self._triton_fallback(
                x_q, x_s.reshape(-1), w, w_s, bias, x.dtype
            ).view(out_shape)

        # One opaque call (S112 WP-A): the W8A16I / wholea / GEMV / GEMM
        # choice and the activation quantization run inside the custom op on
        # the concrete runtime M, so the traced graph carries no Python-level
        # branch (the S111f dead-code mode was a branch decided at import).
        out = torch.ops.vllm.sdot4_dispatch(x_2d, w, w_s, bias, x.dtype, a_scale)
        return out.view(out_shape)


# S113 WP-5.3: the dispatch above silently falls back to the W8A8 numeric face
# when the loaded `_rocm_C` does not export the W8A16I GEMV (that is the case
# for every .so built before S110: `.s104/arms/build_mnfix` included). Say so
# once instead of letting an A/B run believe it measured W8A16I. The hard error
# is S112's decision (its candidate ships the kernel), not this knife's.
if _W8A16I and not _W8A16I_AVAILABLE:
    logger.warning_once(
        "VLLM_DCU_W8A16_INT8=1 but the loaded _rocm_C has no "
        "w8a16_sdot4i_gemv_wholea: the int8 decode path stays on the W8A8 "
        "numeric face (activation quantization enabled)."
    )
