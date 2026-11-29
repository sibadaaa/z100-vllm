# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Numeric guards for the gfx906 FP8 emulation kernel (csrc/rocm/fp8_emu_gemm.cu).

gfx906 has no fp8 hardware, so the kernel widens fp8 to fp16 through a
256-entry LDS table and accumulates with `v_dot2_f32_f16` in fp32.  These tests
pin the two properties that make that emulation valid:

1. the host-side LUT is lossless for every finite e4m3fn / e5m2 code (so the
   kernel adds no conversion error of its own), and
2. the kernel matches an fp32 reference computed from the *same* fp8 operands
   -- i.e. the only remaining error is the fp32 accumulation order (fp32
   output) or the final cast (fp16 output).

They are skipped everywhere except DTK + gfx906, where the kernel is selected.
"""

import pytest
import torch

from vllm.platforms import current_platform


def _gfx906_stack() -> bool:
    """gfx906 on any ROCm stack (DTK or the self-built ROCm 10.1 stack).

    The fork's gfx906 kernels are compiled for both stacks; the DTK-only gate
    that predated the ROCm 10.1 adaptation silently skipped this coverage.
    """
    if not torch.cuda.is_available() or not current_platform.is_rocm():
        return False
    from vllm.platforms.rocm import on_gfx906

    return on_gfx906()


pytestmark = pytest.mark.skipif(
    not _gfx906_stack(),
    reason="gfx906 only: the FP8 emulation kernel targets gfx906",
)


@pytest.fixture(scope="module")
def fp8_ops():
    import vllm  # noqa: F401  (loads the extensions)
    from vllm.model_executor.kernels.linear.scaled_mm.gfx906_fp8 import (
        _device_lut,
        fp8_to_fp16_lut,
        ops_available,
    )

    if not ops_available():
        pytest.skip("torch.ops._rocm_C.fp8_emu_* is not registered")

    def lut(dtype):
        fp8_to_fp16_lut.cache_clear()
        return _device_lut(dtype, torch.device("cuda"))

    return lut


@pytest.fixture(scope="module")
def w8a16_ops(fp8_ops):
    """``fp8_ops`` plus a skip when the W8A16/dequant ops are not in the build.

    The rollback/baseline `.so` (docs/result/z100-w8a16-fp16-prefill-result.md
    §2/§5) has neither op, so this file must skip -- not error -- against it,
    otherwise it cannot serve as the A/B gate it is meant to be.
    """
    if not hasattr(torch.ops._rocm_C, "fp8_emu_gemm_block_w8a16"):
        pytest.skip("W8A16 entry point not built (baseline/rollback .so)")
    if not hasattr(torch.ops._rocm_C, "fp8_dequant_to_fp16_out"):
        pytest.skip("fp8_dequant_to_fp16_out not built (baseline/rollback .so)")
    return fp8_ops


def _quantize(x, fp8_dtype, per_token):
    finfo = torch.finfo(fp8_dtype)
    dim = -1 if per_token else None
    amax = x.abs().amax(dim=dim, keepdim=per_token).clamp_min(1e-12)
    scale = (amax / finfo.max).to(torch.float32)
    q = (x / scale).clamp(finfo.min, finfo.max).to(fp8_dtype)
    return q, scale.reshape(-1)


def _reference(a_q, a_s, w_q, w_s):
    a = a_q.to(torch.float32) * a_s.reshape(-1, 1)
    w = w_q.to(torch.float32) * w_s.reshape(-1, 1)
    return a @ w.t()


@pytest.mark.parametrize(
    "fp8_dtype", [torch.float8_e4m3fn, torch.float8_e5m2], ids=["e4m3", "e5m2"]
)
def test_lut_is_lossless_for_every_code(fp8_ops, fp8_dtype):
    """Every finite code must round-trip exactly through the fp16 LUT."""
    lut = fp8_ops(fp8_dtype).cpu()
    codes = torch.arange(256, dtype=torch.int32).to(torch.uint8).view(fp8_dtype)
    decoded = codes.to(torch.float32)  # torch's own decode, on CPU
    got = lut.to(torch.float32)
    finite = torch.isfinite(decoded)
    assert torch.equal(got[finite], decoded[finite]), "LUT is not lossless"
    # e5m2 has infinities, e4m3 does not; NaN/inf codes must map alike.
    assert torch.equal(torch.isnan(got), torch.isnan(decoded))
    assert torch.equal(torch.isinf(got), torch.isinf(decoded))
    assert torch.equal(
        torch.copysign(torch.ones_like(got), got)[torch.isinf(got)],
        torch.copysign(torch.ones_like(got), decoded)[torch.isinf(decoded)],
    )


@pytest.mark.parametrize("out_dtype", [torch.float32, torch.float16])
@pytest.mark.parametrize("per_token", [True, False], ids=["per_token", "per_tensor"])
def test_gemv_matches_fp32_reference(fp8_ops, out_dtype, per_token):
    """M <= 8 decode path: only the accumulation order may differ."""
    torch.manual_seed(0)
    fp8_dtype = torch.float8_e4m3fn
    m, n, k = 4, 512, 1024
    a = torch.randn(m, k, device="cuda") * 0.5
    w = torch.randn(n, k, device="cuda") * 0.02
    a_q, a_s = _quantize(a, fp8_dtype, per_token)
    w_q, w_s = _quantize(w, fp8_dtype, per_token=False)
    ref = _reference(a_q, a_s, w_q, w_s)

    out = torch.ops._rocm_C.fp8_emu_gemv(
        a_q, w_q, a_s, w_s, fp8_ops(fp8_dtype), None, out_dtype, 64
    )
    tol = 1e-5 if out_dtype == torch.float32 else 1e-3
    err = (out.to(torch.float32) - ref).abs().max().item() / ref.abs().max().item()
    assert err < tol, f"max|err|/max|ref| = {err}"


@pytest.mark.parametrize("m", [16, 64, 129])
def test_gemm_matches_fp32_reference(fp8_ops, m):
    """M > 8 prefill path (BM/BN tiled, K-chunked double buffering)."""
    torch.manual_seed(0)
    fp8_dtype = torch.float8_e4m3fn
    n, k = 256, 512
    a = torch.randn(m, k, device="cuda") * 0.5
    w = torch.randn(n, k, device="cuda") * 0.02
    a_q, a_s = _quantize(a, fp8_dtype, per_token=True)
    w_q, w_s = _quantize(w, fp8_dtype, per_token=False)
    ref = _reference(a_q, a_s, w_q, w_s)

    lut = fp8_ops(fp8_dtype)
    for cfg in (0, 1, 2):
        out = torch.ops._rocm_C.fp8_emu_gemm(
            a_q, w_q, a_s, w_s, lut, None, torch.float32, cfg
        )
        err = (
            (out - ref).abs().max().item() / ref.abs().max().item()
        )
        assert err < 1e-5, f"cfg={cfg} max|err|/max|ref| = {err}"


def test_gemm_handles_odd_shapes(fp8_ops):
    """Non-multiple-of-tile M/N must not read or write out of bounds."""
    torch.manual_seed(0)
    fp8_dtype = torch.float8_e4m3fn
    m, n, k = 10, 100, 68  # K % 4 == 0 but K % 32 != 0, N < BN, M < BM
    a = torch.randn(m, k, device="cuda") * 0.5
    w = torch.randn(n, k, device="cuda") * 0.02
    a_q, a_s = _quantize(a, fp8_dtype, per_token=True)
    w_q, w_s = _quantize(w, fp8_dtype, per_token=False)
    ref = _reference(a_q, a_s, w_q, w_s)
    out = torch.ops._rocm_C.fp8_emu_gemm(
        a_q, w_q, a_s, w_s, fp8_ops(fp8_dtype), None, torch.float32, 0
    )
    err = (out - ref).abs().max().item() / ref.abs().max().item()
    assert err < 1e-5


def test_scalar_scale_and_bias(fp8_ops):
    """Per-tensor scales and a bias must follow the (acc*sa)*sb + bias order."""
    torch.manual_seed(0)
    fp8_dtype = torch.float8_e4m3fn
    m, n, k = 3, 128, 256
    a = torch.randn(m, k, device="cuda") * 0.5
    w = torch.randn(n, k, device="cuda") * 0.02
    bias = torch.randn(n, device="cuda", dtype=torch.float16) * 0.1
    a_q, a_s = _quantize(a, fp8_dtype, per_token=False)
    w_q, w_s = _quantize(w, fp8_dtype, per_token=False)
    ref = _reference(a_q, a_s, w_q, w_s) + bias.to(torch.float32)

    out = torch.ops._rocm_C.fp8_emu_gemv(
        a_q, w_q, a_s, w_s, fp8_ops(fp8_dtype), bias, torch.float16, 64
    )
    err = (out.to(torch.float32) - ref).abs().max().item() / ref.abs().max().item()
    assert err < 1e-3


def test_kernel_gating_follows_env(monkeypatch):
    """The kernel must refuse the target unless explicitly enabled."""
    from vllm.model_executor.kernels.linear.scaled_mm.gfx906_fp8 import (
        Gfx906Fp8ScaledMMLinearKernel,
    )

    monkeypatch.setenv("VLLM_DCU_USE_FP8_EMU", "0")
    import vllm.envs as envs

    envs.__dict__.pop("VLLM_DCU_USE_FP8_EMU", None)
    ok, reason = Gfx906Fp8ScaledMMLinearKernel.is_supported()
    assert not ok and "VLLM_DCU_USE_FP8_EMU" in (reason or "")


def _fp8_config(weight_group_shape, activation_group_shape, input_dtype=torch.float16):
    from vllm.model_executor.kernels.linear.scaled_mm.ScaledMMLinearKernel import (
        FP8ScaledMMLinearLayerConfig as Cfg,
    )
    from vllm.model_executor.layers.quantization.utils.quant_utils import (
        QuantKey,
        ScaleDesc,
    )

    fp8 = torch.float8_e4m3fn
    return Cfg(
        weight_quant_key=QuantKey(
            fp8, ScaleDesc(torch.float32, True, weight_group_shape)
        ),
        activation_quant_key=QuantKey(
            fp8, ScaleDesc(torch.float32, False, activation_group_shape)
        ),
        weight_shape=(256, 512),
        input_dtype=input_dtype,
        out_dtype=torch.float16,
    )


def test_can_implement_accepts_per_tensor_and_per_channel():
    """The kernel's v1 support matrix: per-tensor/per-channel weight scales."""
    from vllm.model_executor.kernels.linear.scaled_mm.gfx906_fp8 import (
        Gfx906Fp8ScaledMMLinearKernel,
    )
    from vllm.model_executor.layers.quantization.utils.quant_utils import GroupShape

    ok, reason = Gfx906Fp8ScaledMMLinearKernel.can_implement(
        _fp8_config(GroupShape.PER_TENSOR, GroupShape.PER_TOKEN)
    )
    assert ok, reason
    ok, reason = Gfx906Fp8ScaledMMLinearKernel.can_implement(
        _fp8_config(GroupShape.PER_CHANNEL, GroupShape.PER_TENSOR)
    )
    assert ok, reason


def test_can_implement_rejects_block_scaled_config():
    """Block-scaled FP8 must keep its own kernel (a separate, later variant)."""
    from vllm.model_executor.kernels.linear.scaled_mm.gfx906_fp8 import (
        Gfx906Fp8ScaledMMLinearKernel,
    )
    from vllm.model_executor.layers.quantization.utils.quant_utils import GroupShape

    ok, reason = Gfx906Fp8ScaledMMLinearKernel.can_implement(
        _fp8_config(GroupShape(128, 128), GroupShape.PER_TOKEN)
    )
    assert not ok and "per-tensor or per-channel" in (reason or "")


# ---------------------------------------------------------------------------
# block-scaled path (weight_scale_inv is [cdiv(N, 128), cdiv(K, 128)])
# ---------------------------------------------------------------------------

BLOCK_N = BLOCK_K = 128


def _quantize_block(x, fp8_dtype, rows_per_group, block_k=BLOCK_K):
    """Symmetric quantization over (rows_per_group, block_k) groups.

    Groups are laid out as ``[rows // rows_per_group, rows_per_group,
    K // block_k, block_k]``; returns ``(q, scale[rows // rows_per_group,
    K // block_k])``.  A weight uses ``rows_per_group = block_n``; a per-token
    activation uses ``rows_per_group = 1``.  Rows are zero-padded to the group
    multiple first (what a block quantizer does; zeros cannot change the amax),
    so ``N % block_n != 0`` is representable.
    """
    finfo = torch.finfo(fp8_dtype)
    rows, k = x.shape
    assert k % block_k == 0
    pad_rows = (-rows) % rows_per_group
    if pad_rows:
        x = torch.nn.functional.pad(x, (0, 0, 0, pad_rows))
    padded = rows + pad_rows
    g = x.reshape(padded // rows_per_group, rows_per_group, k // block_k, block_k)
    amax = g.abs().amax(dim=(1, 3), keepdim=True).clamp_min(1e-12)
    scale = (amax / finfo.max).to(torch.float32)
    q = (g / scale).clamp(finfo.min, finfo.max).to(fp8_dtype)
    return (
        q.reshape(padded, k)[:rows].contiguous(),
        scale.reshape(padded // rows_per_group, k // block_k),
    )


def _reference_block(a_q, a_s, w_q, w_s):
    m, k = a_q.shape
    n = w_q.shape[0]
    a = a_q.to(torch.float32) * a_s.repeat_interleave(BLOCK_K, dim=1)[:m]
    w_s_rep = w_s.repeat_interleave(BLOCK_N, dim=0)[:n]
    w = w_q.to(torch.float32) * w_s_rep.repeat_interleave(BLOCK_K, dim=1)[:, :k]
    return a @ w.t()



def _w_arm() -> str:
    """Which W-widen arm the loaded _rocm_C carries ("lut" or "alu").

    The build stamps `VLLM_GEMV_W_ARM=<arm>` into the object, so a test can pin
    the right contract instead of inferring the arm from timing or output.
    """
    import vllm._rocm_C  # noqa: F401

    path = vllm._rocm_C.__file__
    with open(path, "rb") as f:
        data = f.read()
    return "alu" if b"VLLM_GEMV_W_ARM=alu" in data else "lut"


def test_w_widen_arm_is_identifiable():
    """The loaded build must be classifiable as the LUT or the ALU arm.

    A .so built before S124 carries no marker and classifies as "lut", which is
    its actual behaviour (the LUT is the default), so this is a lower bound:
    the two arms must never be confused with each other.
    """
    assert _w_arm() in ("lut", "alu")


def test_w_alu_map_matches_the_host_table_bitwise(fp8_ops):
    """The e4m3fn ALU bit map must reproduce the 256-entry host table exactly.

    `fp8_to_f16_bits` (gfx906_emu_common.cuh) is what the ALU build widens W
    with; it has to equal the LUT the shipped build uses, code for code --
    `torch.equal` semantics, not "close".  Evaluated on the CPU from the same
    formula, so it runs on both arms.
    """
    lut = fp8_ops(torch.float8_e4m3fn).cpu()
    lut_bits = (lut.view(torch.int16).to(torch.int64) & 0xFFFF).tolist()
    subn = [0x0000, 0x1800, 0x1C00, 0x1E00, 0x2000, 0x2100, 0x2200, 0x2300]
    bad = []
    for code in range(256):
        s = (code & 0x80) << 8
        e = (code >> 3) & 0xF
        m = code & 0x7
        if e != 0:
            want = (
                0x7E00 if (e == 0xF and m == 0x7) else (s | ((e + 8) << 10) | (m << 7))
            )
        else:
            want = s | subn[m]
        if want != lut_bits[code]:
            bad.append((code, want, lut_bits[code]))
    assert not bad, f"ALU/LUT mismatch on {len(bad)} codes: {bad[:8]}"


@pytest.mark.skipif(
    _w_arm() != "alu",
    reason="the W-side ALU arm is a build variant (-DVLLM_GEMV_W_ALU)",
)
def test_w_alu_arm_rejects_e5m2_weights(fp8_ops):
    """The ALU map is the e4m3fn bit layout, so the entry must refuse e5m2.

    `fp8x4_to_f16x2x2_alu` reproduces the 256-entry e4m3fn table (4-bit
    exponent, 3-bit mantissa).  e5m2 has a 5-bit exponent and needs its own
    map, so an e5m2 call must raise instead of converting with the wrong
    layout.
    """
    torch.manual_seed(0)
    m, n, k = 2, 128, 256
    a = torch.randn(m, k, device="cuda") * 0.5
    w = torch.randn(n, k, device="cuda") * 0.02
    a_q, a_s = _quantize_block(a, torch.float8_e5m2, rows_per_group=1)
    w_q, w_s = _quantize_block(w, torch.float8_e5m2, rows_per_group=BLOCK_N)
    with pytest.raises(RuntimeError, match="e4m3fn"):
        _block_gemv(a_q, w_q, a_s, w_s, fp8_ops(torch.float8_e5m2), None, torch.float16)


@pytest.mark.skipif(
    _w_arm() != "alu",
    reason="the W-side ALU arm is a build variant (-DVLLM_GEMV_W_ALU)",
)
def test_w_alu_arm_matches_the_reference(fp8_ops):
    """The ALU build must reproduce the fp32 reference (it is the same math)."""
    torch.manual_seed(0)
    fp8_dtype = torch.float8_e4m3fn
    m, n, k = 4, 384, 1024
    a = torch.randn(m, k, device="cuda") * 0.5
    w = torch.randn(n, k, device="cuda") * 0.02
    a_q, a_s = _quantize_block(a, fp8_dtype, rows_per_group=1)
    w_q, w_s = _quantize_block(w, fp8_dtype, rows_per_group=BLOCK_N)
    ref = _reference_block(a_q, a_s, w_q, w_s)
    out = _block_gemv(a_q, w_q, a_s, w_s, fp8_ops(fp8_dtype), None, torch.float32)
    err = (out - ref).abs().max().item() / ref.abs().max().item()
    assert err < 1e-5, f"ALU arm differs from the fp32 reference: {err}"


def _reference_block_nkb1(a_q, a_s, w_q, w_s, block_k):
    """fp32 reference for the nkb == 1 (block_k == K) weight layout.

    ``w_s`` stays ``[cdiv(N, block_n), 1]`` even when ``block_k == K``: one
    scale per *output row group*, not per tensor, so the rows are expanded by
    ``BLOCK_N`` before the K expansion.
    """
    n = w_q.shape[0]
    a = a_q.to(torch.float32) * a_s.reshape(-1, 1)
    w = w_q.to(torch.float32) * w_s.repeat_interleave(BLOCK_N, dim=0)[:n]
    del block_k
    return a @ w.t()


_NKB1_SCRIPT = r"""
import json
import torch

import vllm  # noqa: F401
import vllm._rocm_C  # noqa: F401
from vllm.model_executor.kernels.linear.scaled_mm.gfx906_fp8 import _device_lut

BLOCK_N = 128
lut = _device_lut(torch.float8_e4m3fn, torch.device("cuda"))
n, k = 384, 1024


def quant(x, rows_per_group, block_k):
    rows = x.shape[0]
    pad = (rows_per_group - rows % rows_per_group) % rows_per_group
    padded = rows + pad
    g = x.reshape(padded // rows_per_group, rows_per_group,
                  x.shape[1] // block_k, block_k)
    finfo = torch.finfo(torch.float8_e4m3fn)
    amax = g.abs().amax(dim=(1, 3), keepdim=True).clamp_min(1e-12)
    scale = (amax / finfo.max).to(torch.float32)
    q = (g / scale).clamp(finfo.min, finfo.max).to(torch.float8_e4m3fn)
    return q.reshape(padded, -1)[:rows].contiguous(), scale.reshape(
        padded // rows_per_group, -1)


def run():
    out = {}
    for m in (1, 2, 4):
        a = torch.randn(m, k, device="cuda") * 0.5
        w = torch.randn(n, k, device="cuda") * 0.02
        a_q, a_s = quant(a, 1, 128)
        a_s1 = torch.ones(m, 1, device="cuda") * a_s.amax()
        w_q, w_s = quant(w, BLOCK_N, 128)               # nkb = k // 128
        w_q1, w_s1 = quant(w, BLOCK_N, k)              # nkb = 1 (block_k == K)
        # Scales expand over their block: W over the row block and block_k,
        # A over its per-token block_k.
        def expand(x, s, rows_per_group):
            bk = k // s.shape[1]
            return x.to(torch.float32) * s.repeat_interleave(
                rows_per_group, dim=0
            )[: x.shape[0]].repeat_interleave(bk, dim=1)[:, :k]

        ref = expand(a_q, a_s, 1) @ expand(w_q, w_s, BLOCK_N).t()
        ref1 = expand(a_q, a_s1, 1) @ expand(w_q1, w_s1, BLOCK_N).t()
        many = torch.ops._rocm_C.fp8_emu_gemv_block(
            a_q, w_q, a_s, w_s, lut, None, torch.float32, 64, BLOCK_N, 128)
        one = torch.ops._rocm_C.fp8_emu_gemv_block(
            a_q, w_q1, a_s1, w_s1, lut, None, torch.float32, 64, BLOCK_N, k)
        err_many = (many - ref).abs().max().item() / ref.abs().max().item()
        err_one = (one - ref1).abs().max().item() / ref1.abs().max().item()

        def timeit(fn, iters=20):
            for _ in range(5):
                fn()
            torch.cuda.synchronize()
            e0 = torch.cuda.Event(enable_timing=True)
            e1 = torch.cuda.Event(enable_timing=True)
            e0.record()
            for _ in range(iters):
                fn()
            e1.record()
            torch.cuda.synchronize()
            return e0.elapsed_time(e1) * 1000.0 / iters

        t_many = timeit(lambda: torch.ops._rocm_C.fp8_emu_gemv_block(
            a_q, w_q, a_s, w_s, lut, None, torch.float32, 64, BLOCK_N, 128))
        t_one = timeit(lambda: torch.ops._rocm_C.fp8_emu_gemv_block(
            a_q, w_q1, a_s1, w_s1, lut, None, torch.float32, 64, BLOCK_N, k))
        out[str(m)] = dict(err_many=err_many, err_one=err_one,
                           t_many=t_many, t_one=t_one)
    print("RESULT " + json.dumps(out))


run()
"""


def test_block_gemv_nkb1_spreads_k_over_the_block(tmp_path):
    """Nkb == 1 (block_k == K) must use the whole block, not one thread.

    Before S124 the generic loop handed each thread one `kb`, so with nkb == 1
    thread 0 streamed the whole row and the block ran ~30x slower
    (`tools/dcu/gemv-attrib/fp8_perchannel_nkb1.cpp`: 10.5 vs 341.8 GB/s).  The
    numeric contract is unchanged (same products, same fp32 accumulation), so
    this pins correctness *and* that the call is no longer thread-starved.

    Runs in a child process with the streaming arm disabled: the stream kernel
    is picked by a ``static`` read of ``VLLM_DCU_FP8_GEMV_STREAM`` on the first
    call of the process, so a fresh interpreter is the only way to reach
    ``fp8_emu_gemv_block`` from a test.  M = 1..4 only: at M >= 5 the same entry
    takes the tiled GEMM (`gemv_use_gemm`), where the block loop under test does
    not exist.
    """
    import json
    import os
    import subprocess
    import sys

    script = tmp_path / "nkb1_child.py"
    script.write_text(_NKB1_SCRIPT)
    env = dict(os.environ)
    env["VLLM_DCU_FP8_GEMV_STREAM"] = "0"
    env["VLLM_DCU_FP8_GEMV_WA"] = "0"
    env["VLLM_DCU_FP8_GEMV_WHOLEA_M8_LF"] = "0"
    env["VLLM_DCU_FP8_GEMV_WHOLEA_M8"] = "0"
    proc = subprocess.run(
        [sys.executable, str(script)], capture_output=True, text=True, env=env
    )
    assert proc.returncode == 0, proc.stderr[-4000:]
    line = [ln for ln in proc.stdout.splitlines() if ln.startswith("RESULT ")]
    assert line, proc.stdout[-4000:]
    res = json.loads(line[-1][len("RESULT ") :])
    for m, r in res.items():
        assert r["err_many"] < 1e-5, f"m={m} block-scaled path: {r['err_many']}"
        assert r["err_one"] < 1e-5, f"m={m} nkb==1 path wrong: {r['err_one']}"
        # The thread-starved loop was ~30x; require the spread-K path to land
        # within 3x of the many-block-scaled call on the same bytes.
        assert r["t_one"] < 3.0 * r["t_many"], (
            f"m={m}: nkb==1 is thread-starved again "
            f"({r['t_one']:.1f} us vs {r['t_many']:.1f} us)"
        )
@pytest.mark.parametrize("out_dtype", [torch.float32, torch.float16])
@pytest.mark.parametrize("m", [1, 4])
def test_block_gemv_matches_fp32_reference(fp8_ops, out_dtype, m):
    """M <= 8: the only remaining error is the fp32 accumulation order."""
    torch.manual_seed(0)
    fp8_dtype = torch.float8_e4m3fn
    n, k = 384, 1024
    a = torch.randn(m, k, device="cuda") * 0.5
    w = torch.randn(n, k, device="cuda") * 0.02
    a_q, a_s = _quantize_block(a, fp8_dtype, rows_per_group=1)
    w_q, w_s = _quantize_block(w, fp8_dtype, rows_per_group=BLOCK_N)
    ref = _reference_block(a_q, a_s, w_q, w_s)

    out = torch.ops._rocm_C.fp8_emu_gemv_block(
        a_q, w_q, a_s, w_s, fp8_ops(fp8_dtype), None, out_dtype, 64, BLOCK_N,
        BLOCK_K,
    )
    tol = 1e-5 if out_dtype == torch.float32 else 1e-3
    err = (out.to(torch.float32) - ref).abs().max().item() / ref.abs().max().item()
    assert err < tol, f"max|err|/max|ref| = {err}"


@pytest.mark.parametrize("m", [16, 64, 129])
@pytest.mark.parametrize("cfg", [0, 1, 2, 11, 12, 13, 14, 15, 16, 17, 18, 19])
def test_block_gemm_matches_fp32_reference(fp8_ops, m, cfg):
    """M > 8 prefill path, K folded per 128-element block; cfgs 11..15 are the
    BM=8/16 decode tiles, which must also be exact when M exceeds their tile."""
    torch.manual_seed(0)
    fp8_dtype = torch.float8_e4m3fn
    n, k = 256, 512
    a = torch.randn(m, k, device="cuda") * 0.5
    w = torch.randn(n, k, device="cuda") * 0.02
    a_q, a_s = _quantize_block(a, fp8_dtype, rows_per_group=1)
    w_q, w_s = _quantize_block(w, fp8_dtype, rows_per_group=BLOCK_N)
    ref = _reference_block(a_q, a_s, w_q, w_s)

    lut = fp8_ops(fp8_dtype)
    out = torch.ops._rocm_C.fp8_emu_gemm_block(
        a_q, w_q, a_s, w_s, lut, None, torch.float32, cfg, BLOCK_N, BLOCK_K
    )
    err = (out - ref).abs().max().item() / ref.abs().max().item()
    assert err < 1e-5, f"cfg={cfg} max|err|/max|ref| = {err}"


@pytest.mark.parametrize("m", [5, 6, 7, 8])
@pytest.mark.parametrize("cfg", ["legacy", "auto", 11, 12, 13, 14, 15, 16, 17, 18, 19])
def test_block_gemv_decode_m8_uses_exact_tiles(fp8_ops, monkeypatch, cfg, m):
    """M=5..8/K=5120 cannot stream (M*K*2 > LDS gate) and used to fall back to
    the BM=32 prefill tile, computing 4x the MACs needed.  VLLM_DCU_FP8_DECODE_CFG
    selects the BM=8/16 tiles without a rebuild; every setting must agree with
    the fp32 reference and with each other."""
    torch.manual_seed(0)
    fp8_dtype = torch.float8_e4m3fn
    n, k = 512, 5120  # production K, block 128x128
    a = torch.randn(m, k, device="cuda") * 0.5
    w = torch.randn(n, k, device="cuda") * 0.02
    a_q, a_s = _quantize_block(a, fp8_dtype, rows_per_group=1)
    w_q, w_s = _quantize_block(w, fp8_dtype, rows_per_group=BLOCK_N)
    ref = _reference_block(a_q, a_s, w_q, w_s)
    lut = fp8_ops(fp8_dtype)

    if cfg == "legacy":
        monkeypatch.delenv("VLLM_DCU_FP8_DECODE_CFG", raising=False)
    else:
        monkeypatch.setenv("VLLM_DCU_FP8_DECODE_CFG", str(cfg))
    out = torch.ops._rocm_C.fp8_emu_gemv_block(
        a_q, w_q, a_s, w_s, lut, None, torch.float32, 64, BLOCK_N, BLOCK_K
    )
    err = (out - ref).abs().max().item() / ref.abs().max().item()
    assert err < 1e-5, f"cfg={cfg} max|err|/max|ref| = {err}"


def test_block_gemm_handles_odd_shapes(fp8_ops):
    """N < block_n and M/K not tile multiples must not read out of bounds."""
    torch.manual_seed(0)
    fp8_dtype = torch.float8_e4m3fn
    m, n, k = 10, 100, 384  # N % 128 != 0, K % (128 * 4) != 0, M < BM
    a = torch.randn(m, k, device="cuda") * 0.5
    w = torch.randn(n, k, device="cuda") * 0.02
    a_q, a_s = _quantize_block(a, fp8_dtype, rows_per_group=1)
    w_q, w_s = _quantize_block(w, fp8_dtype, rows_per_group=BLOCK_N)
    ref = _reference_block(a_q, a_s, w_q, w_s)
    out = torch.ops._rocm_C.fp8_emu_gemm_block(
        a_q, w_q, a_s, w_s, fp8_ops(fp8_dtype), None, torch.float32, 0, BLOCK_N,
        BLOCK_K,
    )
    err = (out - ref).abs().max().item() / ref.abs().max().item()
    assert err < 1e-5, f"max|err|/max|ref| = {err}"


def test_block_accepts_padded_weight_row_stride(fp8_ops):
    """`process_fp8_weight_block_strategy` pads K, so stride(0) != K.

    The padded view must give bit-identical results to the contiguous weight
    (the kernel indexes rows through stride(0)).
    """
    torch.manual_seed(0)
    fp8_dtype = torch.float8_e4m3fn
    m, n, k = 3, 256, 512
    a = torch.randn(m, k, device="cuda") * 0.5
    w = torch.randn(n, k, device="cuda") * 0.02
    a_q, a_s = _quantize_block(a, fp8_dtype, rows_per_group=1)
    w_q, w_s = _quantize_block(w, fp8_dtype, rows_per_group=BLOCK_N)
    lut = fp8_ops(fp8_dtype)

    pad = 256  # what _maybe_pad_fp8_weight uses for 1-byte elements
    buf = torch.zeros(n, k + pad, device="cuda", dtype=w_q.dtype)
    buf[:, :k] = w_q
    w_padded = buf[:, :k]
    assert not w_padded.is_contiguous() and w_padded.stride(1) == 1

    dense = torch.ops._rocm_C.fp8_emu_gemv_block(
        a_q, w_q, a_s, w_s, lut, None, torch.float32, 64, BLOCK_N, BLOCK_K
    )
    padded = torch.ops._rocm_C.fp8_emu_gemv_block(
        a_q, w_padded, a_s, w_s, lut, None, torch.float32, 64, BLOCK_N, BLOCK_K
    )
    assert torch.equal(dense, padded)


def test_block_scalar_bias_and_scales():
    """Bias is added in the output dtype, after the scale folding."""
    torch.manual_seed(0)
    fp8_dtype = torch.float8_e4m3fn
    m, n, k = 2, 256, 256
    a = torch.randn(m, k, device="cuda") * 0.5
    w = torch.randn(n, k, device="cuda") * 0.02
    bias = torch.randn(n, device="cuda", dtype=torch.float16) * 0.1
    a_q, a_s = _quantize_block(a, fp8_dtype, rows_per_group=1)
    w_q, w_s = _quantize_block(w, fp8_dtype, rows_per_group=BLOCK_N)
    ref = _reference_block(a_q, a_s, w_q, w_s) + bias.to(torch.float32)

    from vllm.model_executor.kernels.linear.scaled_mm.gfx906_fp8 import _device_lut

    lut = _device_lut(fp8_dtype, torch.device("cuda"))
    out = torch.ops._rocm_C.fp8_emu_gemv_block(
        a_q, w_q, a_s, w_s, lut, bias, torch.float16, 64, BLOCK_N, BLOCK_K
    )
    err = (out.to(torch.float32) - ref).abs().max().item() / ref.abs().max().item()
    assert err < 1e-3


def test_block_kernel_gating_and_can_implement(monkeypatch):
    """The block kernel must refuse the target unless explicitly enabled."""
    from vllm.model_executor.kernels.linear.scaled_mm.gfx906_fp8 import (
        Gfx906Fp8BlockScaledMMLinearKernel as K,
    )
    from vllm.model_executor.layers.quantization.utils.quant_utils import GroupShape

    monkeypatch.setenv("VLLM_DCU_USE_FP8_EMU", "0")
    import vllm.envs as envs

    envs.__dict__.pop("VLLM_DCU_USE_FP8_EMU", None)
    ok, reason = K.is_supported()
    assert not ok and "VLLM_DCU_USE_FP8_EMU" in (reason or "")

    monkeypatch.setenv("VLLM_DCU_USE_FP8_EMU", "1")
    ok, reason = K.can_implement(_fp8_config(GroupShape(128, 128), GroupShape(1, 128)))
    assert ok, reason
    # A per-tensor / per-channel weight is the *other* kernel's job.
    ok, reason = K.can_implement(
        _fp8_config(GroupShape.PER_CHANNEL, GroupShape.PER_TENSOR)
    )
    assert not ok and "block-scaled" in (reason or "")
    # block_k must be a multiple of 32 (the GEMM folds scales on chunk bounds).
    ok, reason = K.can_implement(_fp8_config(GroupShape(128, 100), GroupShape(1, 100)))
    assert not ok and "multiple of 32" in (reason or "")


# ---------------------------------------------------------------------------
# decode range M = 1..8: the streaming GEMV
# (csrc/rocm/fp8_emu_gemm.cu, fp8_emu_gemv_stream_block_kernel)
# ---------------------------------------------------------------------------
# The streaming path is selected inside the GEMV entry point when the geometry
# fits (K and the W row stride multiples of 16, M*K*2 LDS budget), and falls
# back to `fp8_emu_gemv_block_kernel` otherwise.  Both must agree with the fp32
# reference; only the fp32 accumulation order may differ.


def _block_gemv(a_q, w_q, a_s, w_s, lut, bias, out_dtype, block_n=BLOCK_N,
                block_k=BLOCK_K):
    return torch.ops._rocm_C.fp8_emu_gemv_block(
        a_q, w_q, a_s, w_s, lut, bias, out_dtype, 64, block_n, block_k
    )


@pytest.mark.parametrize("out_dtype", [torch.float32, torch.float16])
@pytest.mark.parametrize("m", [1, 2, 3, 4, 5, 6, 8])
def test_block_gemv_decode_m_range(fp8_ops, out_dtype, m):
    """M = 1..8 (draft M=1, MTP verify M=1+spec) must stay in tolerance."""
    torch.manual_seed(0)
    fp8_dtype = torch.float8_e4m3fn
    n, k = 384, 1024
    a = torch.randn(m, k, device="cuda") * 0.5
    w = torch.randn(n, k, device="cuda") * 0.02
    a_q, a_s = _quantize_block(a, fp8_dtype, rows_per_group=1)
    w_q, w_s = _quantize_block(w, fp8_dtype, rows_per_group=BLOCK_N)
    ref = _reference_block(a_q, a_s, w_q, w_s)

    out = _block_gemv(a_q, w_q, a_s, w_s, fp8_ops(fp8_dtype), None, out_dtype)
    tol = 1e-5 if out_dtype == torch.float32 else 1e-3
    err = (out.to(torch.float32) - ref).abs().max().item() / ref.abs().max().item()
    assert err < tol, f"m={m} max|err|/max|ref| = {err}"


def test_block_gemv_verify_shape_m3(fp8_ops):
    """M=3 on a production-shaped shard (K=5120, block 128x128)."""
    torch.manual_seed(0)
    fp8_dtype = torch.float8_e4m3fn
    m, n, k = 3, 1024, 5120
    a = torch.randn(m, k, device="cuda") * 0.5
    w = torch.randn(n, k, device="cuda") * 0.02
    a_q, a_s = _quantize_block(a, fp8_dtype, rows_per_group=1)
    w_q, w_s = _quantize_block(w, fp8_dtype, rows_per_group=BLOCK_N)
    ref = _reference_block(a_q, a_s, w_q, w_s)

    out = _block_gemv(a_q, w_q, a_s, w_s, fp8_ops(fp8_dtype), None, torch.float16)
    err = (out.to(torch.float32) - ref).abs().max().item() / ref.abs().max().item()
    assert err < 1e-3, f"max|err|/max|ref| = {err}"


def test_block_gemv_m8_large_k_falls_back(fp8_ops):
    """M=8/K=5120 exceeds the streaming LDS budget: the GEMM fallback must work.

    The decode entry point routes M=5..8 with an unfittable M*K to the tiled
    GEMM (measured 3-10x faster than the old GEMV there); this pins that the
    fallback is numerically equivalent.
    """
    torch.manual_seed(0)
    fp8_dtype = torch.float8_e4m3fn
    m, n, k = 8, 256, 5120
    a = torch.randn(m, k, device="cuda") * 0.5
    w = torch.randn(n, k, device="cuda") * 0.02
    a_q, a_s = _quantize_block(a, fp8_dtype, rows_per_group=1)
    w_q, w_s = _quantize_block(w, fp8_dtype, rows_per_group=BLOCK_N)
    ref = _reference_block(a_q, a_s, w_q, w_s)

    out = _block_gemv(a_q, w_q, a_s, w_s, fp8_ops(fp8_dtype), None, torch.float16)
    err = (out.to(torch.float32) - ref).abs().max().item() / ref.abs().max().item()
    assert err < 1e-3, f"max|err|/max|ref| = {err}"


@pytest.mark.parametrize(
    "n,k",
    [(100, 128), (128, 1152), (37, 384), (512, 256)],
    ids=["n<block_n,k=128", "ragged_k", "n<block_n_odd", "k_small"],
)
def test_block_gemv_odd_decode_shapes(fp8_ops, n, k):
    """N < block_n, N not a multiple of the row group, short/ragged K."""
    torch.manual_seed(0)
    fp8_dtype = torch.float8_e4m3fn
    m = 3
    a = torch.randn(m, k, device="cuda") * 0.5
    w = torch.randn(n, k, device="cuda") * 0.02
    a_q, a_s = _quantize_block(a, fp8_dtype, rows_per_group=1)
    w_q, w_s = _quantize_block(w, fp8_dtype, rows_per_group=BLOCK_N)
    ref = _reference_block(a_q, a_s, w_q, w_s)

    out = _block_gemv(a_q, w_q, a_s, w_s, fp8_ops(fp8_dtype), None, torch.float32)
    err = (out - ref).abs().max().item() / ref.abs().max().item()
    assert err < 1e-5, f"n={n} k={k} max|err|/max|ref| = {err}"


def test_block_gemv_decode_stream_matches_gemm(fp8_ops):
    """Decode M<=8 and the prefill GEMM must agree on the same operands."""
    torch.manual_seed(0)
    fp8_dtype = torch.float8_e4m3fn
    m, n, k = 4, 512, 1024
    a = torch.randn(m, k, device="cuda") * 0.5
    w = torch.randn(n, k, device="cuda") * 0.02
    a_q, a_s = _quantize_block(a, fp8_dtype, rows_per_group=1)
    w_q, w_s = _quantize_block(w, fp8_dtype, rows_per_group=BLOCK_N)
    lut = fp8_ops(fp8_dtype)

    gemv = _block_gemv(a_q, w_q, a_s, w_s, lut, None, torch.float32)
    gemm = torch.ops._rocm_C.fp8_emu_gemm_block(
        a_q, w_q, a_s, w_s, lut, None, torch.float32, 0, BLOCK_N, BLOCK_K
    )
    assert torch.allclose(gemv, gemm, rtol=1e-3, atol=1e-3), (
        (gemv - gemm).abs().max().item()
    )


# ---------------------------------------------------------------------------
# W8A16 route: fp16 activations against fp8 block-scaled weights
# (csrc/rocm/fp8_emu_gemm.cu, fp8_emu_gemm_block_w8a16)
# ---------------------------------------------------------------------------
# docs/design/z100-w8a16-prefill-fp16-construction.md.  The activation is no
# longer quantized, so the reference is the *raw* fp16 activation against the
# same fp8 weight: the only remaining error is the fp32 accumulation order (or
# the final cast).  `cfg` values are the W8A16 tile set (1..5) plus the W8A8
# numbers the Python A/B knobs still pass, which the kernel maps onto it.

W8A16_CFGS = [0, 2, 3, 4, 5, 16, 36, 40]


def _dequantized_weight(w_q, w_s):
    """fp32 dequantized weight, i.e. the W8A16 reference operand."""
    n, k = w_q.shape
    return (
        w_q.to(torch.float32)
        * w_s.repeat_interleave(BLOCK_N, dim=0)[:n].repeat_interleave(
            BLOCK_K, dim=1
        )[:, :k]
    )


def _reference_block_w8a16(a, w_q, w_s):
    return a.to(torch.float32) @ _dequantized_weight(w_q, w_s).t()


def _w8a16(a, w_q, w_s, lut, bias=None, out_dtype=torch.float32, cfg=0):
    return torch.ops._rocm_C.fp8_emu_gemm_block_w8a16(
        a, w_q, w_s, lut, bias, out_dtype, 64, cfg, BLOCK_N, BLOCK_K
    )


def _rel_err(out, ref):
    return (out.to(torch.float32) - ref).abs().max().item() / ref.abs().max().item()


def _cos(x, y):
    x = x.to(torch.float64).flatten()
    y = y.to(torch.float64).flatten()
    return float((x * y).sum() / (x.norm() * y.norm()))


@pytest.mark.parametrize("out_dtype", [torch.float32, torch.float16])
@pytest.mark.parametrize("m", [1, 2, 3, 4, 5, 6, 8])
@pytest.mark.parametrize(
    "fp8_dtype", [torch.float8_e4m3fn, torch.float8_e5m2], ids=["e4m3", "e5m2"]
)
def test_block_gemv_w8a16(w8a16_ops, m, out_dtype, fp8_dtype):
    """Decode M = 1..8: the GEMV reads the fp16 activation directly."""
    torch.manual_seed(0)
    n, k = 384, 1024
    a = torch.randn(m, k, device="cuda", dtype=torch.float16) * 0.5
    w = torch.randn(n, k, device="cuda") * 0.02
    w_q, w_s = _quantize_block(w, fp8_dtype, rows_per_group=BLOCK_N)
    ref = _reference_block_w8a16(a, w_q, w_s)

    out = _w8a16(a, w_q, w_s, w8a16_ops(fp8_dtype), out_dtype=out_dtype)
    tol = 1e-5 if out_dtype == torch.float32 else 1e-3
    err = _rel_err(out, ref)
    assert err < tol, f"m={m} max|err|/max|ref| = {err}"


@pytest.mark.parametrize("m", [16, 64, 129, 512])
@pytest.mark.parametrize("cfg", W8A16_CFGS)
@pytest.mark.parametrize(
    "fp8_dtype", [torch.float8_e4m3fn, torch.float8_e5m2], ids=["e4m3", "e5m2"]
)
def test_block_gemm_w8a16(w8a16_ops, m, cfg, fp8_dtype):
    """Prefill tile path: every W8A16 cfg must match the fp32 reference."""
    torch.manual_seed(0)
    n, k = 256, 512
    a = torch.randn(m, k, device="cuda", dtype=torch.float16) * 0.5
    w = torch.randn(n, k, device="cuda") * 0.02
    w_q, w_s = _quantize_block(w, fp8_dtype, rows_per_group=BLOCK_N)
    ref = _reference_block_w8a16(a, w_q, w_s)

    out = _w8a16(a, w_q, w_s, w8a16_ops(fp8_dtype), cfg=cfg)
    err = _rel_err(out, ref)
    assert err < 1e-5, f"m={m} cfg={cfg} max|err|/max|ref| = {err}"


@pytest.mark.parametrize(
    "fp8_dtype", [torch.float8_e4m3fn, torch.float8_e5m2], ids=["e4m3", "e5m2"]
)
def test_block_w8a16_bias_and_bf16_out(w8a16_ops, fp8_dtype):
    """Bias is added in out_dtype, and the bf16 *output* cast still works."""
    torch.manual_seed(0)
    m, n, k = 17, 256, 512
    a = torch.randn(m, k, device="cuda", dtype=torch.float16)
    w = torch.randn(n, k, device="cuda") * 0.02
    w_q, w_s = _quantize_block(w, fp8_dtype, rows_per_group=BLOCK_N)
    bias = torch.randn(n, device="cuda", dtype=torch.float16)
    ref = _reference_block_w8a16(a, w_q, w_s) + bias.to(torch.float32).reshape(1, -1)

    out = _w8a16(
        a, w_q, w_s, w8a16_ops(fp8_dtype), bias=bias, out_dtype=torch.float16
    )
    assert _rel_err(out, ref) < 1e-3

    bf16 = _w8a16(a, w_q, w_s, w8a16_ops(fp8_dtype), out_dtype=torch.bfloat16)
    assert bf16.dtype == torch.bfloat16
    # The bf16 arm carries no bias, so it compares against the unbiased
    # reference (the tolerance covers the final bf16 cast, ~2^-8 relative).
    assert _rel_err(bf16, _reference_block_w8a16(a, w_q, w_s)) < 1e-2


@pytest.mark.parametrize(
    "fp8_dtype", [torch.float8_e4m3fn, torch.float8_e5m2], ids=["e4m3", "e5m2"]
)
def test_block_w8a16_accepts_padded_weight_row_stride(w8a16_ops, fp8_dtype):
    """`process_fp8_weight_block_strategy` pads K, so stride(0) != K."""
    torch.manual_seed(0)
    m, n, k, pad = 32, 256, 512, 256
    a = torch.randn(m, k, device="cuda", dtype=torch.float16) * 0.5
    w = torch.randn(n, k, device="cuda") * 0.02
    w_q, w_s = _quantize_block(w, fp8_dtype, rows_per_group=BLOCK_N)
    lut = w8a16_ops(fp8_dtype)

    padded = torch.zeros(n, k + pad, dtype=torch.uint8, device="cuda")
    padded[:, :k] = w_q.view(torch.uint8)
    w_pad = padded.view(fp8_dtype)[:, :k]
    assert w_pad.stride(0) == k + pad and w_pad.stride(1) == 1

    out = _w8a16(a, w_pad, w_s, lut)
    ref = _w8a16(a, w_q.contiguous(), w_s, lut)
    assert torch.equal(out, ref), "padded row stride changed the result"


def test_block_w8a16_rejects_bad_activations_and_scales(w8a16_ops):
    """A must be fp16 (gfx906 has no bf16 datapath) and w_s must be well-shaped."""
    torch.manual_seed(0)
    fp8_dtype = torch.float8_e4m3fn
    n, k = 128, 256
    w = torch.randn(n, k, device="cuda") * 0.02
    w_q, w_s = _quantize_block(w, fp8_dtype, rows_per_group=BLOCK_N)
    lut = w8a16_ops(fp8_dtype)

    a_bf16 = torch.randn(16, k, device="cuda", dtype=torch.bfloat16)
    with pytest.raises(RuntimeError, match="float16"):
        _w8a16(a_bf16, w_q, w_s, lut)

    a_q, _ = _quantize_block(torch.randn(16, k, device="cuda"), fp8_dtype, 1)
    with pytest.raises(RuntimeError, match="float16"):
        _w8a16(a_q, w_q, w_s, lut)

    a = torch.randn(16, k, device="cuda", dtype=torch.float16)
    # Truncate the K dimension of w_s: nblk=1 here, so [:1] would be a no-op.
    with pytest.raises(RuntimeError, match="w_s must be"):
        _w8a16(a, w_q, w_s[:, :1].contiguous(), lut)

    with pytest.raises(RuntimeError, match="multiple of 8"):
        _w8a16(a[:, :250].contiguous(), w_q[:, :250].contiguous(), w_s, lut)

    with pytest.raises(RuntimeError, match="multiple of 32"):
        torch.ops._rocm_C.fp8_emu_gemm_block_w8a16(
            a, w_q, w_s, lut, None, torch.float32, 64, 0, BLOCK_N, 48
        )


def test_w8a16_route_is_off_unless_asked():
    """Default build/route stays W8A8: `apply_input_quant` follows the switch.

    Polarity: the base-class hook True == quantize (W8A8), False == raw fp16
    (W8A16).  Switch off (or the op missing) must keep quantization ON -- the
    inverted polarity crashed production at the first forward (the base handed
    raw fp16 to the missing W8A16 op).  The class attribute is the build-level
    answer; only fp16 activations may use it (bf16 under =auto keeps W8A8).
    """
    import vllm.model_executor.kernels.linear.scaled_mm.gfx906_fp8 as m

    engaged = m._W8A16 and m.ops_available_block_w8a16()
    assert engaged is m._W8A16_ENGAGED
    assert m.Gfx906Fp8BlockScaledMMLinearKernel.apply_input_quant is not engaged
    assert m._w8a16_applies(torch.float16) is engaged
    assert m._w8a16_applies(torch.bfloat16) is False
    if m._W8A16_MODE in ("0", ""):
        assert (
            m.Gfx906Fp8BlockScaledMMLinearKernel.apply_input_quant is True
        ), "switch off must keep the W8A8 quantization"


# TODO(W8A16 A/B coverage): the wholea / m1 specializations gated by the env
# switches VLLM_DCU_FP8_GEMV_WA / VLLM_DCU_FP8_GEMV_M1 (csrc/rocm/
# fp8_emu_gemm.cu) are read once into `static const`, so a test cannot flip
# them in-process -- exercising them needs a subprocess launched with the env
# set.  They stay default-off experiment paths, verified out-of-band by the
# bitwise A/B probes in docs/result/z100-w8a16-fp16-prefill-result.md; add a
# subprocess parity test here only if a switch is promoted to default-on.


# ---------------------------------------------------------------------------
# prefill fp16 weight materialization (csrc/rocm/fp8_dequant.cuh)
# ---------------------------------------------------------------------------


def _dequant(w_q, w_s, lut):
    out = torch.empty(
        w_q.shape, dtype=torch.float16, device=w_q.device
    )
    torch.ops._rocm_C.fp8_dequant_to_fp16_out(out, w_q, w_s, lut, BLOCK_N, BLOCK_K)
    return out


def test_dequant_kernel_matches_reference(w8a16_ops):
    """fp32 multiply then one fp16 rounding, no fp16-domain product.

    §6.2 gate: bit-equal OR <= 1 ulp.  The residual deviation is exact
    midpoint ties: `__float2half` on this toolchain lowers to a
    magic-multiply conversion that double-rounds ties (torch's cast is
    round-to-nearest-even), so out and ref may sit on opposite sides of an
    exact tie -- at most 1 fp16 ulp apart, each a valid nearest value
    (measured ~0.01% of elements, |out-ref| = exactly 1 ulp every time).
    """
    torch.manual_seed(0)
    for fp8_dtype in (torch.float8_e4m3fn, torch.float8_e5m2):
        n, k = 384, 1024
        w = torch.randn(n, k, device="cuda") * 0.02
        w_q, w_s = _quantize_block(w, fp8_dtype, rows_per_group=BLOCK_N)
        out = _dequant(w_q, w_s, w8a16_ops(fp8_dtype))
        ref = _dequantized_weight(w_q, w_s).to(torch.float16)
        assert out.dtype == torch.float16 and out.shape == w_q.shape
        dist = (
            out.view(torch.int16).to(torch.int32)
            - ref.view(torch.int16).to(torch.int32)
        ).abs()
        assert (dist <= 1).all(), (
            f"off by >1 ulp at {(dist > 1).sum().item()} elements "
            f"(max {dist.max().item()})"
        )


def test_dequant_accepts_padded_weight_row_stride(w8a16_ops):
    """The kernel must address W through `stride(0)`, not assume K."""
    torch.manual_seed(0)
    fp8_dtype = torch.float8_e4m3fn
    n, k, pad = 256, 512, 256
    w = torch.randn(n, k, device="cuda") * 0.02
    w_q, w_s = _quantize_block(w, fp8_dtype, rows_per_group=BLOCK_N)
    lut = w8a16_ops(fp8_dtype)
    padded = torch.zeros(n, k + pad, dtype=torch.uint8, device="cuda")
    padded[:, :k] = w_q.view(torch.uint8)
    out = _dequant(padded.view(fp8_dtype)[:, :k], w_s, lut)
    assert torch.equal(out, _dequant(w_q.contiguous(), w_s, lut))


def test_dequant_rejects_bad_layout(w8a16_ops):
    torch.manual_seed(0)
    fp8_dtype = torch.float8_e4m3fn
    n, k = 128, 256
    w_q, w_s = _quantize_block(
        torch.randn(n, k, device="cuda") * 0.02, fp8_dtype, BLOCK_N
    )
    lut = w8a16_ops(fp8_dtype)
    with pytest.raises(RuntimeError, match="out must be float16"):
        torch.ops._rocm_C.fp8_dequant_to_fp16_out(
            torch.empty(n, k, dtype=torch.float32, device="cuda"), w_q, w_s, lut,
            BLOCK_N, BLOCK_K,
        )
    with pytest.raises(RuntimeError, match=r"out must be \[N, K\]"):
        torch.ops._rocm_C.fp8_dequant_to_fp16_out(
            torch.empty(n, k // 2, dtype=torch.float16, device="cuda"), w_q, w_s,
            lut, BLOCK_N, BLOCK_K,
        )
    with pytest.raises(RuntimeError, match="multiple of 8"):
        torch.ops._rocm_C.fp8_dequant_to_fp16_out(
            torch.empty(n, k - 4, dtype=torch.float16, device="cuda"),
            w_q[:, : k - 4].contiguous(), w_s, lut, BLOCK_N, BLOCK_K,
        )


class _StubKernel:
    """Minimal stand-in for the block-scaled kernel instance."""

    def __init__(self, out_dtype=torch.float16):
        self.apply_input_quant = False
        self.weight_group_shape = type("GS", (), {"row": BLOCK_N, "col": BLOCK_K})()
        self.config = type("Cfg", (), {"out_dtype": out_dtype})()


class _StubLayer:
    """Minimal stand-in for a quantized linear layer (`FP8BlockParams`)."""

    weight = None
    weight_scale = None
    weight_scale_inv = None
    input_scale = None
    input_scale_ub = None

    def __init__(self, w, w_s, prefix="model.layers.0.mlp.down_proj"):
        self.weight = w
        self.weight_scale = w_s
        self.prefix = prefix


def _prefill_module():
    import vllm.model_executor.kernels.linear.scaled_mm.gfx906_fp16_prefill as pre

    return pre


def test_prefill_route_matches_w8a16(w8a16_ops, monkeypatch):
    """The fp16-materialized route must agree with the W8A16 kernel."""
    pre = _prefill_module()
    monkeypatch.setattr(pre, "_MODE", "1")
    monkeypatch.setattr(pre, "_DEFAULT_MIN_M", 0)
    pre._WS.clear()
    pre._WS_STREAM.clear()

    torch.manual_seed(0)
    fp8_dtype = torch.float8_e4m3fn
    m, n, k = 64, 256, 512
    a = torch.randn(m, k, device="cuda", dtype=torch.float16) * 0.5
    w = torch.randn(n, k, device="cuda") * 0.02
    w_q, w_s = _quantize_block(w, fp8_dtype, rows_per_group=BLOCK_N)
    lut = w8a16_ops(fp8_dtype)

    routed = pre.try_prefill(_StubKernel(), _StubLayer(w_q, w_s), a, None)
    assert routed is not None, "router declined a shape it should serve"
    assert routed.dtype == torch.float16 and routed.shape == (m, n)

    direct = _w8a16(a, w_q, w_s, lut, out_dtype=torch.float16)
    assert _cos(routed, direct) >= 0.99999
    assert _rel_err(routed, _reference_block_w8a16(a, w_q, w_s)) < 1e-3

    bias = torch.randn(n, device="cuda", dtype=torch.float16)
    routed_b = pre.try_prefill(_StubKernel(), _StubLayer(w_q, w_s), a, bias)
    assert routed_b is not None
    assert _cos(routed_b, direct + bias) >= 0.99999


def test_prefill_route_declines_small_m_and_bad_dtypes(w8a16_ops, monkeypatch):
    pre = _prefill_module()
    monkeypatch.setattr(pre, "_MODE", "auto")
    monkeypatch.setattr(pre, "_DEFAULT_MIN_M", 4096)
    pre._WS.clear()
    pre._WS_STREAM.clear()

    torch.manual_seed(0)
    fp8_dtype = torch.float8_e4m3fn
    n, k = 256, 512
    w_q, w_s = _quantize_block(
        torch.randn(n, k, device="cuda") * 0.02, fp8_dtype, BLOCK_N
    )
    kernel = _StubKernel()
    layer = _StubLayer(w_q, w_s)

    # Below the min-M floor (the measured table bottoms out at 16): the W8A16
    # tile kernel handles it.
    small = torch.randn(8, k, device="cuda", dtype=torch.float16)
    assert pre.try_prefill(kernel, layer, small, None) is None

    # The W8A8 route (activation quantized in python) must never be intercepted.
    big = torch.randn(4096, k, device="cuda", dtype=torch.float16)
    kernel_quant = _StubKernel()
    kernel_quant.apply_input_quant = True
    assert pre.try_prefill(kernel_quant, layer, big, None) is None

    # bf16 / non-K-major weights are not materialized either.
    assert pre.try_prefill(kernel, layer, big.to(torch.bfloat16), None) is None
    w_kmajor = w_q.t().contiguous().t()
    assert pre.try_prefill(kernel, _StubLayer(w_kmajor, w_s), big, None) is None


def test_prefill_route_falls_back_on_oom(w8a16_ops, monkeypatch):
    """A workspace OOM must return None (fall back), never raise."""
    pre = _prefill_module()
    monkeypatch.setattr(pre, "_MODE", "1")
    monkeypatch.setattr(pre, "_DEFAULT_MIN_M", 0)
    pre._WS.clear()
    pre._WS_STREAM.clear()

    torch.manual_seed(0)
    fp8_dtype = torch.float8_e4m3fn
    n, k = 256, 512
    w_q, w_s = _quantize_block(
        torch.randn(n, k, device="cuda") * 0.02, fp8_dtype, BLOCK_N
    )
    a = torch.randn(64, k, device="cuda", dtype=torch.float16)

    real_empty = torch.empty

    def _oom(*args, **kwargs):
        if kwargs.get("dtype") is torch.float16:
            raise torch.OutOfMemoryError("simulated workspace OOM")
        return real_empty(*args, **kwargs)

    monkeypatch.setattr(torch, "empty", _oom)
    assert pre.try_prefill(_StubKernel(), _StubLayer(w_q, w_s), a, None) is None


def test_prefill_route_snapshot(monkeypatch):
    """Regression guard: the (role, M) -> route decision must not drift."""
    pre = _prefill_module()
    monkeypatch.setattr(pre, "_MODE", "auto")
    monkeypatch.setattr(pre, "_DEFAULT_MIN_M", 4096)

    roles = [
        "gate_up_proj",
        "down_proj",
        "qkv_proj",
        "in_proj_qkvz",
        "in_proj_qkv",
        "in_proj_z",
        "o_proj",
        "out_proj",
    ]
    table = {role: pre._min_m(role, None) for role in roles}
    # The P1-measured crossover table (w8a16_min_m_sweep.py) plus the fused
    # GDN qkvz projection the served Qwen3.5 model actually registers (its
    # per-rank 4096:5120 shape routes from the 16 floor, see
    # .s23/logs/w8a16-p1-perf.log).  Wide-N gate_up/qkv cross at 128.
    assert table == {
        "gate_up_proj": 128,
        "down_proj": 16,
        "qkv_proj": 128,
        "in_proj_qkvz": 16,
        "in_proj_qkv": 128,
        "in_proj_z": 16,
        "o_proj": 16,
        "out_proj": 16,
    }
    # Unknown role falls back to the default rather than routing everything.
    assert pre._min_m("lm_head", None) == 4096

    decisions = [
        (m, m >= pre._min_m("down_proj", None) and m >= 16)
        for m in (8, 16, 1024, 4095, 4096, 8192)
    ]
    assert decisions == [
        (8, False),
        (16, True),
        (1024, True),
        (4095, True),
        (4096, True),
        (8192, True),
    ]


def test_prefill_workspace_declines_during_capture(monkeypatch):
    """The scratch must never be served inside a CUDA graph capture.

    Regression guard: ``_workspace`` used to decline during capture only when
    it would have to allocate, so a buffer pre-allocated by an eager warmup
    (piecewise cudagraph capture always has one) was handed to the captured
    dequant + rocBLAS mm anyway.
    """
    pre = _prefill_module()
    pre._WS.clear()
    pre._WS_STREAM.clear()
    try:
        w = torch.empty(8, 64, dtype=torch.float8_e4m3fn, device="cuda")
        key = (w.device.index, torch.float16)
        pre._WS[key] = torch.empty(1024, dtype=torch.float16, device="cuda")
        pre._WS_STREAM[key] = torch.cuda.current_stream(w.device).cuda_stream

        # Eager: the pre-existing, same-stream buffer is served.
        assert pre._workspace(w) is pre._WS[key]

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            captured = pre._workspace(w)
            assert captured is None
            # Keep the capture non-empty.
            pre._WS[key].fill_(0.0)
    finally:
        pre._WS.clear()
        pre._WS_STREAM.clear()


def test_prefill_route_auto_op_matches_eager(w8a16_ops, monkeypatch):
    """The traced entry point must reproduce the eager (role, M) decision.

    ``torch.compile`` sees a symbolic token count, so the whole route decision
    moved into ``vllm::fp8_emu_mm_block_w8a16_auto``.  Its body runs eagerly and
    must therefore agree with the router on both arms: below the threshold the
    W8A16 tile kernel, above it the fp16 materialization.
    """
    pre = _prefill_module()
    monkeypatch.setattr(pre, "_MODE", "auto")
    monkeypatch.setattr(pre, "_DEFAULT_MIN_M", 16)
    pre._WS.clear()
    pre._WS_STREAM.clear()

    torch.manual_seed(0)
    n, k = 256, 512
    w_q, w_s = _quantize_block(
        torch.randn(n, k, device="cuda") * 0.02, torch.float8_e4m3fn, BLOCK_N
    )
    kernel = _StubKernel()
    layer = _StubLayer(w_q, w_s)

    lut = w8a16_ops(torch.float8_e4m3fn)
    # M below the floor: the router declines and the op must fall back to the
    # same W8A16 tile kernel.
    a = torch.randn(8, k, device="cuda", dtype=torch.float16) * 0.5
    assert pre.try_prefill(kernel, layer, a, None) is None
    tile = pre.materialize_or_tile(
        a, w_q, w_s, None, torch.float16, BLOCK_N, BLOCK_K, 16
    )
    assert _cos(tile, _w8a16(a, w_q, w_s, lut, out_dtype=torch.float16)) >= 0.999999

    # M above it: both take the materialization arm and agree bit-for-bit.
    a = torch.randn(64, k, device="cuda", dtype=torch.float16) * 0.5
    routed = pre.materialize_or_tile(
        a, w_q, w_s, None, torch.float16, BLOCK_N, BLOCK_K, 16
    )
    eager = pre.try_prefill(kernel, layer, a, None)
    assert routed.shape == (64, n) and routed.dtype == torch.float16
    assert torch.equal(routed, eager)

    bias = torch.randn(n, device="cuda", dtype=torch.float16)
    routed_b = pre.materialize_or_tile(
        a, w_q, w_s, bias, torch.float16, BLOCK_N, BLOCK_K, 16
    )
    assert torch.equal(routed_b, pre.try_prefill(kernel, layer, a, bias))


def test_prefill_route_traces_under_compile(w8a16_ops, monkeypatch):
    """Fullgraph compile must accept the route and keep both M arms correct."""
    pre = _prefill_module()
    monkeypatch.setattr(pre, "_MODE", "auto")
    monkeypatch.setattr(pre, "_DEFAULT_MIN_M", 16)
    pre._WS.clear()
    pre._WS_STREAM.clear()

    torch.manual_seed(0)
    n, k = 256, 512
    w_q, w_s = _quantize_block(
        torch.randn(n, k, device="cuda") * 0.02, torch.float8_e4m3fn, BLOCK_N
    )

    def fn(x, w, w_s, bias):
        return torch.ops.vllm.fp8_emu_mm_block_w8a16_auto(
            x, w, w_s, bias, torch.float16, BLOCK_N, BLOCK_K, 16
        )

    compiled = torch.compile(fn, fullgraph=True, dynamic=True)
    for m in (8, 64):
        a = torch.randn(m, k, device="cuda", dtype=torch.float16) * 0.5
        out = compiled(a, w_q, w_s, None)
        ref = pre.materialize_or_tile(
            a, w_q, w_s, None, torch.float16, BLOCK_N, BLOCK_K, 16
        )
        assert out.shape == (m, n)
        assert _cos(out, ref) >= 0.999999


def test_lut_op_matches_device_lut(w8a16_ops):
    """The opaque LUT lookup must return the same table as the eager helper."""
    import vllm.model_executor.kernels.linear.scaled_mm.gfx906_fp8 as fp8

    device = torch.device("cuda", torch.cuda.current_device())
    ref = torch.empty(1, device=device, dtype=torch.float16)
    for dtype, code in (
        (torch.float8_e4m3fn, 0),
        (torch.float8_e5m2, 1),
    ):
        op_lut = torch.ops.vllm.fp8_emu_lut(ref, code)
        assert op_lut.device == device
        assert torch.equal(op_lut, fp8._device_lut(dtype, device))

    def fn(ref, code):
        return torch.ops.vllm.fp8_emu_lut(ref, code)

    compiled = torch.compile(fn, fullgraph=True, dynamic=False)
    ref = torch.empty(1, device=device, dtype=torch.float16)
    out = compiled(ref, 0)
    assert out.device == device
    assert torch.equal(out, fp8._device_lut(torch.float8_e4m3fn, device))


# ---------------------------------------------------------------------------
# W8A16 routing-layer unit tests (pure python: no kernel launch, no GPU work)
# ---------------------------------------------------------------------------


def test_prefill_role_extraction_matches_runtime_layer_names():
    """`_role` must resolve the names the served model registers at runtime."""
    pre = _prefill_module()
    cases = [
        (
            "model.language_model.layers.0.linear_attn.in_proj_qkvz",
            "in_proj_qkvz",
        ),
        ("model.language_model.layers.0.linear_attn.out_proj", "out_proj"),
        ("model.language_model.layers.0.mlp.gate_up_proj", "gate_up_proj"),
        ("model.language_model.layers.0.mlp.down_proj", "down_proj"),
        ("model.language_model.layers.3.self_attn.qkv_proj", "qkv_proj"),
        ("model.language_model.layers.3.self_attn.o_proj", "o_proj"),
    ]
    for prefix, role in cases:
        layer = type("L", (), {"prefix": prefix})()
        assert pre._role(layer) == role


def test_prefill_role_table_covers_the_served_gdn_qkvz():
    """The fused GDN qkvz projection must not fall back to the 4096 default."""
    pre = _prefill_module()
    if pre._MODE == "1":
        assert pre._min_m("in_proj_qkvz", None) == 16
    else:
        assert pre._min_m("in_proj_qkvz", None) < pre._DEFAULT_MIN_M


def test_prefill_unknown_role_warns_once(monkeypatch):
    """A table miss must be visible (this is how the qkvz miss stayed silent)."""
    pre = _prefill_module()
    calls = []

    class _Logger:
        def warning(self, msg, *args, **kwargs):
            calls.append((msg, args))

    monkeypatch.setattr(pre, "logger", _Logger())
    monkeypatch.setattr(pre, "_UNKNOWN_ROLES_WARNED", set())
    pre._warn_unknown_role("some_new_proj")
    pre._warn_unknown_role("some_new_proj")
    assert len(calls) == 1
    assert calls[0][1][0] == "some_new_proj"


def test_prefill_route_declines_while_compiling(monkeypatch):
    """Dynamo tracing takes the W8A16 custom_op, not the raw dequant op."""
    pre = _prefill_module()
    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: True)
    x = torch.empty(0, dtype=torch.float16)
    assert pre.try_prefill(None, None, x, None) is None


def test_explicit_w8a16_without_the_op_raises(monkeypatch):
    """=1 must fail loudly: is_supported()==False would silently pick Triton."""
    import vllm.envs as envs
    import vllm.model_executor.kernels.linear.scaled_mm.gfx906_fp8 as m

    monkeypatch.setattr(m, "_W8A16_MODE", "1")
    monkeypatch.setattr(m, "_W8A16_ENGAGED", False)
    monkeypatch.setenv("VLLM_DCU_USE_FP8_EMU", "1")
    envs.__dict__.pop("VLLM_DCU_USE_FP8_EMU", None)
    with pytest.raises(RuntimeError, match="no W8A16 entry point"):
        m.Gfx906Fp8BlockScaledMMLinearKernel.is_supported()


def test_w8a16_bf16_layer_keeps_the_w8a8_route(
    default_vllm_config, monkeypatch
):
    """Auto + bf16 must degrade at layer construction, not crash on forward."""
    import vllm.model_executor.kernels.linear.scaled_mm.gfx906_fp8 as m
    from vllm.model_executor.layers.quantization.utils.quant_utils import (
        GroupShape,
    )

    monkeypatch.setattr(m, "_W8A16_ENGAGED", True)
    monkeypatch.setattr(
        m.Gfx906Fp8BlockScaledMMLinearKernel, "apply_input_quant", False
    )
    K = m.Gfx906Fp8BlockScaledMMLinearKernel

    bf16_kernel = K(
        _fp8_config(
            GroupShape(128, 128), GroupShape(1, 128), input_dtype=torch.bfloat16
        )
    )
    assert bf16_kernel.apply_input_quant is True

    fp16_kernel = K(_fp8_config(GroupShape(128, 128), GroupShape(1, 128)))
    assert fp16_kernel.apply_input_quant is False


def test_apply_weights_w8a16_full_path(w8a16_ops, default_vllm_config, monkeypatch):
    """The production crash path: real apply_weights, W8A16 on and off.

    `commit 756096310` fixed an inverted hook polarity that no test exercised
    end-to-end; this drives a real kernel instance both ways and checks the
    resulting math (off == W8A8 quantization, on == raw fp16 W8A16).
    """
    import vllm.model_executor.kernels.linear.scaled_mm.gfx906_fp8 as m
    from vllm.model_executor.kernels.linear.scaled_mm.gfx906_fp8 import (
        Gfx906Fp8BlockScaledMMLinearKernel as K,
    )
    from vllm.model_executor.layers.quantization.utils.quant_utils import (
        GroupShape,
    )

    monkeypatch.setattr(m, "_PREFILL_ROUTE", False)
    torch.manual_seed(0)
    fp8_dtype = torch.float8_e4m3fn
    tokens, n, k = 16, 256, 512
    x = torch.randn(tokens, k, device="cuda", dtype=torch.float16) * 0.5
    w = torch.randn(n, k, device="cuda") * 0.02
    w_q, w_s = _quantize_block(w, fp8_dtype, rows_per_group=BLOCK_N)
    layer = _StubLayer(w_q, w_s)

    cfg = _fp8_config(GroupShape(BLOCK_N, BLOCK_K), GroupShape(1, BLOCK_K))
    kernel = K(cfg)

    # W8A8 arm: the base class quantizes, the kernel runs the shipped path.
    # The reference must use the *library* quantizer: the test-local
    # _quantize_block helper uses a dividing scale where
    # per_token_group_quant_fp8 multiplies by its reciprocal, which flips a
    # handful of fp8 codes and would make this comparison a false negative.
    from vllm.model_executor.layers.quantization.utils.fp8_utils import (
        per_token_group_quant_fp8,
    )

    kernel.apply_input_quant = True
    out_w8a8 = kernel.apply_weights(layer, x)
    qa, a_s = per_token_group_quant_fp8(x, BLOCK_K)
    ref_w8a8 = _reference_block(qa, a_s, w_q, w_s)
    assert _rel_err(out_w8a8, ref_w8a8) < 1e-3

    # W8A16 arm: raw fp16 activation, no activation scale on the A side.
    kernel.apply_input_quant = False
    out_w8a16 = kernel.apply_weights(layer, x)
    ref_w8a16 = _reference_block_w8a16(x, w_q, w_s)
    assert _rel_err(out_w8a16, ref_w8a16) < 1e-3
    # The two arms must not be accidentally identical (different math).
    assert not torch.equal(out_w8a8, out_w8a16)


@pytest.mark.parametrize("m", [9, 12, 16])
def test_block_w8a16_split_route_is_bitwise(w8a16_ops, monkeypatch, m):
    """S117b split-verify route: 8 < M <= SPLIT_MAX_M must be served as ceil(M/8)
    back-to-back GEMV calls on the shipped fast kernel.

    The gate is bitwise, not a tolerance: the route only changes how many
    launches cover the batch, never the per-row accumulation order, so a
    rounded result would mean the route had silently reached a different
    kernel (or mis-sliced the batch).
    """
    from vllm.model_executor.kernels.linear.scaled_mm import gfx906_fp8 as mod

    torch.manual_seed(0)
    fp8_dtype = torch.float8_e4m3fn
    n, k = 384, 1024
    a = torch.randn(m, k, device="cuda", dtype=torch.float16) * 0.5
    w = torch.randn(n, k, device="cuda") * 0.02
    w_q, w_s = _quantize_block(w, fp8_dtype, rows_per_group=BLOCK_N)
    lut = w8a16_ops(fp8_dtype)

    def route():
        return mod._fp8_emu_mm_block_w8a16_impl(
            a, w_q, w_s, lut, None, torch.float32, 64, 0, BLOCK_N, BLOCK_K
        )

    # Split off: the shipped tiled path, which is what M > GEMV-max does today.
    monkeypatch.setattr(mod, "_SPLIT_ENABLED", False)
    tiled = route()

    # Split on: 8-row slices through the M <= 8 entry point.
    monkeypatch.setattr(mod, "_SPLIT_ENABLED", True)
    monkeypatch.setattr(mod, "_SPLIT_MAX_M", 16)
    split = route()
    manual = torch.cat(
        [_w8a16(a[s:s + 8], w_q, w_s, lut) for s in range(0, m, 8)], dim=0
    )
    assert torch.equal(split, manual), "split route diverged from manual slices"
    assert split.shape == (m, n)
    # The tiled GEMM is a different accumulation order, so it is only required
    # to agree numerically -- if it were bit-identical the route would not be
    # changing anything and this test would be vacuous.
    assert _rel_err(split, _reference_block_w8a16(a, w_q, w_s)) < 1e-5
    assert not torch.equal(split, tiled)

    # Above SPLIT_MAX_M the route must decline and leave the tiled path alone.
    monkeypatch.setattr(mod, "_SPLIT_MAX_M", 8)
    assert torch.equal(route(), tiled)


# ---------------------------------------------------------------------------
# S132 D1-A1: the exact M=16 single-pass arm.  The contract is bitwise (the
# kernel feeds each 8-row group through the same dot2 chain and scale fold as
# the two-launch split, one W pass instead of two), so the gate is torch.equal
# against the manual two-M=8 reference.  The route only engages when BOTH the
# python switch (_MS16_SINGLEPASS) and the kernel-side env
# (VLLM_DCU_FP8_GEMV_MS16, read once per process) are on; when the loaded .so
# predates the arm or the env is off, the one-call route silently serves the
# tiled GEMM (different accumulation order), which this test detects and skips
# rather than passing vacuously.
# ---------------------------------------------------------------------------

S132_MS16_SHAPES = [
    (8704, 5120),  # TP4 production gate_up shard
    (5120, 4352),  # down_proj shard
    (5120, 1536),  # out_proj/o_proj shard
]


def _ms16_arm_engaged(mod, lut):
    """Whether the single-pass arm actually ran (probe via profiler)."""
    torch.manual_seed(0)
    n, k = 384, 1024
    a = torch.randn(16, k, device="cuda", dtype=torch.float16) * 0.5
    w = torch.randn(n, k, device="cuda") * 0.02
    w_q, w_s = _quantize_block(w, torch.float8_e4m3fn, rows_per_group=BLOCK_N)
    torch.cuda.synchronize()
    from torch.profiler import ProfilerActivity, profile
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        mod._fp8_emu_mm_block_w8a16_impl(
            a, w_q, w_s, lut, None, torch.float32, 64, 0, BLOCK_N, BLOCK_K
        )
        torch.cuda.synchronize()
    names = [e.name for e in prof.events() if "ms16" in e.name.lower()]
    return len(names) == 1, names


@pytest.mark.parametrize("n,k", S132_MS16_SHAPES)
def test_ms16_singlepass_is_bitwise_with_split(w8a16_ops, monkeypatch, n, k):
    """S132 A1: one M=16 launch must equal the two-M=8 split, bitwise."""
    from vllm.model_executor.kernels.linear.scaled_mm import (
        gfx906_fp8 as mod,
    )

    monkeypatch.setenv("VLLM_DCU_FP8_GEMV_MS16", "1")
    monkeypatch.setattr(mod, "_MS16_SINGLEPASS", True)
    lut = w8a16_ops(torch.float8_e4m3fn)

    torch.manual_seed(0)
    a = torch.randn(16, k, device="cuda", dtype=torch.float16) * 0.5
    w = torch.randn(n, k, device="cuda") * 0.02
    w_q, w_s = _quantize_block(w, torch.float8_e4m3fn, rows_per_group=BLOCK_N)

    def manual():
        return torch.cat(
            [_w8a16(a[s:s + 8], w_q, w_s, lut) for s in range(0, 16, 8)],
            dim=0,
        )

    def route():
        return mod._fp8_emu_mm_block_w8a16_impl(
            a, w_q, w_s, lut, None, torch.float32, 64, 0, BLOCK_N, BLOCK_K
        )

    engaged, names = _ms16_arm_engaged(mod, lut)
    if not engaged:
        pytest.skip(
            "MS16 single-pass arm not engaged (production .so without the "
            "kernel, or the per-process env gate was already resolved off)"
        )

    one = route()
    ref = manual()
    assert torch.equal(one, ref), (
        "S132 MS16 single-pass diverged from the two-launch split "
        f"(max|d|={(one - ref).abs().max().item():.3e})"
    )
    assert one.shape == (16, n)

    # Route-switch control: with the python switch off and the shipped split
    # on, the route must reproduce the split bitwise (unchanged production
    # behaviour) -- catches a route that ignores the switch.
    monkeypatch.setattr(mod, "_MS16_SINGLEPASS", False)
    monkeypatch.setattr(mod, "_SPLIT_ENABLED", True)
    monkeypatch.setattr(mod, "_SPLIT_MAX_M", 16)
    assert torch.equal(route(), ref), (
        "split route changed while _MS16_SINGLEPASS is off"
    )


# ---------------------------------------------------------------------------
# S133 WP1 R1: the per-shape M=16 route table (VLLM_DCU_FP8_M16_ROUTE).
#
# The adopted entry is the short-K out_proj/o_proj TP4 shard (5120, 1536): a
# stable two-round paired winner for ONE tiled W8A16 launch (one weight pass
# instead of the split's two).  The tiled arm is a different accumulation
# order, so the contract here is numeric agreement with the split reference
# plus a profiler dispatch assertion (exactly one tiled kernel, no stream
# kernel) -- a tolerance alone would let a silently-falling-back route pass.
# ---------------------------------------------------------------------------

S133_M16_ROUTED_SHAPES = [(5120, 1536)]      # out_proj/o_proj TP4 shard
S133_M16_UNROUTED_SHAPES = [(8704, 5120)]    # gate_up shard: split wins


def _route_dispatch_kernels(mod, a, w_q, w_s, lut):
    torch.cuda.synchronize()
    from torch.profiler import ProfilerActivity, profile
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        mod._fp8_emu_mm_block_w8a16_impl(
            a, w_q, w_s, lut, None, torch.float32, 64, 0, BLOCK_N, BLOCK_K
        )
        torch.cuda.synchronize()
    tiled, stream = 0, 0
    for e in prof.events():
        if "fp8_emu_gemm_block_w8a16_kernel" in e.name:
            tiled += 1
        if "fp8_emu_gemv_stream" in e.name:
            stream += 1
    return tiled, stream


@pytest.mark.parametrize("n,k", S133_M16_ROUTED_SHAPES)
def test_m16_route_table_single_dispatch_and_numeric(w8a16_ops, monkeypatch,
                                                     n, k):
    """S133 R1: routed (5120,1536) hits one tiled launch, agrees with split."""
    from vllm.model_executor.kernels.linear.scaled_mm import (
        gfx906_fp8 as mod,
    )

    monkeypatch.setattr(mod, "_M16_ROUTE_ENABLED", True)
    monkeypatch.setattr(mod, "_SPLIT_ENABLED", True)
    monkeypatch.setattr(mod, "_SPLIT_MAX_M", 16)
    lut = w8a16_ops(torch.float8_e4m3fn)

    torch.manual_seed(0)
    a = torch.randn(16, k, device="cuda", dtype=torch.float16) * 0.5
    w = torch.randn(n, k, device="cuda") * 0.02
    w_q, w_s = _quantize_block(w, torch.float8_e4m3fn, rows_per_group=BLOCK_N)

    ref = torch.cat(
        [_w8a16(a[s:s + 8], w_q, w_s, lut) for s in range(0, 16, 8)], dim=0
    )
    routed = mod._fp8_emu_mm_block_w8a16_impl(
        a, w_q, w_s, lut, None, torch.float32, 64, 0, BLOCK_N, BLOCK_K
    )
    assert routed.shape == (16, n)
    assert _rel_err(routed, ref) < 1e-5, (
        "routed tiled output diverged from the split reference"
    )
    # Not bitwise: the route must actually change the accumulation face, else
    # it is a no-op and the paired measurement above does not apply.
    assert not torch.equal(routed, ref)

    tiled, stream = _route_dispatch_kernels(mod, a, w_q, w_s, lut)
    assert tiled == 1 and stream == 0, (
        f"route dispatch evidence wrong: tiled={tiled} stream={stream} "
        "(silent fallback?)"
    )


@pytest.mark.parametrize("n,k", S133_M16_ROUTED_SHAPES)
def test_m16_route_off_keeps_split_bitwise(w8a16_ops, monkeypatch, n, k):
    """Default off: the split route must stay bit-identical to today."""
    from vllm.model_executor.kernels.linear.scaled_mm import (
        gfx906_fp8 as mod,
    )

    monkeypatch.setattr(mod, "_M16_ROUTE_ENABLED", False)
    monkeypatch.setattr(mod, "_SPLIT_ENABLED", True)
    monkeypatch.setattr(mod, "_SPLIT_MAX_M", 16)
    lut = w8a16_ops(torch.float8_e4m3fn)

    torch.manual_seed(0)
    a = torch.randn(16, k, device="cuda", dtype=torch.float16) * 0.5
    w = torch.randn(n, k, device="cuda") * 0.02
    w_q, w_s = _quantize_block(w, torch.float8_e4m3fn, rows_per_group=BLOCK_N)

    ref = torch.cat(
        [_w8a16(a[s:s + 8], w_q, w_s, lut) for s in range(0, 16, 8)], dim=0
    )
    got = mod._fp8_emu_mm_block_w8a16_impl(
        a, w_q, w_s, lut, None, torch.float32, 64, 0, BLOCK_N, BLOCK_K
    )
    assert torch.equal(got, ref), (
        "route-off M=16 output no longer matches the split (production "
        "behaviour changed with the knob off)"
    )


@pytest.mark.parametrize("n,k", S133_M16_UNROUTED_SHAPES)
def test_m16_route_table_miss_falls_back_to_split(w8a16_ops, monkeypatch,
                                                  n, k):
    """Exact-match only: a table miss must keep the split route untouched."""
    from vllm.model_executor.kernels.linear.scaled_mm import (
        gfx906_fp8 as mod,
    )

    monkeypatch.setattr(mod, "_M16_ROUTE_ENABLED", True)
    monkeypatch.setattr(mod, "_SPLIT_ENABLED", True)
    monkeypatch.setattr(mod, "_SPLIT_MAX_M", 16)
    lut = w8a16_ops(torch.float8_e4m3fn)

    torch.manual_seed(0)
    a = torch.randn(16, k, device="cuda", dtype=torch.float16) * 0.5
    w = torch.randn(n, k, device="cuda") * 0.02
    w_q, w_s = _quantize_block(w, torch.float8_e4m3fn, rows_per_group=BLOCK_N)

    ref = torch.cat(
        [_w8a16(a[s:s + 8], w_q, w_s, lut) for s in range(0, 16, 8)], dim=0
    )
    got = mod._fp8_emu_mm_block_w8a16_impl(
        a, w_q, w_s, lut, None, torch.float32, 64, 0, BLOCK_N, BLOCK_K
    )
    assert torch.equal(got, ref), (
        f"unrouted shape ({n},{k}) changed dispatch despite the exact-match "
        "table (extrapolation?)"
    )
    tiled, stream = _route_dispatch_kernels(mod, a, w_q, w_s, lut)
    assert tiled == 0 and stream == 2, (
        f"unrouted shape dispatch changed: tiled={tiled} stream={stream}"
    )


# ---------------------------------------------------------------------------
# S133 R2: the exact M=16 slice512/depth1 single-pass arm
# (VLLM_DCU_FP8_GEMV_MS16_S512; python gate _MS16_S512 in gfx906_fp8.py).
# The kernel is NOT bitwise with the split (half-slice fp32 staging face), so
# the gate is numeric agreement with the split reference plus a dispatch
# assertion: exactly one ms16_s512 kernel and zero split stream launches
# (BUILD-PLAN 2.3: a silent fallback is a failure).  With the production .so
# (which predates the arm) the kernel-side gate resolves against a .so
# without the kernel -- the one-call route then lands on the tiled GEMM,
# which the dispatch assertion detects and skips.
# ---------------------------------------------------------------------------


def _s512_arm_engaged(monkeypatch):
    """Whether the slice512 arm actually ran (probe via profiler)."""
    from vllm.model_executor.kernels.linear.scaled_mm import (
        gfx906_fp8 as mod,
    )
    monkeypatch.setenv("VLLM_DCU_FP8_GEMV_MS16_S512", "1")
    monkeypatch.setattr(mod, "_MS16_S512", True)
    lut = mod._device_lut(torch.float8_e4m3fn, torch.device("cuda"))
    torch.manual_seed(0)
    n, k = 384, 1024
    a = torch.randn(16, k, device="cuda", dtype=torch.float16) * 0.5
    w = torch.randn(n, k, device="cuda") * 0.02
    w_q, w_s = _quantize_block(w, torch.float8_e4m3fn, rows_per_group=BLOCK_N)
    torch.cuda.synchronize()
    from torch.profiler import ProfilerActivity, profile
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        mod._fp8_emu_mm_block_w8a16_impl(
            a, w_q, w_s, lut, None, torch.float32, 64, 0, BLOCK_N, BLOCK_K
        )
        torch.cuda.synchronize()
    names = [e.name for e in prof.events() if "ms16_s512" in e.name]
    return len(names) == 1, names


@pytest.mark.parametrize("n,k", S132_MS16_SHAPES)
def test_ms16_s512_numeric_and_dispatch(w8a16_ops, monkeypatch, n, k):
    """S133 R2: one slice512 launch agrees with the split numerically."""
    from vllm.model_executor.kernels.linear.scaled_mm import (
        gfx906_fp8 as mod,
    )

    engaged, names = _s512_arm_engaged(monkeypatch)
    if not engaged:
        pytest.skip(
            "slice512 arm not engaged (production .so without the kernel, or "
            "the per-process env gate was already resolved off)"
        )
    lut = w8a16_ops(torch.float8_e4m3fn)

    torch.manual_seed(0)
    a = torch.randn(16, k, device="cuda", dtype=torch.float16) * 0.5
    w = torch.randn(n, k, device="cuda") * 0.02
    w_q, w_s = _quantize_block(w, torch.float8_e4m3fn, rows_per_group=BLOCK_N)

    ref = torch.cat(
        [_w8a16(a[s:s + 8], w_q, w_s, lut) for s in range(0, 16, 8)], dim=0
    )
    got = mod._fp8_emu_mm_block_w8a16_impl(
        a, w_q, w_s, lut, None, torch.float32, 64, 0, BLOCK_N, BLOCK_K
    )
    assert got.shape == (16, n)
    err = _rel_err(got, ref)
    assert err < 1e-5, (
        f"slice512 arm diverged from the split (max-rel={err:.3e})"
    )
    assert not torch.equal(got, ref), (
        "slice512 arm is bitwise with the split -- the arm is a no-op and "
        "the numeric gate above is vacuous"
    )
    torch.cuda.synchronize()
    from torch.profiler import ProfilerActivity, profile
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        mod._fp8_emu_mm_block_w8a16_impl(
            a, w_q, w_s, lut, None, torch.float32, 64, 0, BLOCK_N, BLOCK_K
        )
        torch.cuda.synchronize()
    s512 = sum(1 for e in prof.events() if "ms16_s512" in e.name)
    stream = sum(1 for e in prof.events()
                 if "fp8_emu_gemv_stream_block" in e.name
                 and "s512" not in e.name)
    assert s512 == 1 and stream == 0, (
        f"dispatch evidence wrong: s512={s512} stream={stream} (silent "
        "fallback or double dispatch?)"
    )


# ---------------------------------------------------------------------------
# S127: verify-face cfg1 routing on the (16, 32] M window.
#
# The gate is bitwise by contract (same block_k=128 fold window, same fp32
# accumulation order), so every test here compares with `torch.equal` against
# the tile the caller asked for.  A tolerance would let a gate that reached a
# different kernel pass silently.
# ---------------------------------------------------------------------------

S127_VERIFY_SHAPE = (8704, 5120)  # TP4 production gate_up shard, verify M=32


def _verify_route(mod, a, w_q, w_s, lut, cfg=0):
    return mod._fp8_emu_mm_block_w8a16_impl(
        a, w_q, w_s, lut, None, torch.float32, 64, cfg, BLOCK_N, BLOCK_K
    )


def _s127_operands(m, n, k):
    torch.manual_seed(1234)
    a = torch.randn(m, k, device="cuda", dtype=torch.float16) * 0.5
    w = torch.randn(n, k, device="cuda") * 0.02
    w_q, w_s = _quantize_block(w, torch.float8_e4m3fn, rows_per_group=BLOCK_N)
    return a, w_q, w_s


def _verify_gate_off(mod, monkeypatch):
    monkeypatch.setattr(mod, "_SPLIT_ENABLED", False)
    monkeypatch.setattr(mod, "_VERIFY_CFG_ON", False)


@pytest.mark.parametrize("m", [24, 32])
def test_verify_cfg_one_is_bitwise_on_the_gate_up_shape(w8a16_ops, monkeypatch, m):
    """M=32/M=24 on 8704:5120: the gate's cfg1 must be bit-identical to auto.

    cfg1 and cfg2 both fold the per-block scales on the block_k=128 grid and
    keep the fp32 accumulation order, so the router may not introduce a
    numeric difference -- if it does, the gate changed more than the tile.
    """
    from vllm.model_executor.kernels.linear.scaled_mm import gfx906_fp8 as mod

    n, k = S127_VERIFY_SHAPE
    a, w_q, w_s = _s127_operands(m, n, k)
    lut = w8a16_ops(torch.float8_e4m3fn)

    _verify_gate_off(mod, monkeypatch)
    auto = _verify_route(mod, a, w_q, w_s, lut)

    monkeypatch.setattr(mod, "_VERIFY_CFG_ON", True)
    gated = _verify_route(mod, a, w_q, w_s, lut)
    assert torch.equal(gated, auto), "verify gate changed the result"

    # And the gate really did route: cfg1 is what `_verify_cfg` returns here.
    assert mod._verify_cfg(m, n, k, BLOCK_K) == 1


def test_verify_cfg_defaults_off_and_leaves_the_shipped_path(
    w8a16_ops, monkeypatch
):
    """Env 0 (the shipped default) must be a no-op for every shape.

    Pins the rollback contract: with the gate off, the call is byte-for-byte
    the pre-S127 behaviour on both windows (gate_up and a shape the gate would
    never claim).
    """
    from vllm.model_executor.kernels.linear.scaled_mm import gfx906_fp8 as mod

    monkeypatch.setattr(mod, "_VERIFY_CFG_ON", False)
    monkeypatch.setattr(mod, "_SPLIT_ENABLED", False)

    for m, n, k in ((32, 8704, 5120), (32, 3584, 5120)):
        a, w_q, w_s = _s127_operands(m, n, k)
        assert mod._verify_cfg(m, n, k, BLOCK_K) == 0
        # cfg 0 goes to the kernel unchanged.
        lut = w8a16_ops(torch.float8_e4m3fn)
        routed = _verify_route(mod, a, w_q, w_s, lut)
        direct = _w8a16(a, w_q, w_s, lut, cfg=0)
        assert torch.equal(routed, direct)


def test_verify_cfg_declines_outside_its_window(monkeypatch):
    """The gate's refusal branches (M window, N floor, block_k, K grid)."""
    from vllm.model_executor.kernels.linear.scaled_mm import gfx906_fp8 as mod

    monkeypatch.setattr(mod, "_VERIFY_CFG_ON", True)
    # In window.
    assert mod._verify_cfg(32, 8704, 5120, 128) == 1
    assert mod._verify_cfg(17, 6144, 5120, 128) == 1
    # M window is (16, 32]: split/GEMV land at or below 16, prefill above 32.
    assert mod._verify_cfg(16, 8704, 5120, 128) == 0
    assert mod._verify_cfg(8, 8704, 5120, 128) == 0
    assert mod._verify_cfg(33, 8704, 5120, 128) == 0
    # N below 6144 is already cfg1 under the auto rule -> leave it alone.
    assert mod._verify_cfg(32, 3584, 5120, 128) == 0
    # Only the production block quantizer geometry.
    assert mod._verify_cfg(32, 8704, 5120, 64) == 0
    assert mod._verify_cfg(32, 8704, 5000, 128) == 0


def test_verify_cfg_does_not_override_an_explicit_tile(w8a16_ops, monkeypatch):
    """`VLLM_DCU_FP8_PREFILL_CFG` keeps its meaning: only cfg 0 is refined."""
    from vllm.model_executor.kernels.linear.scaled_mm import gfx906_fp8 as mod

    n, k = S127_VERIFY_SHAPE
    a, w_q, w_s = _s127_operands(32, n, k)
    lut = w8a16_ops(torch.float8_e4m3fn)

    monkeypatch.setattr(mod, "_SPLIT_ENABLED", False)
    monkeypatch.setattr(mod, "_VERIFY_CFG_ON", True)
    # 36 maps to cfg2 (BK64) -- the tile the gate would have replaced.
    forced = _verify_route(mod, a, w_q, w_s, lut, cfg=36)
    direct = _w8a16(a, w_q, w_s, lut, cfg=36)
    assert torch.equal(forced, direct), "gate stole the explicit prefill tile"

    # The gated auto path lands on cfg1 instead (bitwise equal by contract,
    # which is why the tile itself is asserted separately above).
    assert mod._verify_cfg(32, n, k, BLOCK_K) == 1
    gated = _verify_route(mod, a, w_q, w_s, lut, cfg=0)
    assert torch.equal(gated, direct)
