# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Guards for the gfx906 dense fp16/bf16 decode GEMV (csrc/rocm/bf16_emu_gemv.cu).

gfx906 has no bf16 arithmetic instruction, so the kernel offers two routes and
this file pins both contracts:

* ``route=1`` (fp32): every bf16 value is widened with a shift (exact) and
  accumulated in fp32 with FMA -- the result must match an fp32 reference to
  within the accumulation order.
* ``route=2`` (fp16 dot2): one `v_dot2_f32_f16` per pair of lanes.  For fp16
  inputs there is no conversion at all, so it is exact modulo the fp32
  accumulation order as well.  For bf16 inputs the operand is *rebased* into
  fp16, whose exponent window is ~30 binades narrower: values below 2^-14 are
  flushed, so this route is only valid for range-checked weights and must
  never produce inf/NaN.

Skipped everywhere except DTK + gfx906.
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
    not _gfx906_stack(), reason="gfx906 only: the emulated GEMV targets gfx906"
)


@pytest.fixture(scope="module")
def gemv():
    import vllm  # noqa: F401

    if not hasattr(torch.ops._rocm_C, "bf16_emu_gemv"):
        pytest.skip("torch.ops._rocm_C.bf16_emu_gemv is not registered")

    def run(x, w, bias=None, route=0, range_safe=False, nthreads=64):
        return torch.ops._rocm_C.bf16_emu_gemv(
            x, w, bias, nthreads, route, range_safe
        )

    return run


def _ulp_rel(out, ref_fp32, tol_ulps=1.5):
    """Max |out - ref| in units of the output dtype's ulp at max|ref|.

    Comparing against the fp32 reference directly would flag the *output
    rounding* (half an ulp for a correctly rounded result) as an error, so the
    kernel is compared against the fp32 reference cast to the output dtype and
    a small ulp count is allowed for the fp32 accumulation order.
    """
    out_dtype = out.dtype
    ref = ref_fp32.to(out_dtype)
    ulp = torch.finfo(out_dtype).eps * ref_fp32.abs().max().clamp_min(1e-30).item()
    err = (out.to(torch.float32) - ref.to(torch.float32)).abs().max().item()
    return err / ulp, out, ref


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("m", [1, 2, 3, 4, 5, 6, 7, 8])
def test_gemv_matches_fp32_reference(gemv, dtype, m):
    """Both routes must reproduce fp32 FMA accumulation of the widened inputs."""
    torch.manual_seed(0)
    k, n = 512, 384
    x = (torch.randn(m, k, device="cuda") * 0.5).to(dtype)
    w = (torch.randn(n, k, device="cuda") * 0.02).to(dtype)
    ref = torch.nn.functional.linear(x.to(torch.float32), w.to(torch.float32))

    for route in (0, 1, 2):
        if route == 2 and dtype == torch.bfloat16:
            continue  # needs the range contract, covered separately below
        out = gemv(x, w, None, route=route)
        ulps, _, _ = _ulp_rel(out, ref)
        assert ulps < 8, f"dtype={dtype} m={m} route={route} err={ulps:.2f} ulp"


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("m", [1, 2, 5, 8])
def test_exactm_uint4_path_matches_reference(gemv, dtype, m, monkeypatch):
    """The S124 exact-M uint4 instances must match the fp32 reference.

    ``VLLM_DCU_BF16_GEMV_EXACTM=1`` is the shipped default; the gate below
    (K = 5120, 16 B aligned operands) is the production shape class, so the
    kernel is expected to take the uint4 path (the fallback dword path is
    pinned bitwise in ``test_unaligned_pointer_falls_back_to_dword_path``).
    """
    monkeypatch.setenv("VLLM_DCU_BF16_GEMV_EXACTM", "1")
    torch.manual_seed(0)
    k, n = 5120, 384
    x = (torch.randn(m, k, device="cuda") * 0.5).to(dtype)
    w = (torch.randn(n, k, device="cuda") * 0.02).to(dtype)
    ref = torch.nn.functional.linear(x.to(torch.float32), w.to(torch.float32))
    out = gemv(x, w, None, route=0)
    ulps, _, _ = _ulp_rel(out, ref)
    assert ulps < 8, f"dtype={dtype} m={m} err={ulps:.2f} ulp"


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_k_not_multiple_of_8_falls_back_to_dword_path(gemv, dtype, monkeypatch):
    """K % 8 != 0 must take the pre-S124 dword path bit for bit.

    The uint4 instances read 8 elements per step, so a K that is not a
    multiple of 8 would either overrun the row or need a tail loop; the gate
    sends every such shape to the old MS-slot kernel.  The assertion is
    therefore equality with the same call under ``EXACTM=0``, not a
    tolerance: both must run the identical kernel.
    """
    torch.manual_seed(0)
    m, k, n = 4, 518, 128  # 518 = 2 * 259: even (K2 exists) but K % 8 == 6
    x = (torch.randn(m, k, device="cuda") * 0.5).to(dtype)
    w = (torch.randn(n, k, device="cuda") * 0.02).to(dtype)
    monkeypatch.setenv("VLLM_DCU_BF16_GEMV_EXACTM", "1")
    gated = gemv(x, w, None, route=0)
    monkeypatch.setenv("VLLM_DCU_BF16_GEMV_EXACTM", "0")
    old = gemv(x, w, None, route=0)
    assert torch.equal(gated, old), "K % 8 != 0 did not fall back to the dword path"


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_unaligned_pointer_falls_back_to_dword_path(gemv, dtype, monkeypatch):
    """A slice whose base is not 16 B aligned must take the dword path.

    ``uint4`` loads require a 16 B address; the torch caching allocator only
    guarantees 512 B for the *allocation*, so a caller can hand the kernel a
    view offset by e.g. 4 half-words (8 B).  Without the pointer half of the
    gate this would be an misaligned 16 B load, so the assertion is bitwise
    equality with the ``EXACTM=0`` result on the same (misaligned) operands.
    """
    torch.manual_seed(0)
    m, k, n, off = 2, 512, 128, 4  # 4 half-words = 8 B: aligned to 8, not to 16
    # Cast *before* slicing: `.to(dtype)` allocates a fresh (512 B aligned)
    # tensor, so a post-cast view would no longer be the misaligned case.
    x_flat = (torch.randn(m * k + 2 * off, device="cuda") * 0.5).to(dtype)
    w_flat = (torch.randn(n * k + 2 * off, device="cuda") * 0.02).to(dtype)
    x = x_flat[off : off + m * k].view(m, k)
    w = w_flat[off : off + n * k].view(n, k)
    assert x.is_contiguous() and w.is_contiguous()
    assert x.data_ptr() % 16 != 0 or w.data_ptr() % 16 != 0
    monkeypatch.setenv("VLLM_DCU_BF16_GEMV_EXACTM", "1")
    gated = gemv(x, w, None, route=0)
    monkeypatch.setenv("VLLM_DCU_BF16_GEMV_EXACTM", "0")
    old = gemv(x, w, None, route=0)
    assert torch.equal(gated, old), "misaligned operands did not fall back"


def test_bf16_fp32_route_is_exact_for_tiny_weights(gemv):
    """The fp32 route must stay exact for weights below fp16's normal range.

    This is the case the fp16 rebase route cannot represent (2^-14 flush), and
    the reason the fp32 route is the default for bf16.
    """
    torch.manual_seed(0)
    m, k, n = 3, 256, 128
    x = (torch.randn(m, k, device="cuda") * 0.5).to(torch.bfloat16)
    w = (torch.randn(n, k, device="cuda") * 1e-4).to(torch.bfloat16)  # sigma < 2^-13
    ref = torch.nn.functional.linear(x.to(torch.float32), w.to(torch.float32))

    out = gemv(x, w, None, route=1)
    ulps, _, _ = _ulp_rel(out, ref)
    assert ulps < 8, f"route=1 lost precision on tiny weights: {ulps:.2f} ulp"


def test_bf16_guarded_rebase_is_finite_but_flushes_tiny_weights(gemv):
    """The guarded rebase route must never overflow, but it *is* lossy.

    fp16's exponent window is ~30 binades narrower than bf16's, so a weight
    distribution whose sigma is below 2^-14 loses its small entries.  This test
    documents that contract: finite output, visibly different from the exact
    result.  (The Python layer therefore keeps bf16 on the fp32 route unless a
    per-row range check justifies the fast path.)
    """
    torch.manual_seed(0)
    m, k, n = 2, 256, 128
    x = (torch.randn(m, k, device="cuda") * 0.5).to(torch.bfloat16)
    w = (torch.randn(n, k, device="cuda") * 1e-4).to(torch.bfloat16)
    ref = torch.nn.functional.linear(x.to(torch.float32), w.to(torch.float32))

    out = gemv(x, w, None, route=2, range_safe=False)
    assert torch.isfinite(out).all()
    ulps, _, _ = _ulp_rel(out, ref)
    assert ulps > 8, "expected the flush to be visible for sigma < 2^-14"


def _range_safe_weights(n, k, lo_exp=-13, hi_exp=3):
    """bf16 weights whose magnitudes all sit inside fp16's normal window.

    Magnitudes are drawn log-uniformly from [2^lo_exp, 2^hi_exp], so every lane
    satisfies the fast rebase path's exponent precondition (e8 in [113, 143]).
    """
    exp = torch.randint(lo_exp, hi_exp + 1, (n, k), device="cuda").float()
    mag = torch.pow(2.0, exp)
    sign = torch.where(torch.rand(n, k, device="cuda") < 0.5, -1.0, 1.0)
    return (sign * mag).to(torch.bfloat16)


def test_bf16_fast_rebase_is_accurate_for_range_checked_weights(gemv):
    """With |w| inside [2^-14, 65504] the packed rebase is exact per lane."""
    torch.manual_seed(0)
    m, k, n = 4, 512, 256
    x = (torch.randn(m, k, device="cuda") * 0.5).to(torch.bfloat16)
    w = _range_safe_weights(n, k)
    ref = torch.nn.functional.linear(x.to(torch.float32), w.to(torch.float32))
    # Range precondition of the fast path: every |w| in [2^-14, 65504].
    assert w.abs().min().item() >= 2.0**-14 and w.abs().max().item() < 65504.0

    fast = gemv(x, w, None, route=2, range_safe=True)
    ulps, _, _ = _ulp_rel(fast, ref)
    assert ulps < 8, f"range-checked rebase lost precision: {ulps:.2f} ulp"
    # The guarded (scalar) conversion must agree on in-range data.
    guarded = gemv(x, w, None, route=2, range_safe=False)
    assert torch.equal(fast, guarded)


def test_bias_is_added_in_output_dtype(gemv):
    torch.manual_seed(0)
    m, k, n = 2, 256, 192
    x = (torch.randn(m, k, device="cuda") * 0.5).to(torch.bfloat16)
    w = (torch.randn(n, k, device="cuda") * 0.02).to(torch.bfloat16)
    bias = (torch.randn(n, device="cuda") * 0.1).to(torch.bfloat16)
    ref = torch.nn.functional.linear(
        x.to(torch.float32), w.to(torch.float32), bias.to(torch.float32)
    )
    out = gemv(x, w, bias, route=0)
    ulps, _, _ = _ulp_rel(out, ref)
    assert ulps < 8, f"bias path error {ulps:.2f} ulp"


@pytest.mark.parametrize("m,k", [(9, 256), (1, 255)])
def test_unsupported_shapes_raise(gemv, m, k):
    x = torch.randn(m, k, device="cuda").to(torch.bfloat16)
    w = torch.randn(64, k, device="cuda").to(torch.bfloat16)
    with pytest.raises(RuntimeError):
        gemv(x, w)


def test_dense_gemm_dispatch_reaches_the_emu_kernel(monkeypatch):
    """The production dispatch must route a decode shape to the emulated GEMV.

    Regression guard for a reachability bug: ``rocm_unquantized_gemm_impl``
    tested the ``n <= 16`` Triton branch *first*, and because upstream
    ``on_gfx9()`` means the CDNA2/CDNA3 parts (gfx90a/gfx942/gfx950) rather
    than "any gfx9" it is False on gfx906 -- so every shape this kernel
    supports was swallowed by the Triton branch and
    ``torch.ops.vllm.bf16_emu_mm`` never ran, even with
    VLLM_DCU_USE_BF16_GEMV=1.  The comparison has to use the same thread count
    the dispatch picks (``_gfx906_gemv_threads``, shape dependent), otherwise
    the two reductions differ in order and the bitwise guard is meaningless.
    """
    import vllm  # noqa: F401
    from vllm.model_executor.layers.utils import (
        _gfx906_gemv_threads,
        rocm_unquantized_gemm_impl,
    )

    monkeypatch.setenv("VLLM_DCU_USE_BF16_GEMV", "1")
    torch.manual_seed(0)
    x = (torch.randn(1, 512, device="cuda") * 0.5).to(torch.bfloat16)
    w = (torch.randn(384, 512, device="cuda") * 0.02).to(torch.bfloat16)

    routed = rocm_unquantized_gemm_impl(x, w)
    direct = torch.ops._rocm_C.bf16_emu_gemv(
        x, w, None, _gfx906_gemv_threads(w.shape[0]), 0, False
    )
    assert torch.equal(routed, direct), "dispatch did not reach bf16_emu_gemv"


def test_dense_gemm_dispatch_is_off_by_default(monkeypatch):
    """An explicit 0 keeps the emulated GEMV out of the path."""
    import vllm  # noqa: F401
    from vllm.model_executor.layers.utils import rocm_unquantized_gemm_impl

    monkeypatch.setenv("VLLM_DCU_USE_BF16_GEMV", "0")
    torch.manual_seed(0)
    x = (torch.randn(1, 512, device="cuda") * 0.5).to(torch.bfloat16)
    w = (torch.randn(384, 512, device="cuda") * 0.02).to(torch.bfloat16)

    routed = rocm_unquantized_gemm_impl(x, w)
    # The off path for this shape is the n<=16 Triton branch.  (The old
    # discriminator -- `routed != torch.ops._rocm_C.bf16_emu_gemv(...)` --
    # stopped discriminating once both paths accumulated in fp32 and rounded
    # to the same dtype: the two results became bit-equal at these shapes.)
    from vllm.model_executor.layers.utils import triton_matmul

    assert torch.equal(routed, triton_matmul(x, w)), (
        "switch off must take the Triton branch, not the emu GEMV"
    )
    assert routed.dtype == x.dtype


def test_gemv_gate_allows_narrow_n_at_verify_width():
    """The A1 rule: N<=64 (in_proj_ba class) is allowed up to the kernel M cap.

    The DFlash2 k=7 verify step calls ``in_proj_ba`` (N=24 per rank) at M=8;
    before the rule change that shape fell through to ``triton_matmul``
    (~188 us/call vs 40.7 us measured for the emulated GEMV, see
    ``tools/dcu/a1_ba_gemv_probe.py``).  M=9 must stay rejected because the
    kernel caps M at 8 (``kMsMax``), and the wider-N cells keep their old
    rules.
    """
    from vllm.model_executor.layers.utils import _gfx906_gemv_shape_ok

    assert _gfx906_gemv_shape_ok(n_tokens=8, n_out=24, dtype=torch.float16)
    assert _gfx906_gemv_shape_ok(n_tokens=4, n_out=24, dtype=torch.bfloat16)
    assert not _gfx906_gemv_shape_ok(n_tokens=9, n_out=24, dtype=torch.float16)
    # unchanged cells
    assert not _gfx906_gemv_shape_ok(n_tokens=8, n_out=1280, dtype=torch.float16)
    assert _gfx906_gemv_shape_ok(n_tokens=2, n_out=62080, dtype=torch.float16)
    assert not _gfx906_gemv_shape_ok(n_tokens=3, n_out=62080, dtype=torch.float16)


def test_dense_gemm_dispatch_reaches_emu_at_ba_verify_shape(monkeypatch):
    """The dispatch must route in_proj_ba's real M=8 shape to the emu GEMV.

    End-to-end guard for the A1 gate change on the production shape
    (N=24, K=5120, fp16 -- gfx906 coerces bf16 models to fp16 at load), using
    the thread count the dispatch picks for this N.
    """
    import vllm  # noqa: F401
    from vllm.model_executor.layers.utils import (
        _gfx906_gemv_threads,
        rocm_unquantized_gemm_impl,
    )

    monkeypatch.setenv("VLLM_DCU_USE_BF16_GEMV", "1")
    torch.manual_seed(0)
    x = (torch.randn(8, 5120, device="cuda") * 0.5).to(torch.float16)
    w = (torch.randn(24, 5120, device="cuda") * 0.02).to(torch.float16)

    routed = rocm_unquantized_gemm_impl(x, w)
    direct = torch.ops._rocm_C.bf16_emu_gemv(
        x, w, None, _gfx906_gemv_threads(w.shape[0]), 0, False
    )
    assert torch.equal(routed, direct), "M=8 narrow-N dispatch missed the emu GEMV"
    assert routed.dtype == torch.float16
