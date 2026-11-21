import torch

from vllm import _custom_ops as ops
from vllm.model_executor.layers.fla.ops import fused_sigmoid_gating as fsg


def test_gfx906_decode_sigmoid_gating_matches_eager_fallback():
    torch.manual_seed(0)
    dtype = torch.float16
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokens, heads, kv_heads, key_dim, value_dim = 5, 2, 4, 8, 3
    q = torch.randn(1, tokens, heads, key_dim, device=device, dtype=dtype)
    k = torch.randn(1, tokens, heads, key_dim, device=device, dtype=dtype)
    v = torch.randn(1, tokens, kv_heads, value_dim, device=device, dtype=dtype)
    a = torch.randn(tokens, kv_heads, device=device, dtype=dtype)
    b = torch.randn(tokens, kv_heads, device=device, dtype=dtype)
    A_log = torch.randn(kv_heads, device=device, dtype=dtype)
    dt_bias = torch.randn(kv_heads, device=device, dtype=dtype)
    initial_state = torch.randn(
        tokens, kv_heads, value_dim, key_dim, device=device, dtype=dtype
    )

    eager_state = initial_state.clone()
    decode_state = initial_state.clone()
    cu_seqlens = torch.arange(tokens + 1, device=device, dtype=torch.int32)
    scale = key_dim**-0.5

    eager_out, eager_final = fsg._fused_sigmoid_gating_delta_rule_update_gfx906_eager(
        A_log=A_log,
        a=a,
        b=b,
        dt_bias=dt_bias,
        q=q,
        k=k,
        v=v,
        beta=1.0,
        threshold=20.0,
        scale=scale,
        initial_state=eager_state,
        inplace_final_state=True,
        cu_seqlens=cu_seqlens,
        ssm_state_indices=None,
        num_accepted_tokens=None,
        use_qk_l2norm_in_kernel=True,
    )
    decode_out, decode_final = fsg._fused_sigmoid_gating_delta_rule_decode_gfx906(
        A_log=A_log,
        a=a,
        b=b,
        dt_bias=dt_bias,
        q=q,
        k=k,
        v=v,
        beta=1.0,
        threshold=20.0,
        scale=scale,
        initial_state=decode_state,
        use_qk_l2norm_in_kernel=True,
    )

    torch.testing.assert_close(decode_out, eager_out, rtol=1e-3, atol=1e-3)
    torch.testing.assert_close(decode_final, eager_final, rtol=1e-3, atol=1e-3)


def test_gfx906_decode_sigmoid_gating_accepts_float32_state():
    torch.manual_seed(0)
    dtype = torch.float16
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokens, heads, kv_heads, key_dim, value_dim = 3, 2, 4, 8, 3
    q = torch.randn(1, tokens, heads, key_dim, device=device, dtype=dtype)
    k = torch.randn(1, tokens, heads, key_dim, device=device, dtype=dtype)
    v = torch.randn(1, tokens, kv_heads, value_dim, device=device, dtype=dtype)
    a = torch.randn(tokens, kv_heads, device=device, dtype=dtype)
    b = torch.randn(tokens, kv_heads, device=device, dtype=dtype)
    A_log = torch.randn(kv_heads, device=device, dtype=dtype)
    dt_bias = torch.randn(kv_heads, device=device, dtype=dtype)
    initial_state = torch.randn(
        tokens,
        kv_heads,
        value_dim,
        key_dim,
        device=device,
        dtype=torch.float32,
    )

    eager_state = initial_state.clone()
    decode_state = initial_state.clone()
    cu_seqlens = torch.arange(tokens + 1, device=device, dtype=torch.int32)
    scale = key_dim**-0.5

    eager_out, eager_final = fsg._fused_sigmoid_gating_delta_rule_update_gfx906_eager(
        A_log=A_log,
        a=a,
        b=b,
        dt_bias=dt_bias,
        q=q,
        k=k,
        v=v,
        beta=1.0,
        threshold=20.0,
        scale=scale,
        initial_state=eager_state,
        inplace_final_state=True,
        cu_seqlens=cu_seqlens,
        ssm_state_indices=None,
        num_accepted_tokens=None,
        use_qk_l2norm_in_kernel=True,
    )
    decode_out, decode_final = fsg._fused_sigmoid_gating_delta_rule_decode_gfx906(
        A_log=A_log,
        a=a,
        b=b,
        dt_bias=dt_bias,
        q=q,
        k=k,
        v=v,
        beta=1.0,
        threshold=20.0,
        scale=scale,
        initial_state=decode_state,
        use_qk_l2norm_in_kernel=True,
    )

    torch.testing.assert_close(decode_out, eager_out, rtol=1e-3, atol=1e-3)
    torch.testing.assert_close(decode_final, eager_final, rtol=1e-3, atol=1e-3)


def test_gfx906_indexed_decode_sigmoid_gating_updates_source_state():
    torch.manual_seed(0)
    dtype = torch.float16
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokens, slots, heads, kv_heads, key_dim, value_dim = 3, 7, 2, 4, 8, 3
    q = torch.randn(1, tokens, heads, key_dim, device=device, dtype=dtype)
    k = torch.randn(1, tokens, heads, key_dim, device=device, dtype=dtype)
    v = torch.randn(1, tokens, kv_heads, value_dim, device=device, dtype=dtype)
    a = torch.randn(tokens, kv_heads, device=device, dtype=dtype)
    b = torch.randn(tokens, kv_heads, device=device, dtype=dtype)
    A_log = torch.randn(kv_heads, device=device, dtype=dtype)
    dt_bias = torch.randn(kv_heads, device=device, dtype=dtype)
    state_indices = torch.tensor([3, 1, 5], device=device, dtype=torch.int32)
    source_state = torch.randn(
        slots,
        kv_heads,
        value_dim,
        key_dim,
        device=device,
        dtype=torch.float32,
    )

    gathered_state = source_state[state_indices].clone()
    direct_state = source_state.clone()
    cu_seqlens = torch.arange(tokens + 1, device=device, dtype=torch.int32)
    scale = key_dim**-0.5

    eager_out, eager_final = fsg._fused_sigmoid_gating_delta_rule_update_gfx906_eager(
        A_log=A_log,
        a=a,
        b=b,
        dt_bias=dt_bias,
        q=q,
        k=k,
        v=v,
        beta=1.0,
        threshold=20.0,
        scale=scale,
        initial_state=gathered_state,
        inplace_final_state=True,
        cu_seqlens=cu_seqlens,
        ssm_state_indices=None,
        num_accepted_tokens=None,
        use_qk_l2norm_in_kernel=True,
    )
    direct_out, direct_final = (
        fsg._fused_sigmoid_gating_delta_rule_indexed_decode_gfx906(
            A_log=A_log,
            a=a,
            b=b,
            dt_bias=dt_bias,
            q=q,
            k=k,
            v=v,
            beta=1.0,
            threshold=20.0,
            scale=scale,
            initial_state=direct_state,
            ssm_state_indices=state_indices,
            use_qk_l2norm_in_kernel=True,
        )
    )

    torch.testing.assert_close(direct_out, eager_out, rtol=1e-3, atol=1e-3)
    torch.testing.assert_close(
        direct_final[state_indices], eager_final, rtol=1e-3, atol=1e-3
    )
    untouched = torch.ones(slots, device=device, dtype=torch.bool)
    untouched[state_indices.long()] = False
    torch.testing.assert_close(direct_final[untouched], source_state[untouched])


def test_gfx906_indexed_decode_sigmoid_gating_updates_kv_cache_state():
    torch.manual_seed(0)
    dtype = torch.float16
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokens, slots, heads, kv_heads, key_dim, value_dim = 3, 7, 2, 4, 8, 3
    q = torch.randn(1, tokens, heads, key_dim, device=device, dtype=dtype)
    k = torch.randn(1, tokens, heads, key_dim, device=device, dtype=dtype)
    v = torch.randn(1, tokens, kv_heads, value_dim, device=device, dtype=dtype)
    a = torch.randn(tokens, kv_heads, device=device, dtype=dtype)
    b = torch.randn(tokens, kv_heads, device=device, dtype=dtype)
    A_log = torch.randn(kv_heads, device=device, dtype=dtype)
    dt_bias = torch.randn(kv_heads, device=device, dtype=dtype)
    state_indices = torch.tensor([3, 1, 5], device=device, dtype=torch.int32)
    cache_state = torch.randn(
        slots,
        kv_heads,
        key_dim,
        value_dim,
        device=device,
        dtype=torch.float32,
    )

    gathered_state = cache_state[state_indices].transpose(-1, -2).contiguous()
    direct_state = cache_state.clone()
    cu_seqlens = torch.arange(tokens + 1, device=device, dtype=torch.int32)
    scale = key_dim**-0.5

    eager_out, eager_final = fsg._fused_sigmoid_gating_delta_rule_update_gfx906_eager(
        A_log=A_log,
        a=a,
        b=b,
        dt_bias=dt_bias,
        q=q,
        k=k,
        v=v,
        beta=1.0,
        threshold=20.0,
        scale=scale,
        initial_state=gathered_state,
        inplace_final_state=True,
        cu_seqlens=cu_seqlens,
        ssm_state_indices=None,
        num_accepted_tokens=None,
        use_qk_l2norm_in_kernel=True,
    )
    direct_out, direct_final = (
        fsg.fused_sigmoid_gating_delta_rule_update_kv_cache_gfx906(
            A_log=A_log,
            a=a,
            b=b,
            dt_bias=dt_bias,
            q=q,
            k=k,
            v=v,
            beta=1.0,
            threshold=20.0,
            scale=scale,
            initial_state=direct_state,
            ssm_state_indices=state_indices,
            use_qk_l2norm_in_kernel=True,
        )
    )

    torch.testing.assert_close(direct_out, eager_out, rtol=1e-3, atol=1e-3)
    torch.testing.assert_close(
        direct_final[state_indices].transpose(-1, -2),
        eager_final,
        rtol=1e-3,
        atol=1e-3,
    )
    untouched = torch.ones(slots, device=device, dtype=torch.bool)
    untouched[state_indices.long()] = False
    torch.testing.assert_close(direct_final[untouched], cache_state[untouched])


def test_gfx906_packed_decode_matches_indexed_decode():
    torch.manual_seed(0)
    dtype = torch.float16
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokens, slots, heads, kv_heads, key_dim, value_dim = 3, 7, 2, 4, 8, 3
    q = torch.randn(1, tokens, heads, key_dim, device=device, dtype=dtype)
    k = torch.randn(1, tokens, heads, key_dim, device=device, dtype=dtype)
    v = torch.randn(1, tokens, kv_heads, value_dim, device=device, dtype=dtype)
    a = torch.randn(tokens, kv_heads, device=device, dtype=dtype)
    b = torch.randn(tokens, kv_heads, device=device, dtype=dtype)
    A_log = torch.randn(kv_heads, device=device, dtype=dtype)
    dt_bias = torch.randn(kv_heads, device=device, dtype=dtype)
    state_indices = torch.tensor([3, 1, 5], device=device, dtype=torch.int32)
    source_state = torch.randn(
        slots,
        kv_heads,
        value_dim,
        key_dim,
        device=device,
        dtype=torch.float32,
    )
    mixed_qkv = torch.cat(
        (
            q.squeeze(0).reshape(tokens, -1),
            k.squeeze(0).reshape(tokens, -1),
            v.squeeze(0).reshape(tokens, -1),
        ),
        dim=-1,
    ).contiguous()
    scale = key_dim**-0.5

    indexed_state = source_state.clone()
    indexed_out, _ = fsg._fused_sigmoid_gating_delta_rule_indexed_decode_gfx906(
        A_log=A_log,
        a=a,
        b=b,
        dt_bias=dt_bias,
        q=q,
        k=k,
        v=v,
        beta=1.0,
        threshold=20.0,
        scale=scale,
        initial_state=indexed_state,
        ssm_state_indices=state_indices,
        use_qk_l2norm_in_kernel=True,
    )

    packed_state = source_state.clone()
    packed_out = torch.empty(
        tokens,
        1,
        kv_heads,
        value_dim,
        device=device,
        dtype=dtype,
    )
    ops.fused_recurrent_gated_delta_rule_gfx906_packed_decode(
        mixed_qkv=mixed_qkv,
        a=a,
        b=b,
        A_log=A_log,
        dt_bias=dt_bias,
        state=packed_state,
        out=packed_out,
        state_indices=state_indices,
        scale=scale,
        use_qk_l2norm_in_kernel=True,
        # Both are required by the op (vllm/_custom_ops.py) and default to
        # False in the layer-level wrapper
        # (vllm/model_executor/layers/fla/ops/fused_recurrent.py), so use the
        # same values here.
        use_tiled_qk_head_mapping=False,
        use_transposed_state=False,
    )

    torch.testing.assert_close(
        packed_out.squeeze(1), indexed_out.squeeze(0), rtol=1e-3, atol=1e-3
    )
    torch.testing.assert_close(packed_state, indexed_state, rtol=1e-3, atol=1e-3)


def _indexed_case(batch, slots, dtype, device, cache_transposed):
    """Build one indexed-decode case for the negative-index contract test."""
    tokens, heads, kv_heads, key_dim, value_dim = batch, 2, 4, 8, 3
    g = torch.Generator(device="cpu").manual_seed(3)
    rnd = lambda *shape: torch.randn(*shape, generator=g).to(device=device, dtype=dtype)
    q = rnd(1, tokens, heads, key_dim)
    k = rnd(1, tokens, heads, key_dim)
    v = rnd(1, tokens, kv_heads, value_dim)
    a = rnd(tokens, kv_heads)
    b = rnd(tokens, kv_heads)
    A_log = rnd(kv_heads)
    dt_bias = rnd(kv_heads)
    state_shape = (
        (slots, kv_heads, value_dim, key_dim)
        if not cache_transposed
        else (slots, kv_heads, key_dim, value_dim)
    )
    state = torch.randn(*state_shape, generator=g).to(device=device, dtype=torch.float32)
    return q, k, v, a, b, A_log, dt_bias, state


def test_gfx906_indexed_decode_ignores_negative_state_indices():
    """S113 WP-4: a -1 slot must mean "no state", not the last slot.

    The kernel contract (csrc/mamba/gfx906_decode_kernels.cu:417-421) is: for a
    negative state index the output row is zero and the state is untouched. The
    python gather/scatter fallback used a bare index_select, which wraps -1 to
    the last slot -- it read that request's state and then overwrote it.
    """
    torch.manual_seed(0)
    dtype = torch.float16
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokens, slots = 3, 7
    q, k, v, a, b, A_log, dt_bias, state = _indexed_case(
        tokens, slots, dtype, device, cache_transposed=False
    )
    state_indices = torch.tensor([3, -1, 5], device=device, dtype=torch.int32)
    before = state.clone()

    # Force the python fallback: the custom op only takes int32 indices, and
    # the fallback is what handles an int64 table (or a missing op).
    out, final = fsg._fused_sigmoid_gating_delta_rule_indexed_decode_gfx906(
        A_log=A_log, a=a, b=b, dt_bias=dt_bias, q=q, k=k, v=v, beta=1.0,
        threshold=20.0, scale=q.shape[-1] ** -0.5, initial_state=state,
        ssm_state_indices=state_indices.long(),
        use_qk_l2norm_in_kernel=True,
    )

    # -1 row: zero output, and the last slot is byte-identical afterwards.
    assert torch.count_nonzero(out[0, 1]) == 0
    torch.testing.assert_close(final[6], before[6], rtol=0.0, atol=0.0)
    # Valid slots did move.
    assert not torch.equal(final[3], before[3])
    assert not torch.equal(final[5], before[5])
    # Untouched slots stay put.
    untouched = torch.ones(slots, device=device, dtype=torch.bool)
    untouched[torch.tensor([3, 5], device=device)] = False
    untouched[6] = False
    torch.testing.assert_close(final[untouched], before[untouched])


def test_gfx906_indexed_decode_kv_cache_ignores_negative_state_indices():
    """S113 WP-4: same contract on the transposed (KV-cache) state variant."""
    torch.manual_seed(0)
    dtype = torch.float16
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokens, slots = 3, 7
    q, k, v, a, b, A_log, dt_bias, state = _indexed_case(
        tokens, slots, dtype, device, cache_transposed=True
    )
    state_indices = torch.tensor([3, -1, 5], device=device, dtype=torch.int32)
    before = state.clone()

    out, final = fsg.fused_sigmoid_gating_delta_rule_update_kv_cache_gfx906(
        A_log=A_log, a=a, b=b, dt_bias=dt_bias, q=q, k=k, v=v, beta=1.0,
        threshold=20.0, scale=q.shape[-1] ** -0.5, initial_state=state,
        ssm_state_indices=state_indices.long(),
        use_qk_l2norm_in_kernel=True,
    )

    assert torch.count_nonzero(out[0, 1]) == 0
    torch.testing.assert_close(final[6], before[6], rtol=0.0, atol=0.0)
    assert not torch.equal(final[3], before[3])
    assert not torch.equal(final[5], before[5])
