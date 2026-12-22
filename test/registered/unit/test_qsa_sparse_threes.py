"""--enable-spec-capture: the route a head pair sgl_kernel_npu refuses takes
to the 3:1 kernel (see qwen_sparse_attn_backend.py). The kernel is a stub."""

import sys
import types

import pytest
import torch

from sglang.srt.layers.attention import qwen_sparse_attn_backend as backend
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=2, suite="base-a-test-cpu")

DIM = 256
SCALE = DIM**-0.5
KERNEL_MODULES = (
    "sgl_kernel_npu",
    "sgl_kernel_npu.operators",
    "sgl_kernel_npu.operators.attention",
    "sgl_kernel_npu.implementation",
    "sgl_kernel_npu.implementation.triton",
    "sgl_kernel_npu.implementation.triton.attention",
    "sgl_kernel_npu.implementation.triton.attention.qsa_sparse_attention",
    "sgl_kernel_npu.implementation.triton.attention.qsa_torch_attention",
)


def _attend(query, keys, values, slots, scale, kv_head):
    """Rows of attention over the pool rows each query selects."""
    out = torch.zeros(query.shape, dtype=torch.float32)
    for row in range(query.shape[0]):
        index = slots[row][slots[row] >= 0].long()
        if index.numel():
            scores = (query[row].float() @ keys[index, kv_head].float().T) * scale
            out[row] = torch.softmax(scores, -1) @ values[index, kv_head].float()
    return out


def _install(monkeypatch, *, listed):
    """A kernel entry that takes ``listed`` pairs and refuses the others."""
    calls = []

    def can_run(query, keys, values, slots):
        return (query.shape[1], keys.shape[1]) in listed

    def entry(query, keys, values, slots, scale):
        assert (query.shape[1], keys.shape[1]) in listed, "a refused pair reached the entry"
        calls.append((tuple(query.shape), keys[0, 0, :4].clone()))
        return _attend(query, keys, values, slots, scale, 0)

    def torch_path(query, keys, values, slots, scale):
        calls.append(("torch", tuple(query.shape)))
        per_kv = query.shape[1] // keys.shape[1]
        return torch.cat(
            [
                _attend(query[:, head : head + 1], keys, values, slots, scale, head // per_kv)
                for head in range(query.shape[1])
            ],
            dim=1,
        )

    for name in KERNEL_MODULES:
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    sys.modules[KERNEL_MODULES[2]].qsa_sparse_attention = entry
    sys.modules[KERNEL_MODULES[6]].can_run_sparse_attention = can_run
    sys.modules[KERNEL_MODULES[7]].torch_attention = torch_path
    return calls, torch_path


def _inputs(rows=5, heads=16, kv_heads=2, pool_rows=9):
    generator = torch.Generator().manual_seed(0)
    query = torch.randn(rows, heads, DIM, generator=generator).bfloat16()
    keys = torch.randn(1, pool_rows, kv_heads, DIM, generator=generator).bfloat16()
    values = torch.randn(1, pool_rows, kv_heads, DIM, generator=generator).bfloat16()
    slots = torch.arange(pool_rows, dtype=torch.int32)[None, :].repeat(rows, 1)
    slots[:, -2:] = -1  # two padded entries
    return query, keys, values, slots


LISTED = {(24, 2), (12, 1), (6, 1), (3, 1)}


def test_a_refused_pair_runs_the_kernel_three_query_heads_at_a_time(monkeypatch):
    calls, torch_path = _install(monkeypatch, listed=LISTED)
    query, keys, values, slots = _inputs()
    out = backend._npu_sparse_attention(query, keys, values, slots, SCALE)
    assert out.shape == query.shape
    entry_calls = list(calls)
    torch.testing.assert_close(out, torch_path(query, keys[0], values[0], slots, SCALE))
    # Qwen4-35B-A3B: eight query heads per K/V head, one padded, per K/V head
    assert [shape for shape, _ in entry_calls] == [(5, 3, DIM)] * 6
    # the first three calls read the first K/V head, the rest the second
    assert [token.tolist() for _, token in entry_calls[:3]] == [entry_calls[0][1].tolist()] * 3
    assert [token.tolist() for _, token in entry_calls[3:]] == [entry_calls[3][1].tolist()] * 3
    assert not torch.equal(entry_calls[0][1], entry_calls[3][1])


def test_a_multiple_of_three_needs_no_padding(monkeypatch):
    calls, _ = _install(monkeypatch, listed=LISTED)
    query, keys, values, slots = _inputs(heads=12, kv_heads=2)
    backend._npu_sparse_attention(query, keys, values, slots, SCALE)
    assert [shape for shape, _ in calls] == [(5, 3, DIM)] * 4


def test_the_torch_path_stays_when_the_threes_form_is_refused_too(monkeypatch):
    calls, torch_path = _install(monkeypatch, listed={(24, 2)})
    query, keys, values, slots = _inputs()
    out = backend._npu_sparse_attention(query, keys, values, slots, SCALE)
    assert [call[0] for call in calls] == ["torch"]
    torch.testing.assert_close(out, torch_path(query, keys[0], values[0], slots, SCALE))


def test_a_listed_pair_goes_to_the_entry_once(monkeypatch):
    calls, _ = _install(monkeypatch, listed=LISTED | {(16, 2)})
    query, keys, values, slots = _inputs()
    backend._npu_sparse_attention(query, keys, values, slots, SCALE)
    assert [shape for shape, _ in calls] == [(5, 16, DIM)]


def test_an_empty_batch_never_reaches_the_kernel(monkeypatch):
    calls, _ = _install(monkeypatch, listed=LISTED)
    query, keys, values, slots = _inputs(rows=0)
    out = backend._npu_sparse_attention(query, keys, values, slots, SCALE)
    assert out.shape == (0, 16, DIM) and out.dtype == torch.bfloat16 and not calls


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
