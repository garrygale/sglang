"""--enable-spec-capture: the sink's selection format, the Qwen4 K/V stash and
the model-side wiring (see spec_capture_sink.py)."""

import sys
from types import SimpleNamespace

import pytest
import torch

from sglang.srt.layers.attention.qsa.kernel import torch_expand_qsa_block_indices
from sglang.srt.layers.logits_processor import LogitsProcessorOutput
from sglang.srt.model_executor.forward_mode import CaptureHiddenMode, ForwardMode
from sglang.srt.model_executor.model_runner_components.attention_backend_setup import (
    configure_spec_capture,
)
from sglang.srt.models.qwen4_exp import QsaKvCapture
from sglang.srt.spec_capture_sink import (
    ARTIFACT_KV_KEYS,
    ARTIFACT_KV_VALUES,
    ARTIFACT_TOPK,
    SPEC_CAPTURE_ARTIFACTS,
    SpecCaptureSink,
    compact_qsa_topk,
    spec_capture_tensors,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import published_topology

register_cpu_ci(est_time=3, suite="base-a-test-cpu")

RATIO = 4
TOKEN_TOPK = 2048
BLOCK_TOPK = TOKEN_TOPK // RATIO
TAIL = RATIO - 1


def _selection(positions):
    """The indexer's output for rows whose complete groups are a shuffled
    subset of the budget: up to ``BLOCK_TOPK`` groups in score order, then the
    tail (see ``qsa_fast_topk`` and ``expand_qsa_block_indices``)."""
    blocks = []
    for position in positions:
        groups = torch.randperm((position + 1) // RATIO)[:BLOCK_TOPK]
        pad = torch.full((BLOCK_TOPK - groups.numel(),), -1, dtype=torch.long)
        blocks.append(torch.cat([groups, pad]))
    lengths = torch.tensor([position + 1 for position in positions])
    return (
        torch.stack(blocks),
        torch_expand_qsa_block_indices(
            torch.stack(blocks).to(torch.int32),
            torch.tensor(positions),
            lengths,
            RATIO,
            TOKEN_TOPK,
        ),
    )


POSITIONS = [0, 1, 3, 4, 5, 7, 2046, 2047, 2048, 2051, 4095]


def test_compact_keeps_block_ids_and_tail():
    blocks, expanded = _selection(POSITIONS)
    compact = compact_qsa_topk(expanded, check=True)
    assert compact.dtype == torch.int32
    assert compact.shape == (len(POSITIONS), BLOCK_TOPK + TAIL)
    for row, position in enumerate(POSITIONS):
        # Up to the budget of complete groups, then the query's own partial
        # group (a row past the budget also leaves complete groups unselected).
        tail_start = (position + 1) // RATIO * RATIO
        n_blocks = min(BLOCK_TOPK, tail_start // RATIO)
        expected_blocks = torch.full((BLOCK_TOPK,), -1, dtype=torch.long)
        expected_blocks[:n_blocks] = blocks[row, :n_blocks]
        expected_tail = torch.full((TAIL,), -1, dtype=torch.long)
        tail = torch.arange(tail_start, position + 1)
        expected_tail[: tail.numel()] = tail
        torch.testing.assert_close(
            compact[row].long(), torch.cat([expected_blocks, expected_tail])
        )


def test_compact_names_the_same_tokens():
    _, expanded = _selection(POSITIONS)
    compact = compact_qsa_topk(expanded).long()
    offsets = torch.arange(RATIO)
    tokens = compact[:, :BLOCK_TOPK, None] * RATIO + offsets
    tokens = torch.cat([tokens.flatten(1), compact[:, BLOCK_TOPK:]], dim=1)
    for row, position in enumerate(POSITIONS):
        expected = expanded[row][expanded[row] >= 0].sort().values.long()
        actual = tokens[row][tokens[row] >= 0].sort().values
        torch.testing.assert_close(actual, expected)
        # Below the budget every complete group is selected, and the query
        # row sits in the tail; above it, the budget plus the tail.
        tail_start = (position + 1) // RATIO * RATIO
        tail = min(TAIL, position - tail_start + 1)
        assert actual.numel() == min(BLOCK_TOPK * RATIO, tail_start) + tail


@pytest.mark.parametrize("width", [0, TOKEN_TOPK, TOKEN_TOPK + TAIL + 1])
def test_compact_rejects_other_widths(width):
    with pytest.raises(ValueError, match="selection width"):
        compact_qsa_topk(torch.zeros(3, width, dtype=torch.int32))


def test_check_rejects_a_selection_laid_out_differently():
    _, expanded = _selection([5])
    # The same tokens with the tail's last one parked in the last column
    # instead of right after the group: the strict check names the layout.
    n_valid = int((expanded >= 0).sum())
    parked = torch.full_like(expanded, -1)
    parked[:, : n_valid - 1] = expanded[:, : n_valid - 1]
    parked[:, -1] = expanded[:, n_valid - 1]
    with pytest.raises(RuntimeError, match="not laid out"):
        compact_qsa_topk(parked, check=True)
    assert compact_qsa_topk(expanded, check=True).shape == (1, BLOCK_TOPK + TAIL)
    # Without the check the misread tail is silent.
    assert compact_qsa_topk(parked)[0, BLOCK_TOPK:].tolist()[:2] == [4, -1]


# --- the sink -----------------------------------------------------------------


class _FakeStore:
    def __init__(self):
        self.puts = []
        self.removed = []

    def register_buffer(self, ptr, nbytes):
        pass

    def unregister_buffer(self, ptr):
        pass

    def batch_put_from(self, keys, ptrs, sizes, config):
        self.puts.append((list(keys), list(sizes)))
        return [0] * len(keys)

    def batch_remove(self, keys):
        self.removed.extend(keys)


def _sink_with_fake_store():
    sink = SpecCaptureSink(aux_layer_ids=[2, 6], kv_layer_ids=[3, 7])
    store = _FakeStore()
    sink._connect = lambda: store
    return sink, store


def _sample(spec, **states):
    return spec, states


def test_sink_writes_every_requested_artifact_with_a_batch_dim():
    sink, store = _sink_with_fake_store()
    tokens = 9
    spec = {
        "store_id": "store",
        "sample_id": "sample",
        "gen": 3,
        "features": {
            "aux": "aux",
            "last_hidden": "lh",
            "kv_k": "k",
            "kv_v": "v",
            "topk": "topk",
        },
        "passthrough": [
            {"name": "ids", "data": [1, 2, 3], "shape": [1, 3], "dtype": "int64"}
        ],
    }
    states = {
        "aux": torch.randn(tokens, 8),
        "last_hidden": torch.randn(tokens, 16),
        "kv_k": torch.randn(tokens, 2, 2, 256).to(torch.bfloat16),
        "kv_v": torch.randn(tokens, 2, 2, 256).to(torch.bfloat16),
        "topk": torch.zeros(tokens, 2, 515, dtype=torch.int32),
    }
    (result,) = sink.put_samples([(spec, states)])
    keys, sizes = store.puts[0]
    assert keys == [f"store/sample/g3/{name}" for name in "aux lh k v topk ids".split()]
    assert sizes[0] == tokens * 8 * 4  # float32, with the batch dim
    features = result["features"]
    assert features["aux"] == {"shape": [1, tokens, 8], "dtype": "float32"}
    assert features["lh"] == {"shape": [1, tokens, 16], "dtype": "float32"}
    assert features["k"] == {
        "shape": [1, tokens, 2, 2, 256],
        "dtype": "bfloat16",
    }
    assert features["topk"] == {"shape": [1, tokens, 2, 515], "dtype": "int32"}
    assert features["ids"] == {"shape": [1, 3], "dtype": "int64"}
    assert result["aux_layer_ids"] == [2, 6]
    assert result["kv_layer_ids"] == [3, 7]


def test_sink_reports_an_artifact_the_server_did_not_capture():
    sink, store = _sink_with_fake_store()
    spec = {"store_id": "s", "sample_id": "m", "features": {"kv_k": "k"}}
    with pytest.raises(RuntimeError, match="captured none of it"):
        sink.put_samples([(spec, {"aux": torch.randn(4, 8)})])
    assert not store.puts


def test_sink_single_sample_entry_point():
    sink, store = _sink_with_fake_store()
    spec = {
        "store_id": "s",
        "sample_id": "m",
        "features": {"aux": "aux", "last_hidden": "lh"},
    }
    result = sink.put_sample(
        spec, aux=torch.randn(4, 8), last_hidden=torch.randn(4, 4)
    )
    assert [key.rsplit("/", 1)[-1] for key in store.puts[0][0]] == ["aux", "lh"]
    assert result["features"]["lh"]["shape"] == [1, 4, 4]


def test_spec_capture_tensors_reads_the_artifacts_off_the_output():
    tokens = 5
    kv = {
        ARTIFACT_KV_KEYS: torch.randn(tokens, 2, 2, 256),
        ARTIFACT_KV_VALUES: torch.randn(tokens, 2, 2, 256),
        ARTIFACT_TOPK: torch.zeros(tokens, 2, 515, dtype=torch.int32),
    }
    output = LogitsProcessorOutput(
        next_token_logits=None,
        hidden_states=torch.randn(tokens, 8),
        last_hidden_states=torch.randn(tokens, 4),
        spec_capture_kv=kv,
    )
    tensors = spec_capture_tensors(output, SPEC_CAPTURE_ARTIFACTS)
    assert set(tensors) == set(SPEC_CAPTURE_ARTIFACTS)
    assert tensors[ARTIFACT_KV_KEYS] is kv[ARTIFACT_KV_KEYS]
    # A server without K/V capture: the rest is still read, the K/V left out.
    output.spec_capture_kv = None
    tensors = spec_capture_tensors(output, SPEC_CAPTURE_ARTIFACTS)
    assert set(tensors) == {"aux", "last_hidden"}


# --- the Qwen4 K/V stash -------------------------------------------------------


def _prefill(mode=CaptureHiddenMode.FULL, forward_mode=ForwardMode.EXTEND):
    return SimpleNamespace(forward_mode=forward_mode, capture_hidden_mode=mode)


def _stash_two_layers(capture, rows):
    # Row i is token i of one sequence: position i, the selection of a prefill.
    _, expanded = _selection(list(range(rows)))
    stashed = {}
    for layer_id in capture.layer_ids:
        k = torch.randn(rows, 2, 256).to(torch.bfloat16)
        v = torch.randn(rows, 2, 256).to(torch.bfloat16)
        capture.stash(layer_id, k, v, expanded, _prefill())
        stashed[layer_id] = (k, v)
    return stashed, expanded


def test_collect_stacks_the_layers_in_layer_order():
    capture = QsaKvCapture([7, 3], RATIO, 256)  # named out of order
    rows = 6
    stashed, expanded = _stash_two_layers(capture, rows)
    assert capture.layers  # stashed until the forward collects
    output = capture.collect(
        _prefill(),
        LogitsProcessorOutput(
            next_token_logits=None, hidden_states=torch.randn(rows, 8)
        ),
    )
    kv = output.spec_capture_kv
    assert set(kv) == {ARTIFACT_KV_KEYS, ARTIFACT_KV_VALUES, ARTIFACT_TOPK}
    assert kv[ARTIFACT_KV_KEYS].shape == (rows, 2, 2, 256)
    assert kv[ARTIFACT_TOPK].shape == (rows, 2, BLOCK_TOPK + TAIL)
    torch.testing.assert_close(kv[ARTIFACT_KV_KEYS][:, 0], stashed[3][0])
    torch.testing.assert_close(kv[ARTIFACT_KV_VALUES][:, 1], stashed[7][1])
    torch.testing.assert_close(kv[ARTIFACT_TOPK][:, 1], compact_qsa_topk(expanded))
    # The stash is this forward's only; a clone keeps the attention kernels'
    # in-place work out of it.
    assert not capture.layers
    stashed[3][0].zero_()
    assert kv[ARTIFACT_KV_KEYS][:, 0].abs().sum() > 0


def test_stash_takes_the_npu_prefill_kv_layout():
    # The NPU prefill kernels return [rows, kv_heads * head_dim], the layout
    # the KV pool stores.
    capture = QsaKvCapture([3], RATIO, 256)
    rows = 5
    _, expanded = _selection(list(range(rows)))
    k = torch.randn(rows, 2 * 256).to(torch.bfloat16)
    v = torch.randn(rows, 2 * 256).to(torch.bfloat16)
    capture.stash(3, k, v, expanded, _prefill())
    kv = capture.collect(
        _prefill(),
        LogitsProcessorOutput(
            next_token_logits=None, hidden_states=torch.randn(rows, 8)
        ),
    ).spec_capture_kv
    assert kv[ARTIFACT_KV_KEYS].shape == (rows, 1, 2, 256)
    torch.testing.assert_close(kv[ARTIFACT_KV_KEYS][:, 0], k.view(rows, 2, 256))
    torch.testing.assert_close(kv[ARTIFACT_KV_VALUES][:, 0], v.view(rows, 2, 256))


def test_collect_cuts_dp_padding_rows():
    # MAX_LEN DP padding appends rows without a request; the indexer leaves
    # them out, the K/V projections do not.
    capture = QsaKvCapture([3], RATIO, 4)
    capture.layers[3] = (
        torch.randn(5, 2, 4),
        torch.randn(5, 2, 4),
        torch.zeros(4, BLOCK_TOPK + TAIL, dtype=torch.int32),
    )
    output = capture.collect(_prefill(), LogitsProcessorOutput(next_token_logits=None))
    kv = output.spec_capture_kv
    assert kv[ARTIFACT_KV_KEYS].shape[0] == 4
    assert kv[ARTIFACT_KV_VALUES].shape[0] == 4


def test_stash_skips_forwards_without_full_hidden_state_capture():
    capture = QsaKvCapture([3], RATIO, 4)
    for batch in (
        _prefill(CaptureHiddenMode.LAST),
        _prefill(CaptureHiddenMode.NULL),
        _prefill(CaptureHiddenMode.NULL, ForwardMode.DECODE),
        SimpleNamespace(forward_mode=ForwardMode.EXTEND, capture_hidden_mode=None),
    ):
        capture.stash(3, torch.randn(2, 2, 4), torch.randn(2, 2, 4), None, batch)
    assert not capture.layers
    assert capture.collect(_prefill(), None) is None


def test_stash_needs_the_indexers_selection():
    capture = QsaKvCapture([3], RATIO, 4)
    k, v = torch.randn(2, 2, 4), torch.randn(2, 2, 4)
    with pytest.raises(RuntimeError, match="no selection"):
        capture.stash(3, k, v, None, _prefill())
    with pytest.raises(RuntimeError, match="no selection"):
        capture.stash(3, k, v, torch.zeros(2, 0, dtype=torch.int32), _prefill())
    assert not capture.layers


def test_collect_needs_every_named_layer():
    capture = QsaKvCapture([3, 7], RATIO, 4)
    capture.stash(
        3,
        torch.randn(2, 2, 4),
        torch.randn(2, 2, 4),
        _selection([1])[1],
        _prefill(),
    )
    with pytest.raises(RuntimeError, match=r"\[7\] stashed no K/V"):
        capture.collect(_prefill(), LogitsProcessorOutput(next_token_logits=None))
    assert not capture.layers  # a failed collect does not leak into the next


def test_collect_checks_the_hidden_state_rows():
    capture = QsaKvCapture([3], RATIO, 4)
    capture.stash(
        3,
        torch.randn(3, 2, 4),
        torch.randn(3, 2, 4),
        _selection([2] * 3)[1],
        _prefill(),
    )
    with pytest.raises(RuntimeError, match="selection rows against 2 hidden-state"):
        capture.collect(
            _prefill(),
            LogitsProcessorOutput(
                next_token_logits=None, hidden_states=torch.randn(2, 8)
            ),
        )


# --- model-side wiring ---------------------------------------------------------


class _Model:
    def __init__(self):
        self.calls = []

    def set_spec_capture(self, **options):
        self.calls.append(options)


CAPTURE = dict(
    enable_spec_capture=True,
    spec_capture_method="dflash",
    spec_capture_aux_layer_ids=[2, 6],
    chunked_prefill_size=-1,
)


def test_model_is_left_alone_without_kv_capture():
    model = _Model()
    with published_topology(**CAPTURE):
        configure_spec_capture(model=model, is_draft_worker=False)
    assert model.calls == []


def test_kv_layers_and_hc_last_hidden_reach_the_model():
    model = _Model()
    with published_topology(
        **CAPTURE, spec_capture_kv_layer_ids=[3, 7], spec_capture_last_hidden="hc"
    ):
        configure_spec_capture(model=model, is_draft_worker=False)
    assert model.calls == [dict(kv_layer_ids=[3, 7], last_hidden="hc")]


def test_draft_runner_never_captures():
    model = _Model()
    with published_topology(**CAPTURE, spec_capture_kv_layer_ids=[3]):
        configure_spec_capture(model=model, is_draft_worker=True)
    assert model.calls == []


def test_kv_capture_needs_whole_kv_heads_on_the_writer_rank():
    model = _Model()
    # Plain TP shards the two KV heads over the two ranks.
    with published_topology(**CAPTURE, spec_capture_kv_layer_ids=[3], tp_size=2):
        with pytest.raises(ValueError, match="attention-TP shards the KV heads"):
            configure_spec_capture(model=model, is_draft_worker=False)
    assert model.calls == []


def test_model_without_the_hook_is_rejected():
    with published_topology(**CAPTURE, spec_capture_kv_layer_ids=[3]):
        with pytest.raises(ValueError, match="does not implement"):
            configure_spec_capture(model=object(), is_draft_worker=False)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
