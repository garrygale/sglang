"""--prefill-pad-to-multiple: the request that tops a prefill batch up, when
the scheduler adds it, and what the prefill's result does with it."""

import unittest
from array import array
from contextlib import nullcontext
from dataclasses import MISSING, fields
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from sglang.srt.layers.logits_processor import (
    LogitsProcessorOutput,
    SamplingMaskStatus,
)
from sglang.srt.managers.req import Req
from sglang.srt.managers.req_types import FINISH_LENGTH
from sglang.srt.managers.schedule_batch import ScheduleBatch
from sglang.srt.managers.scheduler import Scheduler
from sglang.srt.managers.scheduler_components.batch_result_processor import (
    SchedulerBatchResultProcessor,
)
from sglang.srt.managers.scheduler_components.prefill_admission import AddReqResult
from sglang.srt.managers.utils import GenerationBatchResult
from sglang.srt.model_executor.forward_mode import CaptureHiddenMode
from sglang.srt.sampling.sampling_params import SamplingParams
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.scheduler_test_utils import release_only_retirer
from sglang.test.test_utils import CustomTestCase, published_topology

register_cpu_ci(est_time=3, suite="base-a-test-cpu")

BRP = "sglang.srt.managers.scheduler_components.batch_result_processor"
RETIRER = "sglang.srt.managers.scheduler_components.request_retirer"


class _Scheduler:
    """What the two padding methods read from a scheduler."""

    prefill_pad_to_multiple = 256
    padding_req_count = 0
    truncation_align_size = None
    tokenizer = None
    model_config = SimpleNamespace(hf_eos_token_id={0}, token_id_vocab_size=151936)
    tree_cache = None
    token_to_kv_pool_allocator = SimpleNamespace(state_slots=None)
    allocatable = 8

    def __init__(self):
        self.dropped = []
        self._make_padding_req = Scheduler._make_padding_req.__get__(self)

    def get_num_allocatable_reqs(self, *args, **kwargs):
        return self.allocatable

    def _drop_unadmitted_match(self, req):
        self.dropped.append(req)


class _Adder:
    """PrefillAdder as the padding sees it: the admitted requests, the token
    budget they left, and add_one_req's verdict."""

    def __init__(self, lengths, rem_input_tokens):
        self.can_run_list = [
            SimpleNamespace(extend_len=n, kv=SimpleNamespace(holds_kv=False))
            for n in lengths
        ]
        self.counted_reqs = list(self.can_run_list)
        self.rem_input_tokens = rem_input_tokens
        self.new_chunked_req = None
        self.verdict = AddReqResult.CONTINUE

    def ceil_paged_tokens(self, n):
        return n

    def add_one_req(self, req, has_chunked_req, truncation_align_size):
        if self.verdict is not AddReqResult.CONTINUE:
            return self.verdict
        req.extend_end = req.prefix_len + len(req.origin_input_ids)
        self.can_run_list.append(req)
        self.rem_input_tokens -= req.extend_len
        return AddReqResult.CONTINUE


def _pad(scheduler, lengths, rem_input_tokens=8192):
    adder = _Adder(lengths, rem_input_tokens)
    Scheduler._pad_prefill_batch(
        scheduler, adder, SimpleNamespace(reqs=[]), defer_cow_slot=False
    )
    return adder


def _holds_row(req, index):
    """What preparing the batch does: the request holds its row and its K/V."""
    req.kv.req_pool_idx = index
    req.kv.kv_committed_len = req.kv.kv_allocated_len = len(req.origin_input_ids)
    return req


def _prefill_only(rid, tokens, **kwargs):
    params = SamplingParams(max_new_tokens=0)
    params.normalize(None)
    return _holds_row(Req(rid, "", array("q", range(100, 100 + tokens)), params, **kwargs), 0)


def _process(reqs):
    """One prefill result over ``reqs`` through the real processor; returns
    the sends and the KV calls, in order."""
    log = []
    streamer = Mock()
    streamer.stream_output.side_effect = lambda sent, *args: log.append(
        ("send", [req.rid for req in sent])
    )
    tree_cache = SimpleNamespace(lease_checkpoint_state_slots=lambda reqs: nullcontext())
    kwargs = dict.fromkeys(
        f.name
        for f in fields(SchedulerBatchResultProcessor)
        if f.init and f.default is MISSING
    )
    kwargs.update(
        is_generation=True,
        model_config=SimpleNamespace(
            think_end_ids=None,
            think_end_lookahead_id=None,
            self_opened_think_start_ids=None,
            think_start_ids=None,
            think_implicit_end_ids=None,
            request_selectable_think_end_id_sequences=None,
        ),
        token_to_kv_pool_allocator=Mock(),
        tree_cache=tree_cache,
        hisparse_coordinator=None,
        request_retirer=release_only_retirer(tree_cache=Mock()),
        output_streamer=streamer,
        beam_coordinator=Mock(),
        metrics_reporter=Mock(num_generated_tokens=0, forward_ct_decode=0),
        still_in_batch=lambda req: True,
    )
    batch = ScheduleBatch(
        reqs=reqs,
        spec_algorithm=SpeculativeAlgorithm.NONE,
        return_hidden_states=any(req.return_hidden_states for req in reqs),
        return_hidden_states_mode=max(req.return_hidden_states_mode for req in reqs),
    )
    # Row i of the forward carries row value i, so a capture slice that
    # reached into the padding would show it.
    lengths = [len(req.origin_input_ids) for req in reqs]
    result = GenerationBatchResult(
        logits_output=LogitsProcessorOutput(
            next_token_logits=None,
            next_token_sampling_mask_status=[SamplingMaskStatus.OVERFLOW] * len(reqs),
            hidden_states=torch.arange(sum(lengths), dtype=torch.float32)[:, None].expand(
                sum(lengths), 4
            ),
        ),
        next_token_ids=torch.tensor([7 + i for i in range(len(reqs))]),
        extend_input_len_per_req=lengths,
    )
    with (
        published_topology(),
        patch(
            f"{RETIRER}.release_kv_cache",
            lambda req, tree, *, checkpoint: log.append(("release", req.rid, checkpoint)),
        ),
        patch(f"{BRP}.checkpoint_kv_cache", lambda req, tree: None),
        patch(f"{BRP}.get_memory", lambda: SimpleNamespace(enable_hisparse=False)),
        patch.object(SchedulerBatchResultProcessor, "_mamba_prefix_cache_update"),
    ):
        SchedulerBatchResultProcessor(**kwargs).process_batch_result_prefill(batch, result)
    return log


class TestPaddingRequest(unittest.TestCase):
    def setUp(self):
        self.scheduler = _Scheduler()

    def test_it_is_a_prefill_only_request_of_token_zero(self):
        req = Scheduler._make_padding_req(self.scheduler, 216)
        self.assertEqual(list(req.origin_input_ids), [0] * 216)
        self.assertEqual(len(req.origin_input_ids), 216)
        self.assertTrue(req.is_padding)
        self.assertEqual(req.rid, "prefill-padding-1")
        self.assertEqual(Scheduler._make_padding_req(self.scheduler, 1).rid, "prefill-padding-2")

    def test_it_is_prepared_as_the_tokenizer_manager_prepares_a_client_request(self):
        req = Scheduler._make_padding_req(self.scheduler, 216)
        self.assertEqual(req.sampling_params.max_new_tokens, 0)
        self.assertTrue(req.sampling_params.is_normalized)
        # Input logprobs are skipped; the DP sync counts one scored token per
        # request only then.
        self.assertEqual(req.logprob_start_len, 216)

    def test_it_finishes_on_its_first_sampled_token(self):
        req = Scheduler._make_padding_req(self.scheduler, 216)
        with published_topology():
            self.assertTrue(req.is_prefill_only)
        req.output_ids.append(5)
        req.update_finish_state()
        self.assertTrue(req.finished())
        self.assertIsInstance(req.finished_reason, FINISH_LENGTH)


class TestPadPrefillBatch(unittest.TestCase):
    def setUp(self):
        self.scheduler = _Scheduler()

    def test_it_tops_the_rows_up_to_the_next_multiple(self):
        adder = _pad(self.scheduler, [2600])
        padding = adder.can_run_list[-1]
        self.assertTrue(padding.is_padding)
        self.assertEqual(padding.extend_len, 216)

    def test_it_leaves_a_batch_whose_rows_already_are_a_multiple(self):
        self.assertEqual(len(_pad(self.scheduler, [512, 256]).can_run_list), 2)

    def test_it_waits_while_a_chunk_is_in_flight(self):
        adder = _Adder([2600], 8192)
        adder.new_chunked_req = object()
        Scheduler._pad_prefill_batch(
            self.scheduler, adder, SimpleNamespace(reqs=[]), defer_cow_slot=False
        )
        self.assertEqual(len(adder.can_run_list), 1)

    def test_it_needs_a_request_row_beyond_the_admitted_requests(self):
        self.scheduler.allocatable = 2
        self.assertEqual(len(_pad(self.scheduler, [1000, 1000]).can_run_list), 2)
        self.scheduler.allocatable = 3
        self.assertEqual(len(_pad(self.scheduler, [1000, 1000]).can_run_list), 3)

    def test_the_padding_is_admitted_after_the_requests_used_the_budget(self):
        adder = _pad(self.scheduler, [8000], rem_input_tokens=192)
        self.assertEqual(adder.can_run_list[-1].extend_len, 192)

    def test_a_refused_padding_leaves_no_trace(self):
        # Its cache match may have taken a state slot already.
        self.scheduler.token_to_kv_pool_allocator = SimpleNamespace(state_slots=[0])
        adder = _Adder([2600], 8192)
        adder.verdict = AddReqResult.OTHER
        Scheduler._pad_prefill_batch(
            self.scheduler, adder, SimpleNamespace(reqs=[]), defer_cow_slot=False
        )
        self.assertEqual(len(adder.can_run_list), 1)
        self.assertEqual(len(self.scheduler.dropped), 1)


class TestPrefillResult(unittest.TestCase):
    def test_the_padding_is_released_and_never_sent(self):
        padding = _holds_row(_pad(_Scheduler(), [12]).can_run_list[-1], 1)
        log = _process([_prefill_only("r0", 12), padding])
        self.assertEqual(
            log,
            [
                ("send", ["r0"]),
                ("release", "r0", True),
                ("release", "prefill-padding-1", True),
            ],
        )

    def test_the_padding_rows_stay_out_of_the_capture(self):
        capture = _prefill_only(
            "r0", 12, return_hidden_states="full", spec_capture={"features": {"aux": "aux"}}
        )
        padding = _holds_row(_pad(_Scheduler(), [12]).can_run_list[-1], 1)
        _process([capture, padding])
        # Rows 12 on belong to the padding and carry other values.
        (aux,) = capture.spec_capture_states["aux"]
        self.assertTrue(torch.equal(aux[:, 0], torch.arange(12, dtype=torch.float32)))
        self.assertEqual(padding.spec_capture_states, {})


if __name__ == "__main__":
    unittest.main()
