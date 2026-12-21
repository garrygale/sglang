"""--enable-spec-capture: its arguments, and the aux capture they turn on."""

import argparse
import sys

import pytest

from sglang.srt.arg_groups.overrides import resolution_result
from sglang.srt.server_args import ServerArgs
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=2, suite="base-a-test-cpu")

CAPTURE = dict(
    enable_spec_capture=True,
    spec_capture_method="dflash",
    spec_capture_aux_layer_ids=[2, 6],
    chunked_prefill_size=-1,
)


def _resolved(**fields):
    server_args = ServerArgs(model_path="dummy", **fields)
    server_args.resolve_once()
    return server_args


@pytest.mark.parametrize(
    "fields,match",
    [
        (dict(spec_capture_kv_layer_ids=[3]), "requires --enable-spec-capture"),
        (
            dict(enable_spec_capture=True),
            "requires --chunked-prefill-size -1",
        ),
        (
            dict(**CAPTURE, chunked_prefill_size=8192),
            "requires --chunked-prefill-size -1",
        ),
        (dict(**CAPTURE, pp_size=2), "only supports pp_size == 1"),
        (
            dict(**CAPTURE, speculative_draft_model_path="draft"),
            "drop --speculative-draft-model-path",
        ),
        (
            dict(**{**CAPTURE, "spec_capture_method": "dmtp"}),
            "must be one of",
        ),
        (
            dict(**{**CAPTURE, "spec_capture_aux_layer_ids": None}),
            "requires --spec-capture-aux-layer-ids",
        ),
        (
            dict(**CAPTURE, spec_capture_last_hidden="streams"),
            "must be 'final' or 'hc'",
        ),
        (dict(**CAPTURE, spec_capture_kv_layer_ids=[]), "must not be empty"),
        (dict(**CAPTURE, spec_capture_kv_layer_ids=[3, 3]), "must not repeat"),
        (dict(**CAPTURE, spec_capture_kv_layer_ids=[-3]), "must be non-negative"),
    ],
)
def test_invalid_arguments_are_rejected(fields, match):
    with pytest.raises(ValueError, match=match):
        _resolved(**fields)


def test_capture_turns_on_dflash_aux_capture_without_a_draft():
    server_args = _resolved(
        **CAPTURE, spec_capture_kv_layer_ids=[3, 7], spec_capture_last_hidden="hc"
    )
    assert resolution_result(server_args, "aux_hidden_state_capture") == "dflash"
    assert resolution_result(server_args, "speculative_algorithm") is None
    assert resolution_result(server_args, "enable_return_aux_hidden_states")
    assert resolution_result(server_args, "return_aux_hidden_state_layer_ids") == [2, 6]
    assert resolution_result(server_args, "return_hidden_states_mode") == "full"


def test_kv_layer_ids_resolve_in_ascending_order():
    server_args = _resolved(**CAPTURE, spec_capture_kv_layer_ids=[7, 3])
    assert resolution_result(server_args, "spec_capture_kv_layer_ids") == [3, 7]


def test_eagle3_capture_defaults_its_aux_layers():
    server_args = _resolved(
        enable_spec_capture=True, spec_capture_method="eagle3", chunked_prefill_size=-1
    )
    assert resolution_result(server_args, "aux_hidden_state_capture") == "eagle3"
    assert resolution_result(server_args, "return_aux_hidden_state_layer_ids") is None


def test_explicit_hidden_state_mode_is_kept():
    server_args = _resolved(**CAPTURE, return_hidden_states_mode="last")
    assert resolution_result(server_args, "return_hidden_states_mode") == "last"


def test_nothing_changes_without_the_flag():
    server_args = _resolved(chunked_prefill_size=-1)
    assert resolution_result(server_args, "aux_hidden_state_capture") is None
    assert resolution_result(server_args, "speculative_algorithm") is None


def test_cli_flags():
    parser = argparse.ArgumentParser()
    ServerArgs.add_cli_args(parser)
    args = parser.parse_args(
        [
            "--model-path",
            "dummy",
            "--enable-spec-capture",
            "--spec-capture-method",
            "dflash",
            "--spec-capture-aux-layer-ids",
            "2",
            "6",
            "--spec-capture-kv-layer-ids",
            "3",
            "7",
            "--spec-capture-last-hidden",
            "hc",
            "--chunked-prefill-size",
            "-1",
        ]
    )
    server_args = ServerArgs.from_cli_args(args)
    assert server_args.enable_spec_capture
    assert server_args.spec_capture_method == "dflash"
    assert server_args.spec_capture_aux_layer_ids == [2, 6]
    assert server_args.spec_capture_kv_layer_ids == [3, 7]
    assert server_args.spec_capture_last_hidden == "hc"


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
