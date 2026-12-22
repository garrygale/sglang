"""--prefill-pad-to-multiple: what it takes to be switched on, and its CLI flag."""

import argparse

import pytest

from sglang.srt.server_args import ServerArgs
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=2, suite="base-a-test-cpu")

ON = dict(prefill_pad_to_multiple=256, chunked_prefill_size=-1, disable_radix_cache=True)


def _resolved(**fields):
    server_args = ServerArgs(model_path="dummy", **fields)
    server_args.resolve_once()
    return server_args


@pytest.mark.parametrize(
    "fields,match",
    [
        (dict(prefill_pad_to_multiple=256), "requires --chunked-prefill-size -1"),
        (
            dict(prefill_pad_to_multiple=256, chunked_prefill_size=-1),
            "requires --disable-radix-cache",
        ),
        (
            dict(prefill_pad_to_multiple=256, chunked_prefill_size=8192),
            "requires --chunked-prefill-size -1",
        ),
        (dict(**{**ON, "prefill_pad_to_multiple": -256}), "must be positive"),
    ],
)
def test_padding_needs_single_pass_prefills_and_no_prefix_cache(fields, match):
    with pytest.raises(ValueError, match=match):
        _resolved(**fields)


def test_the_default_is_off():
    assert _resolved().prefill_pad_to_multiple == 0


def test_cli_flag():
    parser = argparse.ArgumentParser()
    ServerArgs.add_cli_args(parser)
    args = parser.parse_args(
        [
            "--model-path",
            "dummy",
            "--chunked-prefill-size",
            "-1",
            "--disable-radix-cache",
            "--prefill-pad-to-multiple",
            "256",
        ]
    )
    assert args.prefill_pad_to_multiple == 256
