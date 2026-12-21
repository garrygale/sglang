# Copyright 2024 SGLang Team
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================
"""Server-side spec-training capture sink (SpecForge DataFlow transport).

Under ``--enable-spec-capture``, a request's ``spec_capture`` dict tells this
sink to write the prefill's captured tensors straight into a Mooncake store
(one hard-pinned object per tensor at ``{store_id}/{sample_id}/g{gen}/{name}``,
raw bytes; shape/dtype travel on the returned spec). Feature tensors never
touch the response path; ``meta_info["spec_capture"]`` returns only keys +
shapes/dtypes. Strategy naming is the client's (the ``features`` mapping); the
server knows only generic artifacts. Self-contained: the scheduler hooks are
one-liners, every capture decision lives here.

Request schema::

    {"store_id", "sample_id", "gen", "replace",  # key namespace / retry policy
     "features": {"aux": <name>, "last_hidden": <name>,  # artifact -> feature
                  "kv_k": <name>, "kv_v": <name>, "topk": <name>},
     "passthrough": [{"name", "data", "shape", "dtype"}]}  # client tensors verbatim

Artifacts, one row per prompt token:

    aux          [T, n_taps * H]  hidden states of --spec-capture-aux-layer-ids
    last_hidden  [T, W]           W = hidden_size after the final norm, or
                                  hc_count * hidden_size with
                                  --spec-capture-last-hidden hc (the streams)
    kv_k, kv_v   [T, L, Hkv, D]   K/V of --spec-capture-kv-layer-ids as written
                                  to the KV pool (QSA targets)
    topk         [T, L, 515] i32  those layers' indexer selection as block ids
                                  + tail (see compact_qsa_topk)

Response (``meta_info["spec_capture"]``): ``{"sample_id", "store_id", "gen",
"aux_layer_ids", "kv_layer_ids", "features": {name: {"shape", "dtype"}}}``.

Environment: ``SGLANG_SPEC_CAPTURE_TIMING=1`` logs the transfer timings;
``SGLANG_SPEC_CAPTURE_MAX_PENDING_BATCHES`` (2) bounds the D2H buffers kept
for in-flight transfers; ``SGLANG_SPEC_CAPTURE_STRICT=1`` reads each captured
selection back to confirm its layout (bring-up; a device sync per layer).

Mooncake connection uses the standard ``MOONCAKE_*`` env vars (see
``MooncakeFeatureStore``).
"""

from __future__ import annotations

import logging
import os
import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor
from typing import Any, Dict, List, Optional, Tuple

import torch

logger = logging.getLogger(__name__)

# torch dtype -> the FeatureSpec dtype string SpecForge's zero-copy get() maps
# back to a torch dtype. Keep in sync with MooncakeFeatureStore._TORCH_DTYPES.
_DTYPE_STR = {
    torch.float32: "float32",
    torch.float64: "float64",
    torch.float16: "float16",
    torch.bfloat16: "bfloat16",
    torch.int64: "int64",
    torch.int32: "int32",
    torch.int16: "int16",
    torch.int8: "int8",
    torch.uint8: "uint8",
    torch.bool: "bool",
}
_STR_DTYPE = {v: k for k, v in _DTYPE_STR.items()}

ARTIFACT_AUX = "aux"
ARTIFACT_LAST_HIDDEN = "last_hidden"
ARTIFACT_KV_KEYS = "kv_k"
ARTIFACT_KV_VALUES = "kv_v"
ARTIFACT_TOPK = "topk"

SPEC_CAPTURE_ARTIFACTS = (
    ARTIFACT_AUX,
    ARTIFACT_LAST_HIDDEN,
    ARTIFACT_KV_KEYS,
    ARTIFACT_KV_VALUES,
    ARTIFACT_TOPK,
)


def compact_qsa_topk(
    topk_indices: torch.Tensor, compress_ratio: int = 4, *, check: bool = False
) -> torch.Tensor:
    """The QSA indexer's selection as block ids plus tail.

    ``topk_indices`` is the QSA expansion's output (``expand_qsa_block_indices``
    and its kernels): int32 ``[rows, token_topk + compress_ratio - 1]`` logical
    token positions. Per row, -1 padding last, come the selected complete
    groups' tokens, ``compress_ratio`` consecutive positions each in score
    order, then the fewer than ``compress_ratio`` tail positions the query
    sees beyond its complete groups (itself included). The result is int32
    ``[rows, block_topk + compress_ratio - 1]``: the ``token // compress_ratio``
    block ids, then the tail, -1 padded.

    ``check`` also reads the rows back to confirm that layout (a device sync;
    for bring-up: ``SGLANG_SPEC_CAPTURE_STRICT=1``).
    """
    if compress_ratio < 2 or topk_indices.ndim != 2:
        raise ValueError(
            f"expected a [rows, tokens] selection and compress_ratio >= 2, got "
            f"{tuple(topk_indices.shape)} and {compress_ratio}"
        )
    tail_width = compress_ratio - 1
    token_topk = topk_indices.shape[1] - tail_width
    if token_topk <= 0 or token_topk % compress_ratio:
        raise ValueError(
            f"selection width {topk_indices.shape[1]} is not token_topk + "
            f"{tail_width} with token_topk divisible by {compress_ratio}"
        )
    block_topk = token_topk // compress_ratio
    tokens = topk_indices.to(torch.int32)
    # The tail is shorter than a group, so of a row's valid entries the whole
    # groups are exactly its selected blocks, from the first column on.
    n_valid = (tokens >= 0).sum(dim=1, dtype=torch.int32)
    n_blocks = torch.div(n_valid, compress_ratio, rounding_mode="floor")
    slot = torch.arange(block_topk, device=tokens.device, dtype=torch.int32)
    firsts = tokens[:, :token_topk:compress_ratio]
    blocks = torch.where(slot < n_blocks[:, None], firsts // compress_ratio, -1)
    tail_index = n_blocks[:, None] * compress_ratio + torch.arange(
        tail_width, device=tokens.device
    )
    in_tail = tail_index < n_valid[:, None]
    tail = torch.where(in_tail, tokens.gather(1, tail_index), -1)
    if check:
        laid_out = ((in_tail == (tail >= 0)).all(dim=1)) & (
            ((firsts >= 0) | (slot >= n_blocks[:, None])).all(dim=1)
        )
        if not bool(laid_out.all()):
            raise RuntimeError(
                "spec-capture: the QSA selection is not laid out as complete "
                "groups, then the tail, then -1 padding"
            )
    return torch.cat([blocks, tail.to(torch.int32)], dim=1)


def spec_capture_tensors(logits_output, artifacts) -> Dict[str, torch.Tensor]:
    """The named artifacts as the tensors a prefill's ``logits_output`` carries.

    A missing artifact is left out; the caller slices per request and the sink
    reports a request that asked for what the server did not capture.
    """
    tensors: Dict[str, torch.Tensor] = {}
    kv = logits_output.spec_capture_kv
    for artifact in artifacts:
        if artifact == ARTIFACT_AUX:
            tensor = logits_output.hidden_states
        elif artifact == ARTIFACT_LAST_HIDDEN:
            tensor = logits_output.last_hidden_states
        else:
            tensor = None if kv is None else kv.get(artifact)
        if tensor is not None:
            tensors[artifact] = tensor
    return tensors


class SpecCaptureSink:
    """Writes captured per-request tensors into Mooncake in SpecForge layout."""

    def __init__(
        self,
        aux_layer_ids: Optional[List[int]] = None,
        kv_layer_ids: Optional[List[int]] = None,
    ) -> None:
        self.aux_layer_ids = list(aux_layer_ids) if aux_layer_ids else None
        self.kv_layer_ids = list(kv_layer_ids) if kv_layer_ids else None
        self._store = None
        self._put_config = None
        self._lock = threading.Lock()
        # One store writer is sufficient: Mooncake already stripes a batched
        # transfer internally.  The executor decouples that host transfer from
        # the scheduler so the next target prefill can run concurrently.
        self._executor = ThreadPoolExecutor(
            max_workers=1,
            thread_name_prefix="spec-capture-batch-put",
        )

    # -- connection ---------------------------------------------------------
    def _connect(self):
        if self._store is not None:
            return self._store
        with self._lock:
            if self._store is not None:
                return self._store
            from mooncake.store import MooncakeDistributedStore, ReplicateConfig

            store = MooncakeDistributedStore()
            global_segment_size = int(
                os.environ.get("MOONCAKE_GLOBAL_SEGMENT_SIZE", 1 << 30)
            )
            local_buffer_size = int(
                os.environ.get("MOONCAKE_LOCAL_BUFFER_SIZE", 1 << 30)
            )
            protocol = os.environ.get("MOONCAKE_PROTOCOL", "tcp")
            # Ascend Mooncake rejects the wildcard location ("location:* is
            # not supported"); skip it in setup() and mount with location="cpu".
            ascend_host = bool(os.environ.get("ASCEND_RT_VISIBLE_DEVICES"))
            segment_to_mount = global_segment_size if ascend_host else 0
            if ascend_host:
                global_segment_size = 0
                local_buffer_size = 0
            rc = store.setup(
                local_hostname=os.environ.get("MOONCAKE_LOCAL_HOSTNAME", "localhost"),
                metadata_server=os.environ.get(
                    "MOONCAKE_METADATA_SERVER", "http://localhost:8080/metadata"
                ),
                global_segment_size=global_segment_size,
                local_buffer_size=local_buffer_size,
                protocol=protocol,
                rdma_devices=os.environ.get("MOONCAKE_RDMA_DEVICES", ""),
                master_server_addr=os.environ.get(
                    "MOONCAKE_MASTER_SERVER_ADDR", "localhost:50051"
                ),
            )
            if rc is not None and int(rc) != 0:
                raise RuntimeError(f"spec-capture mooncake setup failed (status {rc})")
            if segment_to_mount:
                mount = getattr(store, "allocate_and_mount_segment", None)
                if mount is None:
                    raise RuntimeError(
                        "Mooncake build on this Ascend host cannot register a "
                        "wildcard segment and has no allocate_and_mount_segment; "
                        "upgrade mooncake-transfer-engine"
                    )
                result = mount(segment_to_mount, protocol, "cpu")
                mrc = result.get("ret", -1) if isinstance(result, dict) else result
                if mrc is not None and int(mrc) != 0:
                    raise RuntimeError(
                        f"spec-capture mooncake mount segment failed (status {mrc})"
                    )
                logger.info(
                    "spec-capture mooncake segment mounted with location=cpu "
                    "(%d bytes)",
                    segment_to_mount,
                )
            # Hard-pin every object: SpecForge (not Mooncake's LRU) is the
            # lifetime authority — a committed feature must never be evicted
            # before the trainer consumes it.
            cfg = ReplicateConfig()
            cfg.replica_num = 1
            # `with_hard_pin` exists only on newer Mooncake builds; older ROCm
            # sglang images expose only `with_soft_pin`. Map the hard-pin intent
            # onto whatever the installed build supports.
            if hasattr(cfg, "with_hard_pin"):
                cfg.with_hard_pin = True
            elif hasattr(cfg, "with_soft_pin"):
                cfg.with_soft_pin = True
            self._put_config = cfg
            self._store = store
            logger.info("spec-capture mooncake sink connected")
            return store

    # -- key/put primitives (pinned to MooncakeFeatureStore's layout) --------
    @staticmethod
    def _tkey(store_id: str, sample_id: str, gen: int, name: str) -> str:
        return f"{store_id}/{sample_id}/g{gen}/{name}"

    def _remove_quiet(self, key: str) -> None:
        try:
            self._connect().remove(key)
        except Exception:
            pass

    def _remove_many_quiet(self, keys: List[str]) -> None:
        if not keys:
            return
        store = self._connect()
        batch_remove = getattr(store, "batch_remove", None)
        if batch_remove is not None:
            try:
                batch_remove(keys)
                return
            except Exception:
                pass
        for key in keys:
            self._remove_quiet(key)

    # -- the batch entry point ------------------------------------------------
    def submit_samples(
        self,
        samples: List[Tuple[Dict[str, Any], Dict[str, Optional[torch.Tensor]]]],
    ) -> Future[List[Dict[str, Any]]]:
        """Queue one scheduler batch without blocking the scheduler thread."""
        return self._executor.submit(self.put_samples, samples)

    def put_samples(
        self,
        samples: List[Tuple[Dict[str, Any], Dict[str, Optional[torch.Tensor]]]],
    ) -> List[Dict[str, Any]]:
        """Publish a scheduler batch with one native Mooncake batch RPC.

        Each sample is ``(spec, states)``: the request's ``spec_capture`` dict
        and, keyed by artifact name, the per-request ``[T, ...]`` CPU tensors
        the scheduler sliced out of the prefill's capture.

        A capture prefill batch normally finishes many samples together.
        Calling ``put_from`` once per feature object paid dozens of metadata
        and transport round trips per batch on the writer rank and serialized
        the response behind them.
        ``batch_put_from`` preserves the existing per-feature keys and raw
        tensor layout while amortizing that fixed cost across the whole
        scheduler batch.  The response is still emitted only after every
        status succeeds, so refs can never point at incomplete samples.
        """
        if not samples:
            return []

        store = self._connect()
        timing_enabled = os.environ.get("SGLANG_SPEC_CAPTURE_TIMING", "0") == "1"
        started = time.perf_counter()
        keys: List[str] = []
        tensors: List[torch.Tensor] = []
        sizes: List[int] = []
        replace_keys: List[str] = []
        results: List[Dict[str, Any]] = []

        def _stage(
            result_feats: Dict[str, Dict[str, Any]],
            *,
            store_id: str,
            sample_id: str,
            gen: int,
            replace: bool,
            name: str,
            tensor: torch.Tensor,
        ) -> None:
            tensor = tensor.detach().to("cpu").contiguous()
            key = self._tkey(store_id, sample_id, gen, name)
            keys.append(key)
            tensors.append(tensor)
            sizes.append(tensor.element_size() * tensor.numel())
            if replace:
                replace_keys.append(key)
            result_feats[name] = {
                "shape": list(tensor.shape),
                "dtype": _DTYPE_STR.get(
                    tensor.dtype, str(tensor.dtype).replace("torch.", "")
                ),
            }

        for spec, states in samples:
            store_id = str(spec["store_id"])
            sample_id = str(spec["sample_id"])
            gen = int(spec.get("gen", 1))
            replace = bool(spec.get("replace", False))
            features: Dict[str, str] = dict(spec.get("features") or {})
            result_feats: Dict[str, Dict[str, Any]] = {}

            for artifact, feature_name in features.items():
                tensor = (states or {}).get(artifact)
                if tensor is None:
                    raise RuntimeError(
                        f"spec_capture requested {artifact!r} but the server "
                        "captured none of it: launch it with --enable-spec-capture "
                        "and the layer ids / last-hidden mode this feature needs "
                        "(--spec-capture-aux-layer-ids, "
                        "--spec-capture-kv-layer-ids, "
                        "--spec-capture-last-hidden)"
                    )
                _stage(
                    result_feats,
                    store_id=store_id,
                    sample_id=sample_id,
                    gen=gen,
                    replace=replace,
                    name=feature_name,
                    tensor=tensor.unsqueeze(0),
                )
            for item in spec.get("passthrough") or []:
                dtype = _STR_DTYPE.get(str(item.get("dtype", "int64")))
                if dtype is None:
                    raise RuntimeError(
                        f"spec_capture passthrough {item.get('name')!r}: "
                        f"unsupported dtype {item.get('dtype')!r}"
                    )
                tensor = torch.tensor(item["data"], dtype=dtype).reshape(
                    [int(d) for d in item["shape"]]
                )
                _stage(
                    result_feats,
                    store_id=store_id,
                    sample_id=sample_id,
                    gen=gen,
                    replace=replace,
                    name=str(item["name"]),
                    tensor=tensor,
                )
            results.append(
                {
                    "sample_id": sample_id,
                    "store_id": store_id,
                    "gen": gen,
                    "aux_layer_ids": self.aux_layer_ids,
                    "kv_layer_ids": self.kv_layer_ids,
                    "features": result_feats,
                }
            )

        materialize_ms = (time.perf_counter() - started) * 1000.0
        self._remove_many_quiet(replace_keys)
        registered: List[torch.Tensor] = []
        register_started = time.perf_counter()
        try:
            for tensor, nbytes in zip(tensors, sizes):
                try:
                    store.register_buffer(tensor.data_ptr(), nbytes)
                    registered.append(tensor)
                except Exception:
                    pass  # TCP and some Mooncake builds auto-register
            register_ms = (time.perf_counter() - register_started) * 1000.0
            put_started = time.perf_counter()
            batch_put = getattr(store, "batch_put_from", None)
            if batch_put is None:
                statuses = [
                    store.put_from(key, tensor.data_ptr(), nbytes, self._put_config)
                    for key, tensor, nbytes in zip(keys, tensors, sizes)
                ]
            else:
                statuses = batch_put(
                    keys,
                    [tensor.data_ptr() for tensor in tensors],
                    sizes,
                    self._put_config,
                )
            put_ms = (time.perf_counter() - put_started) * 1000.0
        except Exception:
            self._remove_many_quiet(keys)
            raise
        finally:
            for tensor in registered:
                try:
                    store.unregister_buffer(tensor.data_ptr())
                except Exception:
                    pass

        if statuses is None:
            statuses = [0] * len(keys)
        if len(statuses) != len(keys):
            self._remove_many_quiet(keys)
            raise RuntimeError(
                "spec-capture batch_put_from returned "
                f"{len(statuses)} statuses for {len(keys)} keys"
            )
        failed = [
            (key, status)
            for key, status in zip(keys, statuses)
            if status is not None and int(status) < 0
        ]
        if failed:
            self._remove_many_quiet(keys)
            raise RuntimeError(
                "spec-capture batch_put_from failed for "
                f"{len(failed)}/{len(keys)} keys; first={failed[0]}"
            )

        if timing_enabled:
            logger.info(
                "[spec-capture-timing] batch_sink samples=%d objects=%d "
                "bytes=%d materialize_ms=%.3f register_ms=%.3f put_ms=%.3f "
                "total_ms=%.3f",
                len(samples),
                len(keys),
                sum(sizes),
                materialize_ms,
                register_ms,
                put_ms,
                (time.perf_counter() - started) * 1000.0,
            )
        return results

    def put_sample(
        self,
        spec: Dict[str, Any],
        *,
        aux: Optional[torch.Tensor],
        last_hidden: Optional[torch.Tensor],
    ) -> Dict[str, Any]:
        """Write one sample's artifacts; return the meta_info result dict.

        ``aux``/``last_hidden`` are the per-request (L, W) captured tensors,
        stored with a leading batch dim of 1. On any failure the keys already
        written are best-effort removed (no partial sample is consumable).
        """
        # Keep the single-sample entry point for compatibility with tests and
        # callers outside the scheduler; production uses put_samples().
        return self.put_samples(
            [
                (
                    spec,
                    {ARTIFACT_AUX: aux, ARTIFACT_LAST_HIDDEN: last_hidden},
                )
            ]
        )[0]


_SINK: Optional[SpecCaptureSink] = None


def maybe_init_sink(server_args) -> None:
    """Called from Scheduler init when spec capture is on.

    Connection to Mooncake is lazy (first put), so a capture-enabled server
    without a reachable Mooncake master still boots and serves normal traffic.
    The layer ids it reports are the resolved ones (the capture sorts the
    K/V layer ids).
    """
    global _SINK
    if getattr(server_args, "enable_spec_capture", False) and _SINK is None:
        from sglang.srt.arg_groups.model_override_base import resolved_view

        view = resolved_view(server_args)
        _SINK = SpecCaptureSink(
            aux_layer_ids=view.return_aux_hidden_state_layer_ids,
            kv_layer_ids=view.spec_capture_kv_layer_ids,
        )


def get_sink() -> Optional[SpecCaptureSink]:
    return _SINK
