# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Disaggregation helpers used by the SGLang worker.

* :func:`compute_bootstrap_address` — resolve the `(host, port)` pair a
  prefill worker advertises to decode peers from a live `sgl.Engine`.
  Returns `(None, None)` on any failure so callers can degrade gracefully.

* :func:`get_sglang_worker_group_id` — normalize the SGLang multinode
  `dist_init_addr` into a runtime-data key that non-leader workers can use
  to discover the leader endpoint.

* :func:`warmup_prefill_engine` — drive one request per DP rank through
  the disagg path with SGLang's `FAKE_BOOTSTRAP_HOST` so the first real
  request doesn't pay the JIT/CUDA-graph compile cost.
"""

from __future__ import annotations

import asyncio
import logging
import os
from collections.abc import Mapping
from typing import Any, Optional

import sglang as sgl

from dynamo.llm.exceptions import InvalidArgument
from dynamo.sglang.capacity import sglang_dp_layout
from dynamo.sglang.engine_generate import native_generate_payload

# Matches the prior in-tree value. Long enough for the slowest cold-start
# we've seen (TP8 70B with FlashInfer JIT).
_PREFILL_WARMUP_TIMEOUT_S = 1800.0

SGLANG_WORKER_GROUP_ID_KEY = "sglang_worker_group_id"


def validate_disagg_parallel_sampling(request: Mapping[str, Any]) -> None:
    """Reject parallel samples before creating a single-room KV handoff."""
    inner_request = request.get("request", request)
    native_payload = native_generate_payload(inner_request)
    sampling_options = [
        inner_request.get("sampling_options"),
        request.get("sampling_params"),
        {"n": inner_request.get("n")},
    ]
    if native_payload is not None:
        sampling_options.append(native_payload.get("sampling_params"))
    for options in sampling_options:
        if options is None:
            continue
        if not isinstance(options, Mapping):
            raise InvalidArgument(
                "SGLang disaggregated sampling parameters must be an object."
            )
        if options.get("n") not in (None, 1):
            # Prefill produces one bootstrap room. SGLang expands parallel
            # decode samples into independent transfers that cannot all finish.
            raise InvalidArgument(
                "SGLang disaggregated serving supports only n=1. "
                "Use aggregated serving or send separate n=1 requests.",
            )


def _network_address_cls():
    # Deferred to function body so pre-commit test collection can import
    # `_disagg` without the SGLang network helper available.
    from sglang.srt.utils.network import NetworkAddress

    return NetworkAddress


def compute_bootstrap_address(
    engine: sgl.Engine,
) -> tuple[Optional[str], Optional[int]]:
    """Return `(host, port)` for this prefill worker's bootstrap address.

    Returns `(None, None)` when the engine doesn't advertise a
    `disaggregation_bootstrap_port` or when address resolution raises.
    Callers treat `(None, None)` as a soft skip.
    """
    # Deferred to function body so pre-commit test collection can import
    # `_disagg` without sglang installed.
    from sglang.srt.utils.network import NetworkAddress, get_local_ip_auto

    try:
        inner_tm = engine.tokenizer_manager
        bootstrap_port = getattr(
            inner_tm.server_args, "disaggregation_bootstrap_port", None
        )
        if bootstrap_port is None:
            return None, None

        if inner_tm.server_args.dist_init_addr:
            dist_init = NetworkAddress.parse(inner_tm.server_args.dist_init_addr)
            resolved = dist_init.resolved()
            bootstrap_host = (
                NetworkAddress(resolved.host, bootstrap_port)
                .to_host_port_str()
                .rsplit(":", 1)[0]
            )
            logging.info(
                "Resolved bootstrap host '%s' -> '%s' (%s)",
                dist_init.host,
                resolved.host,
                "IPv6" if resolved.is_ipv6 else "IPv4",
            )
        else:
            # SGLANG_HOST_IP overrides auto-detection (use bracketed [addr]
            # for IPv6); falls back to a v4-then-v6 probe.
            local_ip = get_local_ip_auto()
            local_addr = NetworkAddress(local_ip, bootstrap_port)
            bootstrap_host = local_addr.to_host_port_str().rsplit(":", 1)[0]
            logging.info(
                "Using auto-detected local IP: %s (%s)",
                local_ip,
                "IPv6" if local_addr.is_ipv6 else "IPv4",
            )
        return bootstrap_host, bootstrap_port
    except Exception as e:
        logging.warning("Failed to compute bootstrap address: %s", e)
        return None, None


def get_sglang_worker_group_id(server_args) -> Optional[str]:
    """Return the shared SGLang multi-node worker group id."""
    nnodes = getattr(server_args, "nnodes", 1) or 1
    if nnodes <= 1:
        return None

    dist_init_addr = getattr(server_args, "dist_init_addr", None)
    if not dist_init_addr:
        logging.warning(
            "SGLang multi-node worker group id requires dist_init_addr; "
            "falling back to local worker id behavior"
        )
        return None

    try:
        parsed = _network_address_cls().parse(str(dist_init_addr).strip())
        resolved = parsed.resolved()
        return f"dist_init:{resolved.to_tcp()}"
    except Exception as e:
        logging.warning(
            "Failed to normalize SGLang dist_init_addr=%r for worker group id: %s",
            dist_init_addr,
            e,
        )
        return None


# BOOTJIT (12-17): boot runs the out-of-graph step code (admission, page allocation, sampling, speculative
# accept/commit, draft prep) that CUDA-graph capture does not, so its JIT compiles happen before registration.
# Requests use FAKE_BOOTSTRAP_HOST (no KV transfer); DYN_SGLANG_BOOTJIT_WARMUP=0 turns both passes off.
_STAGGER = 5  # output tokens between finishes: more than one verify step commits at accept length ~4


def _bootjit_warmup_on() -> bool:
    return os.environ.get("DYN_SGLANG_BOOTJIT_WARMUP", "1") != "0"


def decode_warmup_plan(
    dp_size: int, per_rank: int, page_size: int
) -> list[list[tuple[int, int, int, float]]]:
    """Waves of (dp_rank, prompt_len, max_new_tokens, start_delay_s) for the disagg decode warmup.

    Drain waves: a wave starts n requests per rank together; outputs _STAGGER tokens apart finish one per step, so
    the rank runs every batch size from n down to n - K (K staggered outputs in one page), then the rest finish
    together. The next wave starts at n - K - 1, until the rank has run every size from per_rank to 1. The last
    wave admits three groups into a running batch, with first-group sizes that differ across ranks.
    Prompt + output <= page_size - 4: a prompt fills no page and at release a request owns no full page. Every
    fourth request ends within 4 tokens of the page end, so its decode allocates a second page; the others end
    at least 20 tokens before it unless their output alone is longer."""
    top = page_size - 8
    k = (top - 1) // _STAGGER
    stag = [_STAGGER * (j + 1) for j in range(k)]

    def req(rank: int, i: int, new: int, delay: float = 0.0) -> tuple:
        span = page_size - 4 if i % 4 == 3 else page_size - 24
        return rank, max(4, span - new), new, delay

    waves, start = [], per_rank
    while start >= 1:
        news = stag[: min(k, start - 1)]
        news += [top] * (start - len(news))
        waves.append([req(rank, i, new) for rank in range(dp_size) for i, new in enumerate(news)])
        start -= k + 1
    mixed = []
    for rank in range(dp_size):
        g1 = min(per_rank, 1 + (5 * rank) % 16)
        g2 = min(16, per_rank - g1)
        for i in range(per_rank):
            mixed.append(req(rank, i, stag[i % k], 0.0 if i < g1 else 0.1 if i < g1 + g2 else 0.2))
    waves.append(mixed)
    return waves


def prefill_warmup_plan(dp_size: int) -> list[list[tuple[int, int, int, float]]]:
    """Prefill shapes the 4-token warmup misses: a 48-token forward (33-64 tokens), then 48 concurrent prompts of
    33-79 tokens per rank (batches whose token totals are not multiples of 16)."""
    return [
        [(rank, 48, 1, 0.0) for rank in range(dp_size)],
        [(rank, 33 + (7 * i) % 47, 1, 0.0) for rank in range(dp_size) for i in range(48)],
    ]


async def _fake_waves(engine: sgl.Engine, bootstrap_port: int, waves: list, room_base: int) -> None:
    """Run each wave's fake-transfer requests concurrently (model-default sampling), one wave after another."""
    from sglang.srt.disaggregation.utils import FAKE_BOOTSTRAP_HOST

    async def _one(room: int, rank: int, prompt_len: int, max_new: int, delay: float) -> None:
        if delay:
            await asyncio.sleep(delay)
        results = await engine.async_generate(
            input_ids=[10 + j % 1000 for j in range(prompt_len)],
            sampling_params={"max_new_tokens": max_new, "ignore_eos": True},
            stream=True,
            bootstrap_host=FAKE_BOOTSTRAP_HOST,
            bootstrap_port=bootstrap_port,
            bootstrap_room=room,
            routed_dp_rank=rank,
        )
        async for _ in results:
            pass

    room = room_base
    for wave in waves:
        await asyncio.gather(*(_one(room + i, *req) for i, req in enumerate(wave)))
        room += len(wave)


async def warmup_decode_engine_disagg(engine: sgl.Engine, bootstrap_port: int) -> None:
    """Run the decode step on every decode DP rank before the worker registers (decode_warmup_plan).

    Fake-transfer requests reach no prefill worker and no KV directory; with prompts under one page the decode
    keeper claims and protects nothing, so every page goes back to SGLang's free lists at release. Raises on
    timeout or failure, like the prefill warmup."""
    server_args = engine.tokenizer_manager.server_args
    dp_size, _ = sglang_dp_layout(server_args)
    per_rank = max(1, (server_args.max_running_requests or 48 * dp_size) // dp_size)
    waves = decode_warmup_plan(dp_size, per_rank, server_args.page_size or 128)
    loop = asyncio.get_running_loop()
    started = loop.time()
    logging.info(
        "BOOTJIT decode warmup starting: %d DP ranks, %d waves, %d requests",
        dp_size, len(waves), sum(len(w) for w in waves),
    )
    await asyncio.wait_for(
        _fake_waves(engine, bootstrap_port, waves, 1 << 62), timeout=_PREFILL_WARMUP_TIMEOUT_S
    )
    logging.info("BOOTJIT decode warmup complete in %.1fs", loop.time() - started)


async def warmup_prefill_engine(engine: sgl.Engine, bootstrap_port: int) -> None:
    """Warm every prefill DP rank through the disagg path.

    Uses SGLang's `FAKE_BOOTSTRAP_HOST` so JIT/CUDA-graph compile happens
    before the first real request. Raises on timeout/failure — an unwarmed
    prefill silently drops production requests.
    """
    from sglang.srt.disaggregation.utils import FAKE_BOOTSTRAP_HOST

    server_args = engine.tokenizer_manager.server_args
    dp_size, _ = sglang_dp_layout(server_args)
    sampling_params = {
        "temperature": 0.0,
        "max_new_tokens": 8,
        "ignore_eos": True,
    }

    async def _warmup_dp_rank(dp_rank: int) -> None:
        results = await engine.async_generate(
            input_ids=[10, 11, 12, 13],
            sampling_params=sampling_params,
            stream=True,
            bootstrap_host=FAKE_BOOTSTRAP_HOST,
            bootstrap_port=bootstrap_port,
            bootstrap_room=dp_rank,
            routed_dp_rank=dp_rank,
        )
        async for _ in results:
            pass

    async def _do_warmup() -> None:
        await asyncio.gather(*(_warmup_dp_rank(i) for i in range(dp_size)))
        if _bootjit_warmup_on():
            await _fake_waves(engine, bootstrap_port, prefill_warmup_plan(dp_size), 1 << 61)

    logging.info("SGLang prefill warmup starting...")
    await asyncio.wait_for(_do_warmup(), timeout=_PREFILL_WARMUP_TIMEOUT_S)
    logging.info("SGLang prefill warmup complete")
