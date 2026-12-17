# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for SGLang disaggregated serving helpers."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

pytest.importorskip("sglang", reason="sglang not installed in this container")

from sglang.srt.disaggregation.utils import FAKE_BOOTSTRAP_HOST  # noqa: E402

from dynamo.sglang._disagg import (  # noqa: E402
    decode_warmup_plan,
    warmup_decode_engine_disagg,
    warmup_prefill_engine,
)

pytestmark = [
    pytest.mark.unit,
    pytest.mark.sglang,
    pytest.mark.gpu_0,
    pytest.mark.pre_merge,
]


@pytest.mark.asyncio
async def test_prefill_warmup_covers_every_dp_rank(monkeypatch):
    monkeypatch.setenv("DYN_SGLANG_BOOTJIT_WARMUP", "0")
    calls = []
    consumed_dp_ranks = []

    async def async_generate(**kwargs):
        calls.append(kwargs)

        async def results():
            dp_rank = kwargs["routed_dp_rank"]
            consumed_dp_ranks.append(dp_rank)
            yield {"meta_info": {"dp_rank": dp_rank}}

        return results()

    engine = SimpleNamespace(
        async_generate=async_generate,
        tokenizer_manager=SimpleNamespace(server_args=SimpleNamespace(dp_size=8)),
    )

    await warmup_prefill_engine(engine, bootstrap_port=8998)

    assert len(calls) == 8
    calls.sort(key=lambda call: call["routed_dp_rank"])
    for dp_rank, call in enumerate(calls):
        assert call["input_ids"] == [10, 11, 12, 13]
        assert call["bootstrap_host"] == FAKE_BOOTSTRAP_HOST
        assert call["bootstrap_port"] == 8998
        assert call["bootstrap_room"] == dp_rank
        assert call["routed_dp_rank"] == dp_rank
    assert sorted(consumed_dp_ranks) == list(range(8))


def _recording_engine(server_args):
    calls = []

    async def async_generate(**kwargs):
        calls.append(kwargs)

        async def results():
            yield {"meta_info": {"dp_rank": kwargs["routed_dp_rank"]}}
            kwargs["consumed"] = True

        return results()

    return SimpleNamespace(
        async_generate=async_generate,
        tokenizer_manager=SimpleNamespace(server_args=server_args),
    ), calls


@pytest.mark.asyncio
async def test_prefill_warmup_shapes_pass():
    engine, calls = _recording_engine(SimpleNamespace(dp_size=2))

    await warmup_prefill_engine(engine, bootstrap_port=8998)

    shapes = calls[2:]
    assert len(shapes) == 2 + 2 * 48
    assert {len(c["input_ids"]) for c in shapes[:2]} == {48}
    assert all(33 <= len(c["input_ids"]) <= 79 for c in shapes[2:])
    assert all(c["bootstrap_host"] == FAKE_BOOTSTRAP_HOST for c in shapes)
    assert all("temperature" not in c["sampling_params"] for c in shapes)
    assert len({c["bootstrap_room"] for c in calls}) == len(calls)
    assert all(c.get("consumed") for c in calls)


def test_decode_warmup_plan_runs_every_batch_size():
    page, per_rank = 128, 48
    waves = decode_warmup_plan(2, per_rank, page)
    reqs = [r for w in waves for r in w]
    assert all(p < page and p + n <= page - 4 for _, p, n, _ in reqs)
    assert any(p + n == page - 4 for _, p, n, _ in reqs)
    assert all(sum(1 for r in w if r[0] == 1) <= per_rank for w in waves)
    seen = set()
    for wave in waves[:-1]:  # drain waves: one batch, the same tokens per step
        for step in (4, 5):
            left = sorted(n for rank, _, n, _ in wave if rank == 0)
            done = 0
            while left:
                seen.add(len(left))
                done += step
                left = [n for n in left if n > done]
    assert seen == set(range(1, per_rank + 1))


@pytest.mark.asyncio
async def test_decode_warmup_reaches_every_rank():
    args = SimpleNamespace(attn_dp_size=4, max_running_requests=32, page_size=128)
    engine, calls = _recording_engine(args)

    await warmup_decode_engine_disagg(engine, bootstrap_port=8998)

    waves = decode_warmup_plan(4, 8, 128)
    assert len(calls) == sum(len(w) for w in waves)
    assert {c["routed_dp_rank"] for c in calls} == set(range(4))
    assert all(c["bootstrap_host"] == FAKE_BOOTSTRAP_HOST for c in calls)
    assert all(set(c["sampling_params"]) == {"max_new_tokens", "ignore_eos"} for c in calls)
    rooms = [c["bootstrap_room"] for c in calls]
    assert len(set(rooms)) == len(rooms) and min(rooms) >= 1 << 62
    assert all(c.get("consumed") for c in calls)
