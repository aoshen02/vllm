# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from vllm.distributed.aux_output_connector.connector import (
    AuxOutputConnectorMetadata,
    ObjectAuxOutputSchedulerConnector,
)
from vllm.distributed.aux_output_connector.fields import (
    HIDDEN_STATES,
    FieldCaptureContext,
    snapshot_field_tensor,
)
from vllm.distributed.aux_output_connector.worker import (
    ObjectAuxOutputWorkerConnector,
    PendingAuxOutput,
)
from vllm.exceptions import VLLMValidationError
from vllm.sampling_params import SamplingParams
from vllm.v1.request import RequestStatus


def _fake_kv_mgr(block_size=16, hash_block_size=16, enable_partial=False):
    grp = SimpleNamespace(block_size=block_size, prefix_replay_tokens=0)
    kv_cfg = SimpleNamespace(kv_cache_groups=[grp], num_blocks=256)
    return SimpleNamespace(
        enable_caching=True,
        enable_partial_hash_hits=enable_partial,
        kv_cache_config=kv_cfg,
        block_size=block_size,
        hash_block_size=hash_block_size,
        has_cached_block=lambda h, g: True,
    )


def _make_obj_conn(block_size=16, hash_block_size=16, enable_partial=False):
    km = _fake_kv_mgr(
        block_size=block_size,
        hash_block_size=hash_block_size,
        enable_partial=enable_partial,
    )
    c = ObjectAuxOutputSchedulerConnector.__new__(ObjectAuxOutputSchedulerConnector)
    c._kv_cache_manager = km
    c._block_size = block_size
    c._hash_block_size = hash_block_size
    c._group_id = 0
    c._has_downward_closed_group = True
    c._generation = 0
    c._finished_requests = {}
    c._object_size = hash_block_size if enable_partial else block_size
    c._key_prefix = "pfx"
    c._has_external_kv = False
    c._requests = {}
    c._runs = []
    c._run_starts = {}
    c._writes = {}
    c._dropped = set()
    c._unwritten = set()
    c._unwritten_enclosing = {}
    c._unwritten_prune_limit = 0
    return c


def _fake_req(
    req_id: str,
    num_prompt: int,
    *,
    num_computed: int = 0,
    num_tokens: int | None = None,
    block_hashes: list[bytes] | None = None,
    aux_prompt_start: int = 0,
    finished: bool = False,
):
    nt = num_tokens if num_tokens is not None else num_prompt + 1
    sp = SamplingParams(aux_prompt_start=aux_prompt_start)
    return SimpleNamespace(
        request_id=req_id,
        num_prompt_tokens=num_prompt,
        num_computed_tokens=num_computed,
        num_tokens=nt,
        num_output_tokens=max(0, nt - num_prompt),
        num_in_flight_tokens=0,
        num_stale_output_tokens=0,
        block_hashes=list(block_hashes or []),
        sampling_params=sp,
        cache_salt="s0",
        status=(
            RequestStatus.FINISHED_LENGTH_CAPPED if finished else RequestStatus.RUNNING
        ),
        is_finished=lambda: finished,
    )


def test_sampling_params_aux_prompt_start_alias_and_conflict():
    sp1 = SamplingParams(aux_prompt_start=64)
    assert sp1.aux_prompt_start == 64 and sp1.routed_experts_prompt_start == 64

    sp2 = SamplingParams(routed_experts_prompt_start=32)
    assert sp2.aux_prompt_start == 32 and sp2.routed_experts_prompt_start == 32

    sp3 = SamplingParams(aux_prompt_start=48, routed_experts_prompt_start=48)
    assert sp3.aux_prompt_start == 48

    with pytest.raises(VLLMValidationError, match="must match"):
        SamplingParams(aux_prompt_start=64, routed_experts_prompt_start=32)

    with pytest.raises(VLLMValidationError, match="non-negative integer"):
        SamplingParams(aux_prompt_start=-1)


def test_unwritten_marks_skipped_blocks_while_grpo_siblings_still_hit_kv():
    c = _make_obj_conn(block_size=16)
    h = [bytes([i + 1]) * 8 for i in range(4)]  # 64 tokens
    req_a = _fake_req("a", 64, block_hashes=h, aux_prompt_start=48)
    c.request_admitted(req_a)
    c._start_run(req_a)

    assert c._run_starts == {"a": 48}
    assert h[:3] == [x for x in h if x in c._unwritten]

    # GRPO sibling with the same aux_prompt_start=48 still hits full prefix!
    req_grpo = _fake_req("grpo_sib", 64, block_hashes=h, aux_prompt_start=48)
    assert c.max_cache_hit(req_grpo) == 64

    # Mixed sibling requesting aux_prompt_start=0 is safely capped at 0 to recompute.
    req_full = _fake_req("full_sib", 64, block_hashes=h, aux_prompt_start=0)
    assert c.max_cache_hit(req_full) == 0


def test_hybrid_partial_hash_unwritten_enclosing_and_reset():
    c = _make_obj_conn(block_size=32, hash_block_size=16, enable_partial=True)
    h = [bytes([i + 10]) * 8 for i in range(4)]
    # Lookahead delays h[1] at start_run; aux_prompt_start=32 skips [0, 32).
    req = _fake_req("hyb", 32, num_tokens=49, block_hashes=[h[0]], aux_prompt_start=32)
    c._start_run(req)
    assert h[0] in c._unwritten and c._unwritten_enclosing[h[0]] is None

    req.block_hashes.extend([h[1], h[2]])
    req.num_computed_tokens = 48
    req.is_finished = lambda: True
    req.status = RequestStatus.FINISHED_LENGTH_CAPPED
    c.request_finished(req)
    assert h[1] in c._unwritten
    assert c._unwritten_enclosing[h[0]] == h[1]

    # Prefix cache reset clears unwritten & resets active watermarks.
    req2 = _fake_req("r2", 32, block_hashes=h[:2], aux_prompt_start=32)
    c._start_run(req2)
    c.reset(clear_dropped=True)
    assert not c._unwritten
    assert c._requests["r2"].unwritten_marked == 0
    assert c._requests["r2"].unwritten_end == 0


def test_worker_plan_row_selection_skips_pre_d2h_and_prunes_steady_decode():
    wc = ObjectAuxOutputWorkerConnector.__new__(ObjectAuxOutputWorkerConnector)
    wc._run_starts = None
    wc._run_starts_generation = 0
    meta = AuxOutputConnectorMetadata(
        generation=0,
        requests={},
        block_hashes={},
        finished_requests=(),
        object_runs=["r0", "r1"],
        object_block_size=16,
        object_run_starts={"r0": 32},
    )
    wc._update_run_starts(meta)
    assert wc._run_starts == {"r0": 32}

    # Chunk 1: r0=[0, 16) completely skipped; r1=[0, 8) kept -> slice(16, 24).
    idx, adj_s, adj_q, kept = wc._plan_row_selection(
        ["r0", "r1"],
        np.array([0, 0], dtype=np.int32),
        np.array([0, 16, 24], dtype=np.int32),
    )
    assert idx == slice(16, 24) and kept == 8
    assert adj_q.tolist() == [0, 0, 8]

    # Field snapshot respects row_indices slice pre-D2H.
    hs = torch.arange(24 * 4, dtype=torch.bfloat16).view(24, 4)
    snap, _ = snapshot_field_tensor(HIDDEN_STATES, hs, 24, row_indices=idx)
    assert snap.shape == (8, 4)
    assert torch.equal(snap.view(torch.bfloat16), hs[16:24])

    # PendingAuxOutput.kept_slices handles zero-row trimmed request cleanly.
    p = PendingAuxOutput(
        connector=wc,
        request_ids=["r0", "r1"],
        token_starts=adj_s,
        query_start_loc=adj_q,
        num_sampled=np.array([0, 1]),
        num_rejected=np.array([0, 0]),
        trimmed=True,
    )
    assert [s for _, _, _, _, s in p.kept_slices()] == [slice(0, 0), slice(0, 8)]

    # Steady-state decode past 32 prunes r0 -> zero-overhead row_indices=None fast path.
    idx2, _, _, kept2 = wc._plan_row_selection(
        ["r0", "r1"],
        np.array([32, 8], dtype=np.int32),
        np.array([0, 1, 2], dtype=np.int32),
    )
    assert idx2 is None and kept2 == 2 and "r0" not in wc._run_starts
    assert FieldCaptureContext(row_indices=idx).row_indices == idx
