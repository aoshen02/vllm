# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for zero-sync LoRAKernelMeta, PunicaWrapperGPU, and single-case capture."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from vllm.lora.layers import LoRAMapping
from vllm.lora.ops.triton_ops.lora_kernel_metadata import LoRAKernelMeta
from vllm.lora.punica_wrapper.punica_gpu import PunicaWrapperGPU
from vllm.lora.punica_wrapper.utils import convert_mapping
from vllm.v1.worker.gpu.cudagraph_utils import CudaGraphManager
from vllm.v1.worker.gpu.lora_utils import get_lora_capture_cases


@pytest.mark.parametrize(
    "slots,exp_single,exp_uniform",
    [
        ([], -1, -1),
        ([-1, -1, -1, -1], -1, -1),
        ([1, 1, 1, 1], 1, 1),
        ([-1, 2, -1, 2, 2], 2, -1),
        ([0, 2, -1, 1, 0, 2], -2, -1),
    ],
)
def test_prepare_from_cpu_matches_prepare_tensors_exactly(
    slots: list[int], exp_single: int, exp_uniform: int
) -> None:
    max_loras = 4
    counts = [1, 2, 4, 5]
    ref = LoRAKernelMeta.make(max_loras, 16, device="cpu", captured_lora_counts=counts)
    cpu = LoRAKernelMeta.make(max_loras, 16, device="cpu", captured_lora_counts=counts)

    arr = np.array(slots, dtype=np.int32)
    ref.prepare_tensors(torch.tensor(slots, dtype=torch.int32))
    cpu.prepare_from_cpu(arr)

    n = len(slots)
    assert bool(cpu.no_lora_flag_cpu.item()) == bool(ref.no_lora_flag_cpu.item())
    assert int(cpu.num_active_loras_cpu.item()) == int(ref.num_active_loras_cpu.item())
    assert cpu.single_lora_slot == exp_single
    assert cpu.uniform_lora_slot == exp_uniform
    assert torch.equal(cpu.active_lora_ids, ref.active_lora_ids)
    assert torch.equal(cpu.num_tokens_per_lora, ref.num_tokens_per_lora)
    assert torch.equal(cpu.lora_token_start_loc, ref.lora_token_start_loc)
    if n > 0 and not bool(ref.no_lora_flag_cpu.item()):
        assert torch.equal(cpu.token_lora_mapping[:n], ref.token_lora_mapping[:n])
        assert torch.equal(
            cpu.token_indices_sorted_by_lora_ids[:n],
            ref.token_indices_sorted_by_lora_ids[:n],
        )


def test_punica_update_metadata_matches_convert_mapping_and_raises_unknown() -> None:
    lora_cfg = SimpleNamespace(max_loras=4, specialize_active_lora=False)
    pw = PunicaWrapperGPU(32, 8, device="cpu", lora_config=lora_cfg)
    lora_index_to_id = [10, 20, None, 30]
    mapping = LoRAMapping(
        index_mapping=(0, 10, 20, 0, 30, 10),
        prompt_mapping=(0, 20, 10),
        is_prefill=False,
    )
    ref_base, ref_prm, ref_pad, ref_emb, ref_lens = convert_mapping(
        mapping, lora_index_to_id, 4, torch.device("cpu")
    )
    pw.update_metadata(mapping, lora_index_to_id, max_loras=4, vocab_size=129280)

    assert pw.indices_len == ref_lens
    assert torch.equal(pw.token_lora_indices, ref_base)
    assert torch.equal(pw.sampler_indices, ref_prm)
    assert torch.equal(pw.sampler_indices_padded, ref_pad)
    assert torch.equal(pw.embeddings_indices, ref_emb)

    # Unknown positive LoRA ID fails loudly matching dict lookup.
    bad_mapping = LoRAMapping(
        index_mapping=(0, 999), prompt_mapping=(0, 999), is_prefill=False
    )
    with pytest.raises(KeyError):
        pw.update_metadata(bad_mapping, lora_index_to_id, max_loras=4, vocab_size=128)


def test_slice_rows_uniform_and_mixed() -> None:
    meta = LoRAKernelMeta.make(4, 16, device="cpu")
    meta.prepare_from_cpu(np.array([2, 2, 2, 2, 2, 2], dtype=np.int32))
    rows = torch.tensor([1, 3, 5], dtype=torch.long)
    tok = torch.full((6,), 2, dtype=torch.long)

    sub = meta.slice_rows(tok, rows, num_padded=5)
    assert sub.single_lora_slot == 2
    assert sub.uniform_lora_slot == -1
    assert sub.token_lora_mapping[:5].tolist() == [2, 2, 2, -1, -1]

    sub_exact = meta.slice_rows(tok, rows, num_padded=3, out=sub)
    assert sub_exact is sub
    assert sub_exact.uniform_lora_slot == 2
    assert sub_exact.token_lora_mapping[:3].tolist() == [2, 2, 2]

    # Mixed multi-LoRA with rows_cpu + inplace mutates orig meta in place (graph-safe).
    mixed = np.array([-1, 0, 1, -1, 2, 0], dtype=np.int32)
    meta.prepare_from_cpu(mixed)
    ptr_before = meta.token_lora_mapping.data_ptr()
    out_in = meta.slice_rows(
        tok,
        rows,
        num_padded=5,
        rows_cpu=np.array([1, 3, 5], dtype=np.int64),
        inplace=True,
    )
    assert out_in is meta
    assert meta.token_lora_mapping.data_ptr() == ptr_before
    assert meta.token_lora_mapping[:5].tolist() == [0, -1, 0, -1, -1]
    assert meta.slot_info_cpu.tolist() == [0, -1]


def test_single_case_cudagraph_capture_when_specialize_disabled() -> None:
    lora_cfg = SimpleNamespace(max_loras=4, specialize_active_lora=False)
    comp_cfg = SimpleNamespace(cudagraph_specialize_lora=False)
    cases = get_lora_capture_cases(lora_cfg, comp_cfg)
    assert cases == [5]

    mgr = CudaGraphManager.__new__(CudaGraphManager)
    mgr.lora_capture_cases = cases
    mgr._lora_dispatch_map, mgr._max_lora_case = mgr._build_lora_dispatch_map()
    mgr.graphs = {SimpleNamespace(num_tokens=16, num_active_loras=5): None}
    assert mgr.captured_token_counts() == [16]
    assert mgr._resolve_effective_loras(0) == 5
    assert mgr._resolve_effective_loras(2) == 5
