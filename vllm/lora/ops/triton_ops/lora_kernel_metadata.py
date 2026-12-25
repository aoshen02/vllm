# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""LoRA kernels metadata preparation utilities."""

import bisect
from dataclasses import dataclass, field

import numpy as np
import torch

_HOST_RING_SLOTS = 8
_ARANGE_I32: np.ndarray | None = None


def _arange_i32(n: int) -> np.ndarray:
    global _ARANGE_I32
    if _ARANGE_I32 is None or _ARANGE_I32.shape[0] < n:
        _ARANGE_I32 = np.arange(max(n, 65536), dtype=np.int32)
    return _ARANGE_I32[:n]


@dataclass(slots=True)
class LoRAKernelMeta:
    token_lora_mapping: torch.Tensor
    token_indices_sorted_by_lora_ids: torch.Tensor
    active_lora_ids: torch.Tensor
    num_tokens_per_lora: torch.Tensor
    lora_token_start_loc: torch.Tensor

    # The V1 architecture uses the traced torch.compile graphs to execute
    # a forward pass. Things to note about this process,
    # 1. The tracing infers all python scalar datatype objects into a constant
    # value.
    # 2. The tracing cannot handle dynamic control flow. (dynamic control flow
    # is an experimental feature in pytorch)
    # 3. The internals of torch.ops functions are not traced.
    # We disguise the "no_lora" flag as a cpu tensor and leverage point number 3
    # to early exit from inside the lora_expand / lora_shrink torch operation.
    no_lora_flag_cpu: torch.Tensor

    # Number of active LoRAs (unique non-(-1) values in token_lora_mapping).
    # Stored as a CPU tensor (not a Python int) so that torch.compile treats
    # it as a dynamic value rather than baking it as a constant at trace time.
    # This follows the same pattern as no_lora_flag_cpu above.
    num_active_loras_cpu: torch.Tensor

    # Default num_active_loras value (max_loras + 1) as a CPU tensor,
    # used when specialize_active_lora is False to avoid allocating a
    # new tensor on every meta_args() call.
    default_num_active_loras_cpu: torch.Tensor

    # Captured LoRA counts for cudagraph specialization (sorted list).
    # When specialize_active_lora is enabled, num_active_loras is rounded up
    # to the nearest value in this list to match cudagraph capture keys.
    # Empty list means no specialization (use actual count).
    captured_lora_counts: list[int] = field(default_factory=list)

    # Host-tracked slot summary (-1: no LoRA, >=0: single slot, -2: multi-LoRA).
    single_lora_slot: int = -1
    # Non-negative only when every token in the batch belongs to that one slot.
    uniform_lora_slot: int = -1
    # CPU tensor mirror [single_lora_slot, uniform_lora_slot] for custom ops.
    slot_info_cpu: torch.Tensor = field(
        default_factory=lambda: torch.full((2,), -1, dtype=torch.int32, device="cpu")
    )
    # Last CPU int32 slot array prepared via prepare_from_cpu (for zero-sync slicing).
    token_lora_slots_cpu: np.ndarray | None = None
    # Ring of pinned host staging buffers protecting async H2D transfers.
    _host_ring: list[tuple[torch.Tensor, ...]] = field(default_factory=list)
    _host_ring_idx: int = 0
    _host_ring_cap: int = 0

    @staticmethod
    def make(
        max_loras: int,
        max_num_tokens: int,
        device: torch.device | str,
        captured_lora_counts: list[int] | None = None,
    ) -> "LoRAKernelMeta":
        token_lora_mapping = torch.empty(
            max_num_tokens, dtype=torch.int32, device=device
        )

        token_indices_sorted_by_lora_ids = torch.empty(
            max_num_tokens, dtype=torch.int32, device=device
        )

        # +1 because "no-lora" is also a possibility
        # example: let max_loras be 3, active_lora_ids of [-1, 0, 2, 1]
        # is a possibility.
        active_lora_ids = torch.empty(max_loras + 1, dtype=torch.int32, device=device)

        # using running example, [3, 10, 5, 2] is a possibility.
        num_tokens_per_lora = torch.zeros(
            max_loras + 1, dtype=torch.int32, device=device
        )

        # +2 for this because, the first index is always 0.
        # using running example, lora_token_start_loc
        # is [0, 3, 13, 18, 20].
        lora_token_start_loc = torch.zeros(
            max_loras + 2, dtype=torch.int32, device=device
        )

        no_lora_flag_cpu = torch.tensor([False], dtype=torch.bool, device="cpu")

        num_active_loras_cpu = torch.tensor([0], dtype=torch.int32, device="cpu")
        default_num_active_loras_cpu = torch.tensor(
            [max_loras + 1], dtype=torch.int32, device="cpu"
        )

        return LoRAKernelMeta(
            token_lora_mapping=token_lora_mapping,
            token_indices_sorted_by_lora_ids=token_indices_sorted_by_lora_ids,
            active_lora_ids=active_lora_ids,
            num_tokens_per_lora=num_tokens_per_lora,
            lora_token_start_loc=lora_token_start_loc,
            no_lora_flag_cpu=no_lora_flag_cpu,
            num_active_loras_cpu=num_active_loras_cpu,
            default_num_active_loras_cpu=default_num_active_loras_cpu,
            captured_lora_counts=sorted(captured_lora_counts)
            if captured_lora_counts
            else [],
        )

    def _reset(self):
        self.active_lora_ids.fill_(-1)
        self.num_tokens_per_lora.fill_(0)
        self.lora_token_start_loc.fill_(0)
        self.no_lora_flag_cpu.fill_(False)
        self.num_active_loras_cpu.fill_(0)
        self.single_lora_slot = -1
        self.uniform_lora_slot = -1
        self.slot_info_cpu.fill_(-1)
        self.token_lora_slots_cpu = None

    def _next_host_slot(self, min_cap: int) -> tuple[torch.Tensor, ...]:
        cap = max(self.token_lora_mapping.numel(), min_cap)
        slots = self.active_lora_ids.numel()
        if not self._host_ring or self._host_ring_cap < cap:
            pin = self.token_lora_mapping.is_cuda
            self._host_ring = [
                (
                    torch.empty(cap, dtype=torch.int32, pin_memory=pin),
                    torch.empty(cap, dtype=torch.int32, pin_memory=pin),
                    torch.empty(slots, dtype=torch.int32, pin_memory=pin),
                    torch.empty(slots, dtype=torch.int32, pin_memory=pin),
                    torch.empty(slots + 1, dtype=torch.int32, pin_memory=pin),
                )
                for _ in range(_HOST_RING_SLOTS)
            ]
            self._host_ring_cap = cap
            self._host_ring_idx = 0
        buf = self._host_ring[self._host_ring_idx & (_HOST_RING_SLOTS - 1)]
        self._host_ring_idx += 1
        return buf

    def prepare_from_cpu(
        self, token_lora_ids: np.ndarray, *, is_uniform: bool = False
    ) -> None:
        """Prepare kernel metadata from CPU int32 slot ids with zero D2H sync."""
        arr = np.asarray(token_lora_ids, dtype=np.int32)
        n = int(arr.shape[0])
        pin = self.token_lora_mapping.is_cuda
        p_map, p_ord, p_act, p_cnt, p_loc = self._next_host_slot(n)

        act_v = p_act.numpy()
        cnt_v = p_cnt.numpy()
        loc_v = p_loc.numpy()
        act_v.fill(-1)
        cnt_v.fill(0)
        loc_v.fill(0)

        if n == 0:
            self.no_lora_flag_cpu[0] = True
            self.num_active_loras_cpu[0] = 0
            self.single_lora_slot = -1
            self.uniform_lora_slot = -1
            self.slot_info_cpu.fill_(-1)
            self.token_lora_slots_cpu = arr.copy()
            self.active_lora_ids.copy_(p_act, non_blocking=pin)
            self.num_tokens_per_lora.copy_(p_cnt, non_blocking=pin)
            self.lora_token_start_loc.copy_(p_loc, non_blocking=pin)
            return

        first = int(arr[0])
        uniform = is_uniform or bool((arr == first).all())
        if uniform and first == -1:
            self.no_lora_flag_cpu[0] = True
            self.num_active_loras_cpu[0] = 0
            self.single_lora_slot = -1
            self.uniform_lora_slot = -1
            self.slot_info_cpu.fill_(-1)
            self.token_lora_slots_cpu = arr.copy()
            p_map[:n].numpy().fill(-1)
            self.token_lora_mapping[:n].copy_(p_map[:n], non_blocking=pin)
            self.active_lora_ids.copy_(p_act, non_blocking=pin)
            self.num_tokens_per_lora.copy_(p_cnt, non_blocking=pin)
            self.lora_token_start_loc.copy_(p_loc, non_blocking=pin)
            return

        self.no_lora_flag_cpu[0] = False
        if uniform:
            order_np = _arange_i32(n)
            uniq_np = np.array([first], dtype=np.int32)
            counts_np = np.array([n], dtype=np.int32)
            self.single_lora_slot = first
            self.uniform_lora_slot = first
        else:
            order_np = np.argsort(arr, kind="stable").astype(np.int32, copy=False)
            uniq_np, counts_np = np.unique(arr, return_counts=True)
            uniq_np = uniq_np.astype(np.int32, copy=False)
            counts_np = counts_np.astype(np.int32, copy=False)
            non_neg = uniq_np[1:] if uniq_np[0] == -1 else uniq_np
            self.single_lora_slot = (
                int(non_neg[0])
                if non_neg.size == 1
                else (-1 if non_neg.size == 0 else -2)
            )
            self.uniform_lora_slot = -1
        self.slot_info_cpu[0] = self.single_lora_slot
        self.slot_info_cpu[1] = self.uniform_lora_slot
        self.token_lora_slots_cpu = arr.copy()

        k = int(uniq_np.shape[0])
        num_active = k
        if self.captured_lora_counts and num_active > 0:
            idx = bisect.bisect_left(self.captured_lora_counts, num_active)
            if idx < len(self.captured_lora_counts):
                num_active = self.captured_lora_counts[idx]
        self.num_active_loras_cpu[0] = num_active

        p_map[:n].numpy()[:] = arr
        p_ord[:n].numpy()[:] = order_np
        act_v[:k] = uniq_np
        cnt_v[:k] = counts_np
        loc_v[1 : 1 + k] = np.cumsum(counts_np, dtype=np.int32)

        self.token_lora_mapping[:n].copy_(p_map[:n], non_blocking=pin)
        self.token_indices_sorted_by_lora_ids[:n].copy_(p_ord[:n], non_blocking=pin)
        self.active_lora_ids.copy_(p_act, non_blocking=pin)
        self.num_tokens_per_lora.copy_(p_cnt, non_blocking=pin)
        self.lora_token_start_loc.copy_(p_loc, non_blocking=pin)

    def slice_rows(
        self,
        token_lora_indices: torch.Tensor,
        rows: torch.Tensor,
        num_padded: int | None = None,
        out: "LoRAKernelMeta | None" = None,
        *,
        rows_cpu: np.ndarray | None = None,
        inplace: bool = False,
    ) -> "LoRAKernelMeta":
        """Build sub-batch metadata for selected rows (zero-sync with CPU slots)."""
        n_rows = int(rows.numel())
        need = max(n_rows, int(num_padded)) if num_padded is not None else n_rows
        if inplace:
            assert self.token_lora_mapping.numel() >= need
            target = self
        elif out is None or out.token_lora_mapping.numel() < need:
            max_loras = self.active_lora_ids.numel() - 1
            alloc = max(need, self.token_lora_mapping.numel())
            target = LoRAKernelMeta.make(
                max_loras,
                alloc,
                device=rows.device,
                captured_lora_counts=self.captured_lora_counts,
            )
        else:
            target = out

        if bool(self.no_lora_flag_cpu.item()):
            target.prepare_from_cpu(np.full(need, -1, dtype=np.int32), is_uniform=True)
            return target
        if self.uniform_lora_slot >= 0:
            if need == n_rows:
                target.prepare_from_cpu(
                    np.full(need, self.uniform_lora_slot, dtype=np.int32),
                    is_uniform=True,
                )
            else:
                arr = np.full(need, -1, dtype=np.int32)
                arr[:n_rows] = self.uniform_lora_slot
                target.prepare_from_cpu(arr, is_uniform=False)
            return target
        if self.token_lora_slots_cpu is not None and rows_cpu is not None:
            arr = np.full(need, -1, dtype=np.int32)
            if n_rows > 0:
                arr[:n_rows] = self.token_lora_slots_cpu[rows_cpu]
            target.prepare_from_cpu(arr, is_uniform=False)
            return target

        sub_tok = token_lora_indices.index_select(0, rows)
        if need > n_rows:
            pad = torch.full(
                (need - n_rows,), -1, dtype=sub_tok.dtype, device=sub_tok.device
            )
            sub_tok = torch.cat((sub_tok, pad), dim=0)
        target.prepare_tensors(sub_tok)
        target.single_lora_slot = (
            -1 if bool(target.no_lora_flag_cpu.item()) else self.single_lora_slot
        )
        target.uniform_lora_slot = -1
        target.slot_info_cpu[0] = target.single_lora_slot
        target.slot_info_cpu[1] = -1
        return target

    def prepare_tensors(self, token_lora_mapping: torch.Tensor) -> None:
        """Prepare kernel metadata tensors for the current forward pass.

        Args:
            token_lora_mapping (torch.Tensor): Tensor containing lora indices
                for each input token.

        """
        self._reset()

        # Check and record no-lora case.
        no_lora = torch.all(token_lora_mapping == -1)
        self.no_lora_flag_cpu[0] = no_lora

        num_tokens = token_lora_mapping.size(0)

        # copy token lora mapping
        self.token_lora_mapping[:num_tokens].copy_(
            token_lora_mapping, non_blocking=True
        )

        if no_lora:
            # Early exit. LoRA kernels will not be run.
            return

        # token_indices_sorted_by_lora_ids
        _, token_indices_sorted_by_lora_ids = torch.sort(
            token_lora_mapping, stable=True
        )
        # start gpu transfer
        self.token_indices_sorted_by_lora_ids[:num_tokens].copy_(
            token_indices_sorted_by_lora_ids, non_blocking=True
        )

        # active_lora_ids, num_tokens_per_lora
        lora_ids, num_tokens_per_lora = torch.unique(
            token_lora_mapping, sorted=True, return_counts=True
        )
        self.active_lora_ids[: lora_ids.size(0)].copy_(lora_ids, non_blocking=True)
        self.num_tokens_per_lora[: num_tokens_per_lora.size(0)].copy_(
            num_tokens_per_lora, non_blocking=True
        )

        num_active_loras = lora_ids.size(0)

        # Round up num_active_loras to match cudagraph capture keys.
        # This ensures the kernel grid dimension matches the captured graph.
        if self.captured_lora_counts and num_active_loras > 0:
            idx = bisect.bisect_left(self.captured_lora_counts, num_active_loras)
            if idx < len(self.captured_lora_counts):
                num_active_loras = self.captured_lora_counts[idx]

        self.num_active_loras_cpu[0] = num_active_loras

        # lora_token_start_loc
        lora_token_start_loc = torch.cumsum(num_tokens_per_lora, dim=0)
        self.lora_token_start_loc[1 : 1 + lora_token_start_loc.size(0)].copy_(
            lora_token_start_loc, non_blocking=True
        )

    def meta_args(
        self,
        token_nums: int | None,
        specialize_active_lora: bool,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ]:
        """This function returns the kernel metadata required for the current
        forward pass execution of the kernel. The function returns all the
        metadata required by the kernel, in order, as a tuple, so it can be
        unpacked directly during the lora_shrink/lora_expand function call.

        Args:
            token_nums (int | None): Number of input tokens in the current forward
                pass. Use `None` to return the full token buffers for kernels
                that check token bounds themselves.
            specialize_active_lora (bool): If True, report the actual active
                LoRA count; otherwise report the padded default, which keeps
                the kernel launch shape stable.

        """
        if specialize_active_lora:
            num_active_loras = self.num_active_loras_cpu
        else:
            num_active_loras = self.default_num_active_loras_cpu
        return (
            self.token_lora_mapping[:token_nums],
            self.token_indices_sorted_by_lora_ids[:token_nums],
            self.num_tokens_per_lora,
            self.lora_token_start_loc,
            self.active_lora_ids,
            self.no_lora_flag_cpu,
            num_active_loras,
        )
