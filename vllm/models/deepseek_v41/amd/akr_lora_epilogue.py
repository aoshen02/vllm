# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Register-level FlyDSL Epilogue-Fused LoRA (r=16/32/64) for DeepSeek-V4.1 on gfx950.

Eliminates separate ``[M, N]`` BF16 HBM3e read-modify-write passes across Dense-7
sites by fusing ``h @ B^T`` directly into finished FP32 AGPR accumulators via
``v_mfma_f32_16x16x32_bf16`` right before:
  - ``mxfp8_q_rope_fp8_kv_insert_lora`` (``wq_b`` + LoRA + RoPE + e4m3 + KV insert)
  - ``mxfp8_gemm_4w_lora`` (``fused_wqa_wkv``, ``gate_up_proj``, ``wo_b``,
    ``down_proj``)

Safe & general:
  - Pure-base eager steps (``slot == -1``): zero LoRA overhead (0-bit Base parity).
  - Single-slot active / mixed base+LoRA / HIP Graph capture (``max_loras == 1``):
    deterministic single-launch FlyDSL Split-K shrink writes exact ``+0.0`` on
    ``slot == -1`` rows (``base_zero_leak == True``), then fuses into AGPRs.
  - Multi-LoRA (``k > 1`` active adapters) or unsupported rank/TP: returns ``None``
    to fall back seamlessly to ``rocm_fused_lora``.
"""

import os
from dataclasses import dataclass
from typing import Any

import torch

import vllm.envs as envs
from vllm.config import get_current_vllm_config_or_none
from vllm.logger import init_logger
from vllm.lora.layers.base_linear import BaseLinearLayerWithLoRA
from vllm.model_executor.layers.fusion.quant_activation import QuantizedActivation
from vllm.models.deepseek_v41.amd.akr_routes import refill_handle, stock_mxfp8

logger = init_logger(__name__)

SUPPORTED_RANKS = frozenset({16, 32, 64})
EPILOGUE_MAX_ROWS = 4096

# MI350X hardware-measured crossovers against tuned 32x32 AITER FlyDSL + V4 LoRA.
_SITE_MIN_M: dict[str, int] = {
    "wq_b": 64,
    "gate_up_proj": 256,
    "wo_b": 256,
    "down_proj": 512,
    "fused_wqa_wkv": 1280,
}

_H_SCRATCH_POOLS: dict[tuple[int | None, int], list[torch.Tensor]] = {}
_H_STREAM_SLOTS: dict[tuple[int | None, int], dict[int, int]] = {}
_H_SCRATCH_HISTORY: list[torch.Tensor] = []
_SCALE_IDX_CACHE: dict[tuple[int | None, int], torch.Tensor] = {}
_SCALE_PAD_POOLS: dict[tuple[int | None, int], list[torch.Tensor]] = {}
_SCALE_STREAM_SLOTS: dict[tuple[int | None, int], dict[int, int]] = {}
_NUM_EPILOGUE_STREAMS = 6
_FIRED_SITES: set[tuple[str, bool]] = set()
_MAX_SCALE_ROWS = 4096


@dataclass
class Mxfp8EpilogueHandle:
    """Preshuffled MXFP8 weight/scale handle (refill_handle-compatible)."""

    weight: torch.Tensor
    weight_scale: torch.Tensor
    n: int
    k: int


def is_enabled() -> bool:
    """True unless explicitly disabled via ``VLLM_TRACK_B_EPILOGUE_LORA=0``."""
    return os.environ.get("VLLM_TRACK_B_EPILOGUE_LORA", "1") != "0"


def _site_min_m(site: str) -> int:
    override = int(os.environ.get("VLLM_TRACK_B_EPILOGUE_MIN_M", "0"))
    if override > 0:
        return override
    return _SITE_MIN_M.get(site, 256)


def _get_h_scratch(device: torch.device, m: int, rank: int) -> torch.Tensor:
    key = (device.index, rank)
    pool = _H_SCRATCH_POOLS.setdefault(key, [])
    smap = _H_STREAM_SLOTS.setdefault(key, {})
    sid = torch.cuda.current_stream(device).cuda_stream
    slot = smap.get(sid)
    if slot is None:
        slot = len(smap)
        smap[sid] = slot
    buf = pool[slot] if slot < len(pool) else None
    if buf is None or buf.shape[1] < m:
        assert not torch.cuda.is_current_stream_capturing(), (
            f"track_b h_bf16 scratch (slot={slot}, m={m}, r={rank}) must be "
            "preallocated before capture"
        )
        if buf is not None:
            _H_SCRATCH_HISTORY.append(buf)
        cap = max(m, EPILOGUE_MAX_ROWS)
        target_len = max(slot + 1, _NUM_EPILOGUE_STREAMS)
        while len(pool) < target_len:
            pool.append(
                torch.empty((2, cap, rank), dtype=torch.bfloat16, device=device)
            )
        buf = torch.empty((2, cap, rank), dtype=torch.bfloat16, device=device)
        pool[slot] = buf
    return buf[:, :m, :]


def _get_scale_shuffle_index(device: torch.device, k: int) -> torch.Tensor | None:
    key = (device.index, k)
    idx = _SCALE_IDX_CACHE.get(key)
    if idx is None and not torch.cuda.is_current_stream_capturing():
        from aiter.ops.shuffle import shuffle_scale_a16w4

        sc = k // 32
        base = torch.arange(_MAX_SCALE_ROWS * sc, dtype=torch.int32).view(
            _MAX_SCALE_ROWS, sc
        )
        idx = _SCALE_IDX_CACHE[key] = (
            shuffle_scale_a16w4(base, 1, False).reshape(-1).to(device)
        )
        _SCALE_PAD_POOLS[key] = [
            torch.full((_MAX_SCALE_ROWS, sc), 127, dtype=torch.uint8, device=device)
            for _ in range(_NUM_EPILOGUE_STREAMS)
        ]
    return idx


def shuffle_activation_scale_for_k(scale: torch.Tensor, k: int) -> torch.Tensor:
    """Row-major E8M0 [M, K/32] -> AITER shuffled [ceil(M/32)*32, K/32] in 1 launch."""
    from amd_kernels.gemm.mxfp8_common import gemm as _common

    if scale.dtype != torch.uint8:
        scale = scale.view(torch.uint8)
    m, sc = scale.shape
    padded = (m + 31) // 32 * 32
    idx = (
        _get_scale_shuffle_index(scale.device, k) if padded <= _MAX_SCALE_ROWS else None
    )
    if idx is None:
        return _common._preshuffle_activation_scale(scale)
    room = (
        scale.untyped_storage().nbytes() - scale.storage_offset() * scale.element_size()
    )
    if room >= padded * sc and scale.is_contiguous():
        src = torch.as_strided(scale, (padded * sc,), (1,), scale.storage_offset())
    else:
        key = (scale.device.index, k)
        smap = _SCALE_STREAM_SLOTS.setdefault(key, {})
        sid = torch.cuda.current_stream(scale.device).cuda_stream
        slot = smap.get(sid)
        if slot is None:
            slot = len(smap)
            smap[sid] = slot
        pool = _SCALE_PAD_POOLS[key]
        if slot >= len(pool):
            assert not torch.cuda.is_current_stream_capturing()
            pool.append(
                torch.full(
                    (_MAX_SCALE_ROWS, sc), 127, dtype=torch.uint8, device=scale.device
                )
            )
        pad = pool[slot][:padded]
        pad[:m].copy_(scale)
        src = pad.reshape(-1)
    return torch.index_select(src, 0, idx[: padded * sc]).view(padded, sc)


def _lora_weights_compatible(linear: Any, n: int, k: int) -> bool:
    if not isinstance(linear, BaseLinearLayerWithLoRA):
        return False
    if not getattr(linear, "supports_direct_lora_apply", True):
        return False
    if getattr(linear, "tp_size", 1) != 1:
        return False
    la = getattr(linear, "lora_a_stacked", None)
    lb = getattr(linear, "lora_b_stacked", None)
    if not la or not lb or len(la) != len(lb) or len(la) not in (1, 2):
        return False
    rank = la[0].shape[-2]
    if rank not in SUPPORTED_RANKS:
        return False
    if any(w.dtype != torch.bfloat16 or not w.is_contiguous() for w in (*la, *lb)):
        return False
    if any(a.shape[-1] != k or a.shape[-2] != rank for a in la):
        return False
    if any(b.shape[-1] != rank for b in lb):
        return False
    if sum(b.shape[-2] for b in lb) != n:
        return False
    return not (len(lb) == 2 and lb[0].shape[-2] % 256 != 0)


def resolve_epilogue_slot(linear: BaseLinearLayerWithLoRA) -> int:
    """Zero-sync active slot resolver: -1 pure base, >=0 single slot, -2 fallback."""
    if torch.compiler.is_compiling():
        return -2
    pw = getattr(linear, "punica_wrapper", None)
    if pw is None:
        return -2
    meta = getattr(pw, "token_mapping_meta", None)
    if meta is None:
        return -2
    if torch.cuda.is_current_stream_capturing():
        return 0 if pw.max_loras == 1 else -2
    if bool(meta.no_lora_flag_cpu.item()):
        return -1
    slot = int(meta.single_lora_slot)
    return slot if slot >= 0 else -2


def prepare_epilogue_handle(linear: Any) -> Mxfp8EpilogueHandle | None:
    """Build zero-copy preshuffled weight/scale handle for 4-wave epilogue LoRA."""
    from amd_kernels.gemm.mxfp8_common.prepared import preshuffled

    stock = stock_mxfp8(linear)
    if stock is None:
        return None
    w, w_scale, shuffled = stock
    n, k = w.shape
    if n % 256 != 0 or k % 256 != 0:
        return None
    w_sh, ws_sh = preshuffled(w, w_scale, shuffled)
    return Mxfp8EpilogueHandle(w_sh, ws_sh, n, k)


def would_handle(
    site: str, handle: Mxfp8EpilogueHandle | None, linear: Any, m: int
) -> bool:
    """Cheap pre-check whether epilogue LoRA will serve ``(site, m)``."""
    if (
        not is_enabled()
        or handle is None
        or not _site_min_m(site) <= m <= EPILOGUE_MAX_ROWS
        or not _lora_weights_compatible(linear, handle.n, handle.k)
    ):
        return False
    return resolve_epilogue_slot(linear) >= 0


def wq_b_rope_lora(
    layer: Any,
    handle: Any,
    qr: QuantizedActivation,
    scale_sh: torch.Tensor,
    kv: torch.Tensor,
    positions: torch.Tensor,
    attn_metadata: dict[str, Any],
) -> torch.Tensor | None:
    """Fused wq_b + Register-Level LoRA + RoPE + FP8 e4m3 + KV insert."""
    from amd_kernels.attention.mxfp8_q_rope_fp8_kv_insert_h64_d512_rot64_k1280 import (
        host as qrope_host,
    )
    from amd_kernels.gemm.mxfp8_common.lora_shrink_flydsl import lora_shrink_to_h

    if not is_enabled():
        return None
    linear = layer.wq_b
    m, k = qr.data.shape
    n = handle.weight.shape[0]
    if not _site_min_m("wq_b") <= m <= EPILOGUE_MAX_ROWS:
        return None
    if not _lora_weights_compatible(linear, n, k):
        return None
    swa_md = attn_metadata.get(layer.swa_cache_layer.prefix)
    cache = layer.swa_cache_layer.kv_cache
    if (
        swa_md is None
        or cache.dtype != torch.float8_e4m3fn
        or not qr.data.is_contiguous()
        or not kv.is_contiguous()
        or positions.dtype != torch.int64
        or not positions.is_contiguous()
        or swa_md.slot_mapping.numel() < m
        or swa_md.slot_mapping.dtype != torch.int64
        or not swa_md.slot_mapping.is_contiguous()
    ):
        return None
    slot = resolve_epilogue_slot(linear)
    if slot == -2:
        return None
    q_fp8 = torch.empty(
        (m, layer.n_local_heads, layer.head_dim),
        dtype=torch.float8_e4m3fn,
        device=qr.data.device,
    )
    if slot == -1:
        # Pure-base eager step: run Base fused q_rope directly (0 LoRA cost).
        qrope_host.mxfp8_q_rope_fp8_kv_insert(
            qr.data,
            scale_sh,
            handle.weight,
            handle.weight_scale,
            kv,
            q_fp8,
            cache,
            swa_md.slot_mapping,
            positions,
            layer.rotary_emb.cos_sin_cache,
            layer._flashinfer_fp8_kv_scale,
            layer._flashinfer_fp8_q_scale_inv,
        )
        return q_fp8

    la0 = linear.lora_a_stacked[0][slot, 0]
    lb0 = linear.lora_b_stacked[0][slot, 0]
    rank = la0.shape[0]
    cap = torch.cuda.is_current_stream_capturing()
    if ("wq_b_rope", cap) not in _FIRED_SITES:
        _FIRED_SITES.add(("wq_b_rope", cap))
        logger.info(
            "[track_b_epilogue] FIRED site=wq_b_rope m=%d rank=%d slot=%d capturing=%s",
            m,
            rank,
            slot,
            cap,
        )
    h0 = _get_h_scratch(qr.data.device, m, rank)[0]
    tok_map = linear.punica_wrapper.token_mapping_meta.token_lora_mapping
    lora_shrink_to_h(
        qr.data,
        qr.scale,
        la0,
        None,
        h0,
        None,
        tok_map,
        slot,
        1.0,
        bi_mode=bool(envs.VLLM_BATCH_INVARIANT),
    )
    qrope_host.mxfp8_q_rope_fp8_kv_insert_lora(
        qr.data,
        scale_sh,
        handle.weight,
        handle.weight_scale,
        h0,
        lb0,
        kv,
        q_fp8,
        cache,
        swa_md.slot_mapping,
        positions,
        layer.rotary_emb.cos_sin_cache,
        layer._flashinfer_fp8_kv_scale,
        layer._flashinfer_fp8_q_scale_inv,
        scale_preshuffled=True,
    )
    return q_fp8


def mxfp8_linear_epilogue_lora(
    site: str,
    handle: Mxfp8EpilogueHandle | None,
    linear: Any,
    x_bf16: torch.Tensor | None,
    x_quant: QuantizedActivation | None,
) -> torch.Tensor | None:
    """Fused 4-wave MXFP8 GEMM + Register-Level LoRA epilogue (1 or 2 slices)."""
    from amd_kernels.gemm.mxfp8_common import gemm as mxfp8_gemm_mod
    from amd_kernels.gemm.mxfp8_common.lora_shrink_flydsl import lora_shrink_to_h
    from amd_kernels.gemm.mxfp8_common.mxfp8_gemm_4wave_lora import mxfp8_gemm_4w_lora

    if not is_enabled() or handle is None:
        return None
    if x_quant is not None:
        if len(x_quant.orig_shape) != 2 or not x_quant.data.is_contiguous():
            return None
        m, k = x_quant.data.shape
        device = x_quant.data.device
    elif x_bf16 is not None:
        if (
            x_bf16.dim() != 2
            or x_bf16.dtype != torch.bfloat16
            or not x_bf16.is_contiguous()
        ):
            return None
        m, k = x_bf16.shape
        device = x_bf16.device
    else:
        return None

    if k != handle.k or not _site_min_m(site) <= m <= EPILOGUE_MAX_ROWS:
        return None
    if not _lora_weights_compatible(linear, handle.n, handle.k):
        return None
    slot = resolve_epilogue_slot(linear)
    if slot < 0:
        # Pure-base eager (-1) or multi-LoRA (-2): keep stock Base / rocm_fused_lora.
        return None

    la = linear.lora_a_stacked
    lb = linear.lora_b_stacked
    n_slices = len(la)
    la0 = la[0][slot, 0]
    lb0 = lb[0][slot, 0]
    la1 = la[1][slot, 0] if n_slices == 2 else None
    lb1 = lb[1][slot, 0] if n_slices == 2 else None
    slice0_n = lb0.shape[0] if n_slices == 2 else 0
    rank = la0.shape[0]
    cap = torch.cuda.is_current_stream_capturing()
    if (site, cap) not in _FIRED_SITES:
        _FIRED_SITES.add((site, cap))
        logger.info(
            "[track_b_epilogue] FIRED site=%s m=%d n=%d k=%d rank=%d "
            "slices=%d slot=%d capturing=%s",
            site,
            m,
            handle.n,
            handle.k,
            rank,
            n_slices,
            slot,
            cap,
        )

    h_buf = _get_h_scratch(device, m, rank)
    h0 = h_buf[0]
    h1 = h_buf[1] if n_slices == 2 else None
    tok_map = linear.punica_wrapper.token_mapping_meta.token_lora_mapping

    # Prefer BF16 for shrink when available (avoids E4M3 dequant ops in shrink).
    use_bf16_shrink = (
        x_bf16 is not None
        and x_bf16.dim() == 2
        and x_bf16.dtype == torch.bfloat16
        and x_bf16.is_contiguous()
        and x_bf16.shape == (m, k)
    )
    lora_shrink_to_h(
        x_bf16 if use_bf16_shrink else x_quant.data,
        None if use_bf16_shrink else x_quant.scale,
        la0,
        la1,
        h0,
        h1,
        tok_map,
        slot,
        1.0,
        bi_mode=bool(envs.VLLM_BATCH_INVARIANT),
    )

    if x_quant is not None:
        x_codes = x_quant.data
        x_scale_shuf = shuffle_activation_scale_for_k(x_quant.scale, k)
    else:
        assert x_bf16 is not None
        x_codes, x_scale_shuf = mxfp8_gemm_mod.mxfp8_e4m3_quantize_aiter(x_bf16)

    return mxfp8_gemm_4w_lora(
        x_codes,
        x_scale_shuf,
        handle.weight,
        handle.weight_scale,
        h0,
        lb0,
        h1=h1,
        b1=lb1,
        slice0_n=slice0_n,
    )


def _warmup_all(
    device: torch.device,
    rank: int,
    qrope_handle: Any,
    qrope_block_size: int,
    site_handles: dict[str, tuple[Mxfp8EpilogueHandle, int, int, bool]],
) -> None:
    """Compile FlyDSL epilogue and shrink kernel variants before capture."""
    from amd_kernels.attention.mxfp8_q_rope_fp8_kv_insert_h64_d512_rot64_k1280 import (
        host as qrope_host,
    )
    from amd_kernels.gemm.mxfp8_common import gemm as mxfp8_gemm_mod
    from amd_kernels.gemm.mxfp8_common.lora_shrink_flydsl import (
        choose_shrink_cfg,
        lora_shrink_to_h,
        preallocate_shrink_buffers,
    )
    from amd_kernels.gemm.mxfp8_common.mxfp8_gemm_4wave_lora import mxfp8_gemm_4w_lora

    preallocate_shrink_buffers(device)
    _get_h_scratch(device, EPILOGUE_MAX_ROWS, rank)
    for k in (1280, 2304, 5120, 8192):
        _get_scale_shuffle_index(device, k)
    for k in (2304, 5120, 8192):
        mxfp8_gemm_mod.mxfp8_e4m3_quantize_aiter(
            torch.zeros((64, k), dtype=torch.bfloat16, device=device)
        )

    bi = bool(envs.VLLM_BATCH_INVARIANT)
    tmap_dummy = torch.full((64,), -1, dtype=torch.int32, device=device)
    h_dummy = _get_h_scratch(device, 64, rank)

    if qrope_handle is not None:
        qrope_host.warmup_q_rope_lora(
            qrope_handle.weight, qrope_handle.weight_scale, qrope_block_size, rank
        )
        # Warm up all Split-K shrink configs used across M=64..4096 for K=1280 MXFP8.
        seen_q: set[tuple[int, int, int]] = set()
        a_q = torch.zeros((rank, 1280), dtype=torch.bfloat16, device=device)
        xc_q = torch.zeros((64, 1280), dtype=torch.float8_e4m3fn, device=device)
        xs_q = torch.full((64, 1280 // 32), 127, dtype=torch.uint8, device=device)
        for m_cand in (64, 512, 1024, 2048, 4096):
            cfg = choose_shrink_cfg(m_cand, 1280, True, bi_mode=bi)
            if cfg not in seen_q:
                seen_q.add(cfg)
                lora_shrink_to_h(
                    xc_q,
                    xs_q,
                    a_q,
                    None,
                    h_dummy[0],
                    None,
                    tmap_dummy,
                    0,
                    1.0,
                    nw=cfg[0],
                    mt=cfg[1],
                    ksp=cfg[2],
                )

    for _site, (h, n_slices, slice0_n, allow_mx_shrink) in site_handles.items():
        n, k = h.n, h.k
        a0 = torch.zeros((rank, k), dtype=torch.bfloat16, device=device)
        a1 = a0 if n_slices == 2 else None
        # Warm up shrink for both BF16 and MXFP8 modes if reachable.
        modes = (True, False) if allow_mx_shrink else (False,)
        for is_mx in modes:
            seen: set[tuple[int, int, int]] = set()
            if is_mx:
                x_d = torch.zeros((64, k), dtype=torch.float8_e4m3fn, device=device)
                x_s = torch.full((64, k // 32), 127, dtype=torch.uint8, device=device)
            else:
                x_d = torch.zeros((64, k), dtype=torch.bfloat16, device=device)
                x_s = None
            for m_cand in (64, 256, 384, 512, 768, 1024, 1536, 2048, 4096):
                cfg = choose_shrink_cfg(m_cand, k, is_mx, bi_mode=bi)
                if cfg not in seen:
                    seen.add(cfg)
                    h1_d = h_dummy[1] if n_slices == 2 else None
                    lora_shrink_to_h(
                        x_d,
                        x_s,
                        a0,
                        a1,
                        h_dummy[0],
                        h1_d,
                        tmap_dummy,
                        0,
                        1.0,
                        nw=cfg[0],
                        mt=cfg[1],
                        ksp=cfg[2],
                    )
        # Warm up 4-wave LoRA GEMM across all 3 tile configs ((2,2), (2,4), (4,4)).
        xc = torch.zeros((64, k), dtype=torch.float8_e4m3fn, device=device)
        xsh = torch.full((64, k // 32), 127, dtype=torch.uint8, device=device)
        b0 = torch.zeros(
            (slice0_n if n_slices == 2 else n, rank),
            dtype=torch.bfloat16,
            device=device,
        )
        b1 = (
            torch.zeros((n - slice0_n, rank), dtype=torch.bfloat16, device=device)
            if n_slices == 2
            else None
        )
        out_d = torch.empty((64, n), dtype=torch.bfloat16, device=device)
        for tiles in ((2, 2), (2, 4), (4, 4)):
            mxfp8_gemm_4w_lora(
                xc,
                xsh,
                h.weight,
                h.weight_scale,
                h_dummy[0],
                b0,
                h1=h_dummy[1] if n_slices == 2 else None,
                b1=b1,
                slice0_n=slice0_n,
                out=out_d,
                tiles=tiles,
            )
    torch.accelerator.synchronize(device)


def post_load(model: torch.nn.Module, draft: bool) -> None:
    """Attach zero-copy MXFP8 epilogue handles and warm up FlyDSL kernels."""
    if draft or not is_enabled():
        return
    cfg = get_current_vllm_config_or_none()
    lora_cfg = None if cfg is None else cfg.lora_config
    if lora_cfg is None or lora_cfg.max_lora_rank not in SUPPORTED_RANKS:
        return
    rank = lora_cfg.max_lora_rank
    is_reload = getattr(model, "_akr_post_load_done", False)

    from vllm.models.deepseek_v4.amd.model import DeepseekV4MLP
    from vllm.models.deepseek_v41.amd.rocm import DeepseekV41ROCMAiterMLAAttention

    n_qrope = n_wqa = n_wob = n_gu = n_dn = 0
    first_qrope = None
    qrope_bs = 32
    site_handles: dict[str, tuple[Mxfp8EpilogueHandle, int, int, bool]] = {}
    device: torch.device | None = None

    for mod in model.modules():
        if isinstance(mod, DeepseekV41ROCMAiterMLAAttention) and mod.akr is not None:
            st = mod.akr
            # Note: run_post_load executes BEFORE LoRAModelManager wraps linears,
            # so prepare zero-copy handles whenever lora_config is enabled; runtime
            # checks isinstance(linear, BaseLinearLayerWithLoRA) per call site.
            if st.wq_b_rope is not None:
                n_qrope += 1
                if first_qrope is None:
                    first_qrope = st.wq_b_rope
                    qrope_bs = int(mod.swa_cache_layer.block_size)
                    device = st.wq_b_rope.weight.device
            h = prepare_epilogue_handle(mod.fused_wqa_wkv)
            if h is not None:
                refill_handle(st, "ep_wqa_wkv", h)
                n_wqa += 1
                device = device or h.weight.device
                site_handles.setdefault("fused_wqa_wkv", (st.ep_wqa_wkv, 2, 1280, True))
            h = prepare_epilogue_handle(mod.wo_b)
            if h is not None:
                refill_handle(st, "ep_wo_b", h)
                n_wob += 1
                device = device or h.weight.device
                site_handles.setdefault("wo_b", (st.ep_wo_b, 1, 0, True))
        elif isinstance(mod, DeepseekV4MLP):
            h = prepare_epilogue_handle(mod.gate_up_proj)
            if h is not None:
                refill_handle(mod, "_akr_ep_gate_up", h)
                n_gu += 1
                device = device or h.weight.device
                site_handles.setdefault(
                    "gate_up_proj", (mod._akr_ep_gate_up, 2, h.n // 2, True)
                )
            h = prepare_epilogue_handle(mod.down_proj)
            if h is not None:
                refill_handle(mod, "_akr_ep_down", h)
                n_dn += 1
                device = device or h.weight.device
                site_handles.setdefault("down_proj", (mod._akr_ep_down, 1, 0, True))

    if (
        device is not None
        and not is_reload
        and (first_qrope is not None or site_handles)
    ):
        _warmup_all(device, rank, first_qrope, qrope_bs, site_handles)

    logger.info(
        "[track_b_epilogue] enabled=1 rank=%d wq_b_rope=%d wqa_wkv=%d wo_b=%d "
        "gate_up=%d down=%d min_m_override=%s",
        rank,
        n_qrope,
        n_wqa,
        n_wob,
        n_gu,
        n_dn,
        os.environ.get("VLLM_TRACK_B_EPILOGUE_MIN_M", "0"),
    )
