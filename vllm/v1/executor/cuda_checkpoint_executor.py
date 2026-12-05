# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Deprecated: use `--sleep-checkpoint` with the mp executor backend."""

from vllm.config import VllmConfig
from vllm.logger import init_logger
from vllm.v1.executor.multiproc_executor import MultiprocExecutor

logger = init_logger(__name__)


class CUDACheckpointExecutor(MultiprocExecutor):
    """Deprecated alias for `MultiprocExecutor` with `sleep_checkpoint=True`."""

    def __init__(self, vllm_config: VllmConfig, monitor_workers: bool = True):
        logger.warning_once(
            "CUDACheckpointExecutor is deprecated; use --sleep-checkpoint instead."
        )
        vllm_config.model_config.sleep_checkpoint = True
        self.verify_sleep_checkpoint(vllm_config)
        super().__init__(vllm_config, monitor_workers)
