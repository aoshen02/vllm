# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU tests for the sleep checkpoint policy of the multiprocessing executor."""

import multiprocessing
import threading
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from typing import Any

import cloudpickle
import pytest

from vllm.engine.arg_utils import EngineArgs
from vllm.utils import numa_utils
from vllm.v1.executor.cuda_checkpoint_executor import CUDACheckpointExecutor
from vllm.v1.executor.multiproc_executor import (
    MultiprocExecutor,
    WorkerProc,
    _validate_nccl_checkpoint,
)
from vllm.v1.executor.uniproc_executor import UniProcExecutor

PIDS = [11, 22]
NCCL_AWAKE = ("_validate_nccl_checkpoint", False)
NCCL_SUSPENDED = ("_validate_nccl_checkpoint", True)
TP2_SUSPEND_ENV = {
    "NCCL_IB_DISABLE": "1",
    "NCCL_CUMEM_ENABLE": "1",
    "NCCL_CUMEM_HOST_ENABLE": "0",
    "NCCL_NVLS_ENABLE": "0",
    "VLLM_ALLREDUCE_USE_FLASHINFER": "0",
    "VLLM_ALLREDUCE_USE_SYMM_MEM": "0",
    "VLLM_ALLREDUCE_USE_FLASHINFER_PCIE_IPC": "0",
    "VLLM_USE_NCCL_SYMM_MEM": "0",
}


def _config(tp=1, suspend=False, fusion=False, sleep_checkpoint=True, **parallel):
    return SimpleNamespace(
        compilation_config=SimpleNamespace(
            mode=3 if fusion else 0,
            pass_config=SimpleNamespace(fuse_allreduce_rms=fusion),
        ),
        parallel_config=SimpleNamespace(
            **{
                "tensor_parallel_size": tp,
                "world_size": tp,
                "nnodes": 1,
                "decode_context_parallel_size": 1,
                "prefill_context_parallel_size": 1,
                "pipeline_parallel_size": 1,
                "data_parallel_size": 1,
                "disable_custom_all_reduce": True,
                "enable_expert_parallel": False,
                "enable_fault_tolerance": False,
                "worker_cls": "vllm.v1.worker.gpu_worker.Worker",
                **parallel,
            }
        ),
        model_config=SimpleNamespace(
            enable_sleep_mode=True,
            enable_nccl_comm_suspend=suspend,
            sleep_mode_backend="cumem",
            sleep_checkpoint=sleep_checkpoint,
        ),
        weight_transfer_config=None,
        kv_transfer_config=None,
        ec_transfer_config=None,
        **dict.fromkeys(
            (
                "cache_config",
                "lora_config",
                "load_config",
                "scheduler_config",
                "device_config",
                "speculative_config",
                "observability_config",
            )
        ),
    )


class _Proc:
    def __init__(self, pid):
        self.pid, self.exitcode = pid, None

    def is_alive(self):
        return self.exitcode is None

    def kill(self):
        self.exitcode = -9

    def join(self, timeout=None):
        pass


class _Workers:
    """Fake worker transport: records each worker RPC and replies success."""

    def __init__(self, calls):
        self.calls, self.call_id, self.timeouts = calls, 0, {}

    def enqueue(self, payload):
        self.call_id, method, args, kwargs, _ = payload
        if isinstance(method, bytes):
            method = cloudpickle.loads(method).__name__
        self.method = method
        self.calls.append((method, *args, *kwargs.values()))

    def dequeue(self, timeout=None):
        self.timeouts[self.method] = timeout
        return self.call_id, WorkerProc.ResponseStatus.SUCCESS, None

    def shutdown(self):
        pass


@pytest.fixture
def make_executor(monkeypatch):
    calls: list[tuple[Any, ...]] = []

    class Checkpointer:
        def checkpoint(self, pids):
            calls.append(("checkpoint", pids))

        def restore(self):
            calls.append(("restore",))

        def close(self):
            calls.append(("close",))

    def init_workers(self):
        self.is_failed, self.failure_callback = False, None
        self.futures_queue = deque()
        self.transport = _Workers(calls)
        self.rpc_broadcast_mq = self.transport
        self.response_mqs = [self.transport] * len(PIDS)
        self.workers = [
            SimpleNamespace(proc=_Proc(pid), death_writer=None, worker_response_mq=None)
            for pid in PIDS
        ]

    monkeypatch.setattr(
        "vllm.platforms.current_platform.process_checkpointer", lambda: Checkpointer
    )
    monkeypatch.setattr(MultiprocExecutor, "_init_executor", init_workers)

    def make(config=None, executor_cls=MultiprocExecutor):
        return executor_cls(config or _config(), monitor_workers=False), calls

    return make


class TestCheckpointLifecycle:
    @pytest.mark.parametrize(
        "config,flashinfer,checkpoint_rpcs",
        [
            (_config(), "0", ([], [], [], [])),
            (
                _config(tp=2, suspend=True),
                "0",
                ([NCCL_AWAKE], [NCCL_SUSPENDED], [], [NCCL_AWAKE]),
            ),
            (
                _config(tp=2, suspend=True),
                "1",
                (
                    [NCCL_AWAKE],
                    [NCCL_SUSPENDED, ("checkpoint_prepare",)],
                    [("checkpoint_restore",)],
                    [NCCL_AWAKE],
                ),
            ),
        ],
        ids=["tp1", "tp2-nccl-suspend", "tp2-flashinfer"],
    )
    def test_one_checkpoint_per_sleep_and_restore_before_worker_wake(
        self, make_executor, monkeypatch, config, flashinfer, checkpoint_rpcs
    ):
        monkeypatch.setenv("VLLM_ALLREDUCE_USE_FLASHINFER", flashinfer)
        obj, calls = make_executor(config)
        before_sleep, before_checkpoint, after_restore, after_wake = checkpoint_rpcs
        obj.sleep()
        obj.sleep()
        obj.wake_up(["weights"])
        obj.wake_up(["kv_cache"])
        assert calls == [
            *before_sleep,
            ("sleep", 1),
            *before_checkpoint,
            ("checkpoint", PIDS),
            ("restore",),
            *after_restore,
            ("wake_up", ["weights"]),
            *after_wake,
            ("wake_up", ["kv_cache"]),
            *after_wake,
        ]
        assert not obj.is_sleeping and not obj.is_failed
        assert obj.transport.timeouts["sleep"] == pytest.approx(120, abs=5)

    def test_kv_first_partial_wake_then_sleep_is_noop(self, make_executor):
        obj, calls = make_executor()
        obj.sleep()
        obj.wake_up(["kv_cache"])
        obj.sleep()
        obj.wake_up(["weights"])
        assert calls == [
            ("sleep", 1),
            ("checkpoint", PIDS),
            ("restore",),
            ("wake_up", ["kv_cache"]),
            ("wake_up", ["weights"]),
        ]

    def test_without_policy_sleep_never_checkpoints(self, make_executor):
        obj, calls = make_executor(_config(sleep_checkpoint=False))
        obj.sleep(2)
        obj.wake_up()
        assert calls == [("sleep", 2), ("wake_up", None)]
        assert obj.transport.timeouts["sleep"] is None

    @pytest.mark.parametrize(
        "action,error",
        [
            (lambda obj: obj.sleep(2), ValueError),
            (lambda obj: (obj.sleep(), obj.wake_up(["invalid"])), ValueError),
        ],
        ids=["level-2", "invalid-tag"],
    )
    def test_rejected_request_does_not_touch_process_state(
        self, make_executor, action, error
    ):
        obj, calls = make_executor()
        with pytest.raises(error):
            action(obj)
        assert ("restore",) not in calls and not obj.is_failed


class TestCheckpointedWorkers:
    @pytest.mark.parametrize("non_block", [False, True], ids=["blocking", "future"])
    @pytest.mark.parametrize(
        "method", ["synchronize_device", "reset_mm_cache", "reset_encoder_cache"]
    )
    def test_repeated_pause_is_acknowledged_without_worker_rpc(
        self, make_executor, method, non_block
    ):
        obj, calls = make_executor()
        obj.sleep()
        count = len(calls)
        result = obj.collective_rpc(method, non_block=non_block)
        assert (result.result() if non_block else result) == [None, None]
        obj.check_health()
        assert len(calls) == count

    def test_other_rpcs_rejected_until_wake(self, make_executor):
        obj, _ = make_executor()
        obj.sleep()
        with pytest.raises(RuntimeError, match="checkpointed"):
            obj.collective_rpc("profile")
        obj.wake_up()
        obj.collective_rpc("profile")

    def test_failed_executor_never_acknowledges_pause(self, make_executor):
        obj, _ = make_executor()
        obj.sleep()
        obj.is_failed = True
        for call in (
            lambda: obj.collective_rpc("synchronize_device"),
            obj.check_health,
        ):
            with pytest.raises(RuntimeError, match="failed"):
                call()


class TestCheckpointFailure:
    @pytest.mark.parametrize("stage", ["checkpoint", "restore"])
    def test_failure_kills_workers_and_refuses_further_calls(
        self, make_executor, monkeypatch, stage
    ):
        obj, calls = make_executor()
        failures = []
        obj.register_failure_callback(lambda: failures.append(True))
        if stage == "restore":
            obj.sleep()

        def fail(*args):
            raise RuntimeError(f"partial {stage}")

        monkeypatch.setattr(obj._checkpointer_cls, stage, fail)
        with pytest.raises(RuntimeError, match=f"partial {stage}"):
            obj.sleep() if stage == "checkpoint" else obj.wake_up()
        assert obj.is_failed and failures == [True] and ("close",) in calls
        assert all(w.proc.exitcode == -9 for w in obj.workers)
        count = len(calls)
        for call in (obj.sleep, obj.wake_up):
            with pytest.raises(RuntimeError, match="failed"):
                call()
        assert len(calls) == count

    def test_shutdown_kills_checkpointed_workers_without_restore(self, make_executor):
        obj, calls = make_executor()
        obj.sleep()
        obj.shutdown()
        assert calls[-1] == ("close",) and ("restore",) not in calls
        assert all(w.proc.exitcode == -9 for w in obj.workers)

    def test_monitor_shutdown_waits_for_inflight_checkpoint(
        self, make_executor, monkeypatch
    ):
        obj, calls = make_executor()
        entered, release = threading.Event(), threading.Event()
        lock, contended = obj._checkpoint_lock, threading.Event()

        class ObservedLock:
            def __enter__(self):
                if not lock.acquire(blocking=False):
                    contended.set()
                    assert lock.acquire(timeout=10)

            def __exit__(self, *exc):
                lock.release()

        def checkpoint(self, pids):
            entered.set()
            assert release.wait(10)

        obj._checkpoint_lock = ObservedLock()
        monkeypatch.setattr(obj._checkpointer_cls, "checkpoint", checkpoint)
        with ThreadPoolExecutor(max_workers=2) as pool:
            sleeper = pool.submit(obj.sleep)
            try:
                assert entered.wait(10)
                closer = pool.submit(obj.shutdown)
                assert contended.wait(5)
                assert ("close",) not in calls
            finally:
                release.set()
            sleeper.result(timeout=10)
            closer.result(timeout=10)
        assert calls[-1] == ("close",)

    def test_kill_reaps_real_processes(self):
        ctx = multiprocessing.get_context("spawn")
        processes = [ctx.Process(target=time.sleep, args=(60,)) for _ in range(2)]
        try:
            for proc in processes:
                proc.start()
            MultiprocExecutor._kill_worker_procs(processes)
            assert all(proc.exitcode is not None for proc in processes)
        finally:
            for proc in processes:
                if proc.is_alive():
                    proc.kill()
                proc.join(timeout=5)
                proc.close()


class TestStartupValidation:
    @pytest.mark.parametrize(
        "p2p,shm,tp,nvls,suspend,fusion,backend,accepted",
        [
            pytest.param("0", "1", 2, "0", True, False, None, True, id="p2p-only"),
            pytest.param("0", "0", 3, "0", True, False, None, True, id="p2p-and-shm"),
            pytest.param("1", "0", 8, "0", True, False, None, True, id="shm-only"),
            pytest.param(None, None, 2, "0", True, False, None, True, id="defaults"),
            pytest.param("0", "0", 2, "0", True, True, "trtllm", True, id="trtllm"),
            pytest.param("0", "0", 2, "1", True, False, None, False, id="nvls"),
            pytest.param("0", "0", 2, "0", False, False, None, False, id="no-suspend"),
            pytest.param(
                "0", "0", 2, "0", True, True, None, False, id="fusion-default"
            ),
            pytest.param("0", "0", 2, "0", True, True, "mnnvl", False, id="mnnvl"),
        ],
    )
    def test_transport_requires_suspension_and_no_nvls(
        self, monkeypatch, p2p, shm, tp, nvls, suspend, fusion, backend, accepted
    ):
        monkeypatch.setattr(
            "vllm.platforms.current_platform.process_checkpointer", lambda: object
        )
        env = {
            **TP2_SUSPEND_ENV,
            "NCCL_P2P_DISABLE": p2p,
            "NCCL_SHM_DISABLE": shm,
            "NCCL_NVLS_ENABLE": nvls,
            "VLLM_FLASHINFER_ALLREDUCE_BACKEND": backend,
        }
        for key, value in env.items():
            if value is None:
                monkeypatch.delenv(key, raising=False)
            else:
                monkeypatch.setenv(key, value)
        config = _config(tp=tp, suspend=suspend, fusion=fusion)
        if accepted:
            MultiprocExecutor.verify_sleep_checkpoint(config)
        else:
            with pytest.raises(ValueError, match="NCCL checkpoint configuration"):
                MultiprocExecutor.verify_sleep_checkpoint(config)

    @pytest.mark.parametrize(
        "component,field,value",
        [
            ("parallel_config", "tensor_parallel_size", 0),
            ("parallel_config", "nnodes", 2),
            ("parallel_config", "data_parallel_size", 2),
            ("parallel_config", "enable_expert_parallel", True),
            ("parallel_config", "worker_cls", "custom.Worker"),
            ("model_config", "sleep_mode_backend", "custom"),
            ("model_config", "enable_sleep_mode", False),
            (None, "weight_transfer_config", object()),
            ("platform", "process_checkpointer", None),
        ],
        ids=lambda v: v if isinstance(v, str) else None,
    )
    def test_unsupported_configuration_fails_before_workers(
        self, make_executor, monkeypatch, component, field, value
    ):
        config = _config(sleep_checkpoint=False)
        if component == "platform":
            monkeypatch.setattr(
                "vllm.platforms.current_platform.process_checkpointer", lambda: value
            )
        else:
            setattr(getattr(config, component) if component else config, field, value)
        with pytest.raises(ValueError, match="sleep_checkpoint"):
            MultiprocExecutor.verify_sleep_checkpoint(config)
        initialized = []
        monkeypatch.setattr(
            MultiprocExecutor, "_init_executor", lambda self: initialized.append(1)
        )
        with pytest.raises(ValueError, match="sleep_checkpoint"):
            make_executor(config, CUDACheckpointExecutor)
        assert config.model_config.sleep_checkpoint and not initialized

    def test_deprecated_executor_enables_policy(self, make_executor):
        obj, calls = make_executor(
            _config(sleep_checkpoint=False), CUDACheckpointExecutor
        )
        obj.sleep()
        assert ("checkpoint", PIDS) in calls

    def test_in_process_executor_rejected(self):
        with pytest.raises(ValueError, match="mp distributed executor backend"):
            UniProcExecutor.verify_sleep_checkpoint(_config())

    def test_flag_selects_mp_executor_and_numa_auto_binding(self, monkeypatch):
        monkeypatch.setattr(
            "vllm.platforms.current_platform.process_checkpointer", lambda: object
        )
        args = dict(model="facebook/opt-125m", enable_sleep_mode=True)
        parallel = EngineArgs(**args, sleep_checkpoint=True).create_engine_config()
        parallel = parallel.parallel_config
        assert parallel.distributed_executor_backend == "mp"
        monkeypatch.setattr("shutil.which", lambda name: "/usr/bin/numactl")
        monkeypatch.setenv("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
        monkeypatch.setattr(numa_utils, "_is_auto_numa_available", lambda **kw: True)
        monkeypatch.setattr(numa_utils, "get_auto_numa_nodes", lambda: [0])
        monkeypatch.setattr("vllm.platforms.current_platform.device_count", lambda: 1)
        monkeypatch.setattr(numa_utils.Path, "read_text", lambda path: "0-7")
        assert numa_utils._can_auto_bind(parallel, local_rank=0)
        with pytest.raises(ValueError, match="mp distributed executor backend"):
            EngineArgs(
                **args, sleep_checkpoint=True, distributed_executor_backend="uni"
            ).create_engine_config()


@pytest.mark.parametrize(
    "has_symbols,actual,expected",
    [(False, True, True), (True, False, True), (True, True, False)],
    ids=["missing-symbols", "not-suspended", "still-suspended"],
)
def test_validate_rejects_missing_or_inconsistent_nccl(
    monkeypatch, has_symbols, actual, expected
):
    comm = SimpleNamespace(
        available=True,
        disabled=False,
        _suspended=actual,
        nccl=SimpleNamespace(has_symbol=lambda _: has_symbols),
    )
    group = SimpleNamespace(device_communicator=SimpleNamespace(pynccl_comm=comm))
    monkeypatch.setattr(
        "vllm.v1.executor.multiproc_executor.get_tp_group", lambda: group
    )
    with pytest.raises(RuntimeError, match="active suspend/resume"):
        _validate_nccl_checkpoint(None, expected)
