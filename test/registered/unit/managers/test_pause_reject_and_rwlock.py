import asyncio
import importlib.util
import os
import sys
import time
import unittest
from http import HTTPStatus
from pathlib import Path
from types import SimpleNamespace

REPO_ROOT = Path(__file__).resolve().parents[4]
SRT_ROOT = REPO_ROOT / "python" / "sglang" / "srt"


def _load_module_direct(module_name: str, file_path: Path):
    spec = importlib.util.spec_from_file_location(module_name, file_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


aio_rwlock = _load_module_direct(
    "sglang_aio_rwlock_under_test", SRT_ROOT / "utils" / "aio_rwlock.py"
)
RWLock = aio_rwlock.RWLock


class _MockHTTPException(Exception):
    def __init__(self, status_code: int, detail: str):
        super().__init__(detail)
        self.status_code = status_code
        self.detail = detail


class _PauseGateHarness:
    """Lightweight mirror of TokenizerManager's pause/continue/drain logic for
    zero-dependency local Mac mini verification."""

    def __init__(self):
        self.model_update_lock = RWLock()
        self.is_pause = False
        self.reject_new_requests_on_pause = False
        self.is_pause_cond = asyncio.Condition()
        self.abort_all_calls = 0
        self.dispatched_control_msgs = []
        self.active_readers: list[asyncio.Event] = []

    def should_reject_new_requests(self) -> bool:
        return self.is_pause and self.reject_new_requests_on_pause

    def abort_request(self, rid: str = "", abort_all: bool = False):
        if abort_all:
            self.abort_all_calls += 1
            for ev in list(self.active_readers):
                ev.set()

    async def _abort_all_until_unlocked(self, retry_timeout: float = 1.0):
        while True:
            self.abort_request(abort_all=True)
            if await self.model_update_lock.wait_unlocked(timeout=retry_timeout):
                break

    async def pause_generation(
        self, mode: str = "abort", reject_new_requests: bool = False
    ):
        async with self.is_pause_cond:
            self.is_pause = True
            self.reject_new_requests_on_pause = reject_new_requests
            if reject_new_requests:
                self.is_pause_cond.notify_all()
            if mode != "abort":
                self.dispatched_control_msgs.append(("pause", mode))
        if mode == "abort":
            await self._abort_all_until_unlocked()

    async def continue_generation(self):
        async with self.is_pause_cond:
            self.is_pause = False
            self.reject_new_requests_on_pause = False
            self.dispatched_control_msgs.append(("continue",))
            self.is_pause_cond.notify_all()

    async def apply_broadcast(self, is_pause: bool, reject_new_requests: bool = False):
        async with self.is_pause_cond:
            if is_pause:
                self.is_pause = True
                self.reject_new_requests_on_pause = reject_new_requests
                if reject_new_requests:
                    self.is_pause_cond.notify_all()
            else:
                self.is_pause = False
                self.reject_new_requests_on_pause = False
                self.is_pause_cond.notify_all()

    async def admit_request(self, hold_duration: float = 0.0) -> str:
        async with self.is_pause_cond:
            while self.is_pause:
                if self.reject_new_requests_on_pause:
                    raise _MockHTTPException(
                        status_code=HTTPStatus.SERVICE_UNAVAILABLE,
                        detail="Server generation is paused and rejecting new requests.",
                    )
                await self.is_pause_cond.wait()

        abort_ev = asyncio.Event()
        async with self.model_update_lock.reader_lock:
            self.active_readers.append(abort_ev)
            try:
                if hold_duration > 0:
                    try:
                        await asyncio.wait_for(abort_ev.wait(), timeout=hold_duration)
                        return "aborted"
                    except asyncio.TimeoutError:
                        return "completed"
                return "completed"
            finally:
                self.active_readers.remove(abort_ev)


class TestRWLockWaitUnlocked(unittest.IsolatedAsyncioTestCase):
    async def test_wait_unlocked_immediate_when_free(self):
        lock = RWLock()
        t0 = time.perf_counter()
        self.assertTrue(await lock.wait_unlocked(timeout=1.0))
        self.assertLess(time.perf_counter() - t0, 0.05)

    async def test_wait_unlocked_wakes_immediately_on_last_reader_release(self):
        lock = RWLock()
        acquired = asyncio.Event()

        async def reader():
            async with lock.reader_lock:
                acquired.set()
                await asyncio.sleep(0.02)

        task = asyncio.create_task(reader())
        await acquired.wait()

        t0 = time.perf_counter()
        unlocked = await lock.wait_unlocked(timeout=1.0)
        elapsed = time.perf_counter() - t0
        await task

        self.assertTrue(unlocked)
        # Must wake right after the 20ms reader finishes, far below the legacy 1.0s poll.
        self.assertLess(elapsed, 0.2)

    async def test_wait_unlocked_timeout_returns_false_and_preserves_lock(self):
        lock = RWLock()
        acquired = asyncio.Event()
        release = asyncio.Event()

        async def writer():
            async with lock.writer_lock:
                acquired.set()
                await release.wait()

        task = asyncio.create_task(writer())
        await acquired.wait()

        self.assertFalse(await lock.wait_unlocked(timeout=0.03))
        self.assertTrue(await lock.is_locked())

        release.set()
        self.assertTrue(await lock.wait_unlocked(timeout=0.5))
        await task
        self.assertFalse(await lock.is_locked())


class TestPauseRejectAndDrain(unittest.IsolatedAsyncioTestCase):
    async def test_pause_abort_drains_without_1s_polling_stall(self):
        harness = _PauseGateHarness()

        # Simulate an in-flight request that takes 15ms to unwind after abort_all.
        started = asyncio.Event()

        async def slow_unwinding_request():
            async with harness.model_update_lock.reader_lock:
                ev = asyncio.Event()
                harness.active_readers.append(ev)
                started.set()
                await ev.wait()
                await asyncio.sleep(0.015)
                harness.active_readers.remove(ev)

        req_task = asyncio.create_task(slow_unwinding_request())
        await started.wait()

        t0 = time.perf_counter()
        await harness.pause_generation(mode="abort", reject_new_requests=True)
        elapsed = time.perf_counter() - t0
        await req_task

        self.assertEqual(harness.abort_all_calls, 1)
        self.assertLess(elapsed, 0.2)

    async def test_reject_new_requests_returns_503_even_during_drain(self):
        harness = _PauseGateHarness()
        started = asyncio.Event()
        allow_finish = asyncio.Event()

        async def draining_request():
            async with harness.model_update_lock.reader_lock:
                started.set()
                await allow_finish.wait()

        in_flight = asyncio.create_task(draining_request())
        await started.wait()

        pause_task = asyncio.create_task(
            harness.pause_generation(mode="abort", reject_new_requests=True)
        )
        # Let pause_generation acquire is_pause_cond, set flags, and enter drain.
        await asyncio.sleep(0.01)

        self.assertTrue(harness.should_reject_new_requests())
        with self.assertRaises(_MockHTTPException) as ctx:
            await harness.admit_request()
        self.assertEqual(ctx.exception.status_code, HTTPStatus.SERVICE_UNAVAILABLE)

        allow_finish.set()
        await pause_task
        await in_flight

        await harness.continue_generation()
        self.assertFalse(harness.should_reject_new_requests())
        self.assertEqual(await harness.admit_request(), "completed")

    async def test_legacy_pause_blocks_until_continue_or_upgrade_to_reject(self):
        harness = _PauseGateHarness()
        await harness.pause_generation(mode="retract", reject_new_requests=False)

        queued_req = asyncio.create_task(harness.admit_request())
        await asyncio.sleep(0.01)
        self.assertFalse(queued_req.done())

        # Upgrading pause to reject_new_requests=True wakes queued requests with 503.
        await harness.pause_generation(mode="retract", reject_new_requests=True)
        with self.assertRaises(_MockHTTPException) as ctx:
            await queued_req
        self.assertEqual(ctx.exception.status_code, HTTPStatus.SERVICE_UNAVAILABLE)

    async def test_multi_tokenizer_broadcast_propagates_reject_flag(self):
        harness = _PauseGateHarness()
        await harness.apply_broadcast(is_pause=True, reject_new_requests=True)
        self.assertTrue(harness.should_reject_new_requests())

        with self.assertRaises(_MockHTTPException) as ctx:
            await harness.admit_request()
        self.assertEqual(ctx.exception.status_code, HTTPStatus.SERVICE_UNAVAILABLE)

        await harness.apply_broadcast(is_pause=False)
        self.assertFalse(harness.should_reject_new_requests())
        self.assertEqual(await harness.admit_request(), "completed")


class TestSGLangWireSchemaIfAvailable(unittest.TestCase):
    def test_io_struct_fields_when_sglang_deps_installed(self):
        if sys.version_info < (3, 10):
            self.skipTest("sglang requires Python 3.10+ for runtime imports")
        try:
            sys.path.insert(0, str(REPO_ROOT / "python"))
            from sglang.srt.managers.io_struct import (
                PauseContinueBroadcastReq,
                PauseGenerationReqInput,
            )
        except ImportError:
            self.skipTest("sglang runtime dependencies not installed in this Python")

        req_default = PauseGenerationReqInput()
        self.assertEqual(req_default.mode, "abort")
        self.assertFalse(req_default.reject_new_requests)

        req_reject = PauseGenerationReqInput(mode="retract", reject_new_requests=True)
        self.assertEqual(req_reject.mode, "retract")
        self.assertTrue(req_reject.reject_new_requests)

        bcast = PauseContinueBroadcastReq(is_pause=True, reject_new_requests=True)
        self.assertTrue(bcast.is_pause)
        self.assertTrue(bcast.reject_new_requests)


if __name__ == "__main__":
    unittest.main()
