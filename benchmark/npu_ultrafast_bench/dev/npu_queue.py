"""Cross-platform file-locked async NPU job queue CLI.

Allows an optimization agent to submit NPU benchmark / gate jobs and immediately
continue authoring the next kernel variant while queued jobs execute in parallel.

Subcommands:
  - ``submit``:   Enqueue a command job (returns job_id JSON).
  - ``status``:   Inspect one job or list all jobs.
  - ``wait``:     Block until a job reaches a terminal state (with timeout).
  - ``logs``:     Read captured stdout/stderr log for a job.
  - ``cancel``:   Cancel a queued job (or terminate a running job).
  - ``run-next``: Dequeue and execute the next pending job (or ``--all``).

Uses cross-platform advisory file locking (``msvcrt.locking`` on Windows,
``fcntl.flock`` on Linux/macOS) and atomic temp-file replacement for state JSON.
"""

from __future__ import annotations

import argparse
import contextlib
import ctypes
import json
import os
import re
import signal
import subprocess
import sys
import time
import uuid
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Sequence


if os.name == "nt":
    import msvcrt
else:
    import fcntl


TERMINAL_STATES = frozenset({"succeeded", "failed", "cancelled"})
DEFAULT_DEVICE_GROUP = "a3_16die"


def is_pid_alive(pid: Optional[int]) -> bool:
    """Cross-platform process liveness check (detects dead or zombie PIDs)."""
    if pid is None or int(pid) <= 0:
        return False
    pid_i = int(pid)
    if os.name == "nt":
        PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
        STILL_ACTIVE = 259
        kernel32 = ctypes.windll.kernel32
        handle = kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, pid_i)
        if not handle:
            return False
        try:
            exit_code = ctypes.c_ulong()
            if not kernel32.GetExitCodeProcess(handle, ctypes.byref(exit_code)):
                return False
            return exit_code.value == STILL_ACTIVE
        finally:
            kernel32.CloseHandle(handle)
    else:
        try:
            os.kill(pid_i, 0)
        except ProcessLookupError:
            return False
        except PermissionError:
            return True
        except OSError:
            return False
        # On Linux, treat zombie processes as dead so stale running jobs can be reaped
        proc_stat = Path(f"/proc/{pid_i}/stat")
        if proc_stat.exists():
            try:
                content = proc_stat.read_text(encoding="utf-8", errors="ignore")
                rparen = content.rfind(")")
                if rparen != -1:
                    fields = content[rparen + 2 :].split()
                    if fields and fields[0] == "Z":
                        return False
            except OSError:
                pass
        return True


def _terminate_process_group(pid: int, pgid: Optional[int] = None) -> None:
    """Terminate an entire process group/tree safely on POSIX or Windows."""
    if os.name == "nt":
        try:
            subprocess.run(
                ["taskkill", "/F", "/T", "/PID", str(pid)],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=10,
                check=False,
            )
            return
        except Exception:
            pass
        try:
            os.kill(pid, signal.SIGTERM)
        except OSError:
            pass
    else:
        target_pgid = pgid if pgid and pgid > 0 else pid
        try:
            os.killpg(target_pgid, signal.SIGTERM)
        except OSError:
            try:
                os.kill(pid, signal.SIGTERM)
            except OSError:
                pass


def _sanitize_device_group(device_group: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_.-]+", "_", device_group.strip())
    return cleaned or DEFAULT_DEVICE_GROUP


@contextlib.contextmanager
def _file_lock(lock_path: Path, timeout_s: float = 15.0) -> Iterator[None]:
    """Cross-platform exclusive file lock compatible with Windows and Linux."""
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    fh = lock_path.open("a+b")
    start = time.monotonic()
    try:
        while True:
            try:
                if os.name == "nt":
                    fh.seek(0)
                    if fh.tell() == 0:
                        fh.write(b"\0")
                        fh.flush()
                    fh.seek(0)
                    msvcrt.locking(fh.fileno(), msvcrt.LK_NBLCK, 1)
                else:
                    fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except OSError:
                if time.monotonic() - start > timeout_s:
                    raise TimeoutError(f"Timed out acquiring queue lock {lock_path}")
                time.sleep(0.02)
        yield
    finally:
        try:
            if os.name == "nt":
                fh.seek(0)
                msvcrt.locking(fh.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
        except OSError:
            pass
        fh.close()


class NPUJobQueue:
    """File-locked JSON-backed NPU job queue."""

    def __init__(self, queue_dir: str | Path) -> None:
        self.queue_dir = Path(queue_dir)
        self.logs_dir = self.queue_dir / "logs"
        self.state_path = self.queue_dir / "queue_state.json"
        self.lock_path = self.queue_dir / ".queue.lock"
        self.queue_dir.mkdir(parents=True, exist_ok=True)
        self.logs_dir.mkdir(parents=True, exist_ok=True)

    def _device_lock_path(self, device_group: str) -> Path:
        return self.queue_dir / f".device_{_sanitize_device_group(device_group)}.lock"

    def _read_state_unlocked(self) -> Dict[str, Any]:
        if not self.state_path.exists():
            return {"jobs": {}, "device_locks": {}}
        raw = self.state_path.read_text(encoding="utf-8")
        if not raw.strip():
            return {"jobs": {}, "device_locks": {}}
        data = json.loads(raw)
        data.setdefault("jobs", {})
        data.setdefault("device_locks", {})
        return data

    def _write_state_unlocked(self, state: Dict[str, Any]) -> None:
        tmp = self.state_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(state, indent=2), encoding="utf-8")
        os.replace(tmp, self.state_path)

    def submit(
        self,
        command: Sequence[str] | str,
        *,
        name: Optional[str] = None,
        cwd: Optional[str] = None,
        device_group: str = DEFAULT_DEVICE_GROUP,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        job_id = f"npu-{uuid.uuid4().hex[:10]}"
        log_path = self.logs_dir / f"{job_id}.log"
        cmd_list = command if isinstance(command, str) else list(command)
        now = time.time()
        record: Dict[str, Any] = {
            "job_id": job_id,
            "name": name or job_id,
            "command": cmd_list,
            "cwd": cwd or os.getcwd(),
            "device_group": _sanitize_device_group(device_group),
            "status": "queued",
            "created_at": now,
            "started_at": None,
            "finished_at": None,
            "return_code": None,
            "pid": None,
            "pgid": None,
            "runner_pid": None,
            "reaped": False,
            "log_path": str(log_path),
            "metadata": metadata or {},
        }
        with _file_lock(self.lock_path):
            state = self._read_state_unlocked()
            state["jobs"][job_id] = record
            self._write_state_unlocked(state)
        return record

    def reap(self) -> List[Dict[str, Any]]:
        """Detect stale/dead ``running`` jobs via PID liveness check and release their locks."""
        reaped: List[Dict[str, Any]] = []
        with _file_lock(self.lock_path):
            state = self._read_state_unlocked()
            changed = False
            for job_id, job in state["jobs"].items():
                if job.get("status") != "running":
                    continue
                pid = job.get("pid")
                runner_pid = job.get("runner_pid")
                alive = is_pid_alive(pid) if pid is not None else is_pid_alive(runner_pid)
                if not alive:
                    job["status"] = "failed"
                    job["finished_at"] = time.time()
                    job["reaped"] = True
                    job["error"] = (
                        f"Stale running job reaped (pid={pid}, runner_pid={runner_pid} not alive)"
                    )
                    dg = job.get("device_group", DEFAULT_DEVICE_GROUP)
                    lock_info = state["device_locks"].get(dg)
                    if lock_info and lock_info.get("job_id") == job_id:
                        del state["device_locks"][dg]
                    reaped.append(dict(job))
                    changed = True

            # Clean orphaned device_locks pointing to non-running or dead jobs
            for dg in list(state["device_locks"].keys()):
                lock_info = state["device_locks"][dg]
                owner_id = lock_info.get("job_id")
                owner_job = state["jobs"].get(owner_id) if owner_id else None
                if owner_job is None or owner_job.get("status") != "running":
                    del state["device_locks"][dg]
                    changed = True

            if changed:
                self._write_state_unlocked(state)
        return reaped

    def status(self, job_id: Optional[str] = None) -> Any:
        with _file_lock(self.lock_path):
            state = self._read_state_unlocked()
            if job_id is not None:
                if job_id not in state["jobs"]:
                    raise KeyError(f"Job '{job_id}' not found")
                return state["jobs"][job_id]
            jobs = list(state["jobs"].values())
            jobs.sort(key=lambda j: j["created_at"])
            return jobs

    def logs(self, job_id: str, *, tail: Optional[int] = None) -> str:
        job = self.status(job_id)
        lp = Path(job["log_path"])
        if not lp.exists():
            return ""
        content = lp.read_text(encoding="utf-8", errors="replace")
        if tail is not None and tail > 0:
            lines = content.splitlines()
            return "\n".join(lines[-tail:]) + ("\n" if lines else "")
        return content

    def cancel(self, job_id: str) -> Dict[str, Any]:
        with _file_lock(self.lock_path):
            state = self._read_state_unlocked()
            if job_id not in state["jobs"]:
                raise KeyError(f"Job '{job_id}' not found")
            job = state["jobs"][job_id]
            if job["status"] in TERMINAL_STATES:
                return job
            pid = job.get("pid")
            pgid = job.get("pgid")
            was_running = job["status"] == "running"
            job["status"] = "cancelled"
            job["finished_at"] = time.time()
            dg = job.get("device_group", DEFAULT_DEVICE_GROUP)
            lock_info = state["device_locks"].get(dg)
            if lock_info and lock_info.get("job_id") == job_id:
                del state["device_locks"][dg]
            self._write_state_unlocked(state)
            result = dict(job)

        if was_running and pid:
            _terminate_process_group(int(pid), int(pgid) if pgid else None)
        return result

    def _is_device_group_busy_unlocked(self, state: Dict[str, Any], device_group: str) -> bool:
        lock_info = state["device_locks"].get(device_group)
        if not lock_info:
            return False
        owner_id = lock_info.get("job_id")
        owner_job = state["jobs"].get(owner_id) if owner_id else None
        if owner_job is None or owner_job.get("status") != "running":
            del state["device_locks"][device_group]
            return False
        pid = owner_job.get("pid") or lock_info.get("pid")
        runner_pid = owner_job.get("runner_pid") or lock_info.get("runner_pid")
        alive = is_pid_alive(pid) if pid is not None else is_pid_alive(runner_pid)
        return alive

    def run_next(
        self,
        *,
        device_group: Optional[str] = None,
        device_lock_timeout_s: float = 0.2,
    ) -> Optional[Dict[str, Any]]:
        """Dequeue the oldest runnable queued job, hold its device-group exclusive lock,
        and execute it in an isolated process group/session.
        """
        target_job: Optional[Dict[str, Any]] = None
        target_group: str = DEFAULT_DEVICE_GROUP
        with _file_lock(self.lock_path):
            state = self._read_state_unlocked()
            queued = [j for j in state["jobs"].values() if j["status"] == "queued"]
            if device_group is not None:
                wanted = _sanitize_device_group(device_group)
                queued = [j for j in queued if j.get("device_group", DEFAULT_DEVICE_GROUP) == wanted]
            queued.sort(key=lambda j: j["created_at"])

            for candidate in queued:
                dg = candidate.get("device_group", DEFAULT_DEVICE_GROUP)
                if self._is_device_group_busy_unlocked(state, dg):
                    continue
                target_job = candidate
                target_group = dg
                break

            if target_job is None:
                return None

            target_job["status"] = "running"
            target_job["started_at"] = time.time()
            target_job["runner_pid"] = os.getpid()
            state["device_locks"][target_group] = {
                "job_id": target_job["job_id"],
                "runner_pid": os.getpid(),
                "pid": None,
                "acquired_at": target_job["started_at"],
            }
            self._write_state_unlocked(state)

        assert target_job is not None
        job_id = target_job["job_id"]
        log_path = Path(target_job["log_path"])
        cmd = target_job["command"]
        use_shell = isinstance(cmd, str)
        dev_lock_path = self._device_lock_path(target_group)

        try:
            with _file_lock(dev_lock_path, timeout_s=device_lock_timeout_s):
                # Re-check under lock in case cancel() arrived right before Popen
                with _file_lock(self.lock_path):
                    state = self._read_state_unlocked()
                    if state["jobs"][job_id]["status"] == "cancelled":
                        if state["device_locks"].get(target_group, {}).get("job_id") == job_id:
                            del state["device_locks"][target_group]
                            self._write_state_unlocked(state)
                        return state["jobs"][job_id]

                popen_kwargs: Dict[str, Any] = {
                    "cwd": target_job["cwd"],
                    "shell": use_shell,
                    "stderr": subprocess.STDOUT,
                }
                if os.name == "nt":
                    popen_kwargs["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP
                else:
                    popen_kwargs["start_new_session"] = True

                with log_path.open("w", encoding="utf-8") as log_fh:
                    popen_kwargs["stdout"] = log_fh
                    proc = subprocess.Popen(cmd, **popen_kwargs)
                    pgid = proc.pid if os.name == "nt" else os.getpgid(proc.pid)

                    cancelled_during_spawn = False
                    with _file_lock(self.lock_path):
                        state = self._read_state_unlocked()
                        job = state["jobs"][job_id]
                        job["pid"] = proc.pid
                        job["pgid"] = pgid
                        if state["device_locks"].get(target_group, {}).get("job_id") == job_id:
                            state["device_locks"][target_group]["pid"] = proc.pid
                        if job["status"] == "cancelled":
                            cancelled_during_spawn = True
                        self._write_state_unlocked(state)

                    if cancelled_during_spawn:
                        _terminate_process_group(proc.pid, pgid)
                    rc = proc.wait()
        except TimeoutError:
            # Another OS process already holds the exclusive device file lock; put job back
            with _file_lock(self.lock_path):
                state = self._read_state_unlocked()
                job = state["jobs"][job_id]
                if job["status"] == "running":
                    job["status"] = "queued"
                    job["started_at"] = None
                    job["runner_pid"] = None
                if state["device_locks"].get(target_group, {}).get("job_id") == job_id:
                    del state["device_locks"][target_group]
                self._write_state_unlocked(state)
            return None

        with _file_lock(self.lock_path):
            state = self._read_state_unlocked()
            job = state["jobs"][job_id]
            if job["status"] != "cancelled":
                job["status"] = "succeeded" if rc == 0 else "failed"
            job["return_code"] = rc
            job["finished_at"] = time.time()
            if state["device_locks"].get(target_group, {}).get("job_id") == job_id:
                del state["device_locks"][target_group]
            self._write_state_unlocked(state)
            return job

    def wait(
        self,
        job_id: str,
        *,
        timeout_s: float = 60.0,
        poll_interval_s: float = 0.05,
    ) -> Dict[str, Any]:
        deadline = time.monotonic() + timeout_s
        while True:
            job = self.status(job_id)
            if job["status"] in TERMINAL_STATES:
                return job
            if time.monotonic() > deadline:
                raise TimeoutError(
                    f"Timed out after {timeout_s}s waiting for job '{job_id}' (status={job['status']})"
                )
            time.sleep(poll_interval_s)


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Cross-platform file-locked async NPU job queue CLI."
    )
    parser.add_argument(
        "--queue-dir",
        type=str,
        default=".npu_ultrafast_queue",
        help="Directory storing queue_state.json, lock file, and job logs.",
    )
    sub = parser.add_subparsers(dest="action", required=True)

    p_submit = sub.add_parser("submit", help="Submit a command job to the queue.")
    p_submit.add_argument("--name", type=str, default=None)
    p_submit.add_argument("--cwd", type=str, default=None)
    p_submit.add_argument(
        "--device-group",
        type=str,
        default=DEFAULT_DEVICE_GROUP,
        help="Exclusive device group lock name (default: a3_16die).",
    )
    p_submit.add_argument("command", nargs=argparse.REMAINDER)

    p_status = sub.add_parser("status", help="Show status of one job or all jobs.")
    p_status.add_argument("--job-id", type=str, default=None)

    p_wait = sub.add_parser("wait", help="Wait for a job to finish.")
    p_wait.add_argument("--job-id", type=str, required=True)
    p_wait.add_argument("--timeout", type=float, default=60.0)

    p_logs = sub.add_parser("logs", help="Print captured logs for a job.")
    p_logs.add_argument("--job-id", type=str, required=True)
    p_logs.add_argument("--tail", type=int, default=None)

    p_cancel = sub.add_parser("cancel", help="Cancel a queued or running job.")
    p_cancel.add_argument("--job-id", type=str, required=True)

    p_run = sub.add_parser("run-next", help="Execute next queued job.")
    p_run.add_argument("--all", action="store_true", default=False)
    p_run.add_argument("--device-group", type=str, default=None)

    sub.add_parser("reap", help="Reap dead/stale running jobs and release their device locks.")

    args = parser.parse_args(argv)
    q = NPUJobQueue(args.queue_dir)

    if args.action == "submit":
        cmd = list(args.command)
        if cmd and cmd[0] == "--":
            cmd = cmd[1:]
        if not cmd:
            parser.error("submit requires a command after -- or positional args")
        rec = q.submit(
            cmd,
            name=args.name,
            cwd=args.cwd,
            device_group=args.device_group,
        )
        print(json.dumps(rec, indent=2))
        return 0

    if args.action == "status":
        res = q.status(args.job_id)
        print(json.dumps(res, indent=2))
        return 0

    if args.action == "wait":
        res = q.wait(args.job_id, timeout_s=args.timeout)
        print(json.dumps(res, indent=2))
        return 0 if res["status"] == "succeeded" else 1

    if args.action == "logs":
        sys.stdout.write(q.logs(args.job_id, tail=args.tail))
        return 0

    if args.action == "cancel":
        res = q.cancel(args.job_id)
        print(json.dumps(res, indent=2))
        return 0

    if args.action == "reap":
        reaped = q.reap()
        print(json.dumps(reaped, indent=2))
        return 0

    if args.action == "run-next":
        ran: List[Dict[str, Any]] = []
        while True:
            job = q.run_next(device_group=args.device_group)
            if job is None:
                break
            ran.append(job)
            if not args.all:
                break
        print(json.dumps(ran, indent=2))
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
