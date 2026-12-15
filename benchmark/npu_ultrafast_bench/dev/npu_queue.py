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
import json
import os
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

    def _read_state_unlocked(self) -> Dict[str, Any]:
        if not self.state_path.exists():
            return {"jobs": {}}
        raw = self.state_path.read_text(encoding="utf-8")
        if not raw.strip():
            return {"jobs": {}}
        return json.loads(raw)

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
            "status": "queued",
            "created_at": now,
            "started_at": None,
            "finished_at": None,
            "return_code": None,
            "pid": None,
            "log_path": str(log_path),
            "metadata": metadata or {},
        }
        with _file_lock(self.lock_path):
            state = self._read_state_unlocked()
            state["jobs"][job_id] = record
            self._write_state_unlocked(state)
        return record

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
            if job["status"] == "running" and pid:
                try:
                    os.kill(int(pid), signal.SIGTERM)
                except OSError:
                    pass
            job["status"] = "cancelled"
            job["finished_at"] = time.time()
            self._write_state_unlocked(state)
            return job

    def run_next(self) -> Optional[Dict[str, Any]]:
        """Dequeue the oldest queued job and execute it, capturing logs."""
        target_job: Optional[Dict[str, Any]] = None
        with _file_lock(self.lock_path):
            state = self._read_state_unlocked()
            queued = [j for j in state["jobs"].values() if j["status"] == "queued"]
            queued.sort(key=lambda j: j["created_at"])
            if not queued:
                return None
            target_job = queued[0]
            target_job["status"] = "running"
            target_job["started_at"] = time.time()
            self._write_state_unlocked(state)

        assert target_job is not None
        job_id = target_job["job_id"]
        log_path = Path(target_job["log_path"])
        cmd = target_job["command"]
        use_shell = isinstance(cmd, str)

        with log_path.open("w", encoding="utf-8") as log_fh:
            proc = subprocess.Popen(
                cmd,
                cwd=target_job["cwd"],
                shell=use_shell,
                stdout=log_fh,
                stderr=subprocess.STDOUT,
            )
            with _file_lock(self.lock_path):
                state = self._read_state_unlocked()
                state["jobs"][job_id]["pid"] = proc.pid
                self._write_state_unlocked(state)

            rc = proc.wait()

        with _file_lock(self.lock_path):
            state = self._read_state_unlocked()
            job = state["jobs"][job_id]
            if job["status"] != "cancelled":
                job["status"] = "succeeded" if rc == 0 else "failed"
            job["return_code"] = rc
            job["finished_at"] = time.time()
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

    args = parser.parse_args(argv)
    q = NPUJobQueue(args.queue_dir)

    if args.action == "submit":
        cmd = list(args.command)
        if cmd and cmd[0] == "--":
            cmd = cmd[1:]
        if not cmd:
            parser.error("submit requires a command after -- or positional args")
        rec = q.submit(cmd, name=args.name, cwd=args.cwd)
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

    if args.action == "run-next":
        ran: List[Dict[str, Any]] = []
        while True:
            job = q.run_next()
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
