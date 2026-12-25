"""SENECA-compatible non-intrusive GPU file locking (`gpu{idx}.lock`).

Matches the exact POSIX `flock` convention used by `seneca.coordinator.lab_replay_worker`
(e.g. `/home/drluc/seneca-v17-falcon/gpu0.lock` & `gpu1.lock`) so MoE lab experiments
never collide with active SENECA-LM cross-check runs.
"""
from __future__ import annotations

from contextlib import AbstractContextManager
import os
from pathlib import Path
import time
from typing import Sequence

try:
    import fcntl  # type: ignore

    _HAS_FCNTL = True
except ImportError:
    fcntl = None  # type: ignore
    _HAS_FCNTL = False


class GpuLockBusyError(RuntimeError):
    """Raised when a GPU lock cannot be acquired in non-blocking mode or within timeout."""


class GpuFileLock(AbstractContextManager["GpuFileLock"]):
    """Exclusive POSIX `flock` guard around `<lock_dir>/gpu<device_index>.lock`.

    On platforms without `fcntl` (Windows) or when `lock_dir` is `None`, acts as a safe no-op
    so scripts stay 100% portable across Windows, Linux, and macOS.
    """

    def __init__(
        self,
        lock_dir: str | Path | None,
        device_index: int = 0,
        wait: bool = True,
        poll_sec: float = 5.0,
        timeout_sec: float | None = None,
    ):
        self.lock_dir = Path(lock_dir) if lock_dir is not None else None
        self.device_index = int(device_index)
        self.wait = bool(wait)
        self.poll_sec = max(0.1, float(poll_sec))
        self.timeout_sec = None if timeout_sec is None else max(0.0, float(timeout_sec))
        self._fh = None

    @property
    def lock_path(self) -> Path | None:
        if self.lock_dir is None:
            return None
        return self.lock_dir / f"gpu{self.device_index}.lock"

    def acquire(self) -> "GpuFileLock":
        if self.lock_dir is None or not _HAS_FCNTL:
            return self
        self.lock_dir.mkdir(parents=True, exist_ok=True)
        path = self.lock_dir / f"gpu{self.device_index}.lock"
        fh = path.open("a")
        deadline = None if self.timeout_sec is None else (time.monotonic() + self.timeout_sec)
        announced = False
        while True:
            try:
                fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                self._fh = fh
                return self
            except BlockingIOError:
                if not self.wait:
                    fh.close()
                    raise GpuLockBusyError(f"GPU {self.device_index} lock is busy: {path}")
                if deadline is not None and time.monotonic() >= deadline:
                    fh.close()
                    raise GpuLockBusyError(f"Timed out waiting for GPU {self.device_index} lock: {path}")
                if not announced:
                    print(f"[gpu_lock] GPU {self.device_index} busy ({path}); waiting politely...", flush=True)
                    announced = True
                time.sleep(self.poll_sec)

    def release(self) -> None:
        if self._fh is not None:
            try:
                if _HAS_FCNTL:
                    fcntl.flock(self._fh.fileno(), fcntl.LOCK_UN)
            finally:
                self._fh.close()
                self._fh = None

    def __enter__(self) -> "GpuFileLock":
        return self.acquire()

    def __exit__(self, exc_type, exc, tb) -> None:
        self.release()


def acquire_any_free_gpu(
    lock_dir: str | Path | None,
    candidates: Sequence[int] = (1, 0),
    wait: bool = True,
    poll_sec: float = 5.0,
    timeout_sec: float | None = None,
) -> tuple[int, GpuFileLock]:
    """Acquires the first unlocked GPU from `candidates` (defaults to GPU 1 first, then GPU 0)."""
    if not candidates:
        raise ValueError("candidates must contain at least one GPU index")
    if lock_dir is None or not _HAS_FCNTL:
        idx = int(candidates[0])
        return idx, GpuFileLock(None, idx)

    deadline = None if timeout_sec is None else (time.monotonic() + timeout_sec)
    announced = False
    while True:
        for idx in candidates:
            lock = GpuFileLock(lock_dir, int(idx), wait=False)
            try:
                lock.acquire()
                return int(idx), lock
            except GpuLockBusyError:
                continue
        if not wait:
            raise GpuLockBusyError(f"All candidate GPUs {list(candidates)} are currently locked in {lock_dir}")
        if deadline is not None and time.monotonic() >= deadline:
            raise GpuLockBusyError(f"Timed out waiting for any GPU in {list(candidates)}")
        if not announced:
            print(f"[gpu_lock] All candidate GPUs {list(candidates)} busy; waiting...", flush=True)
            announced = True
        time.sleep(max(0.2, float(poll_sec)))
