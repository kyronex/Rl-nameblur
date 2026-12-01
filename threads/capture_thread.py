# threads/capture_thread.py
from __future__ import annotations

import logging
import threading
import time
from collections import deque
from enum import Enum, auto
from typing import Optional, Tuple

import numpy as np
from capture.base import CaptureSource, GrabResult, GrabStatus
from bench import bench
from config import cfg

log = logging.getLogger("threads.capture_thread")

class FrameWaitStatus(Enum):
    FRAME = auto()
    TIMEOUT = auto()
    STOPPED = auto()


class CaptureThread:
    """Capture en continu avec publication atomique (P05.7.1 : GrabStatus,
    horodatage dans la source et gestion des erreurs consécutives)."""

    def __init__(self, source: CaptureSource, target_fps: int = 120,max_consecutive_errors: int = 30) -> None:
        if max_consecutive_errors < 1:
            raise ValueError(f"max_consecutive_errors doit être >= 1 (reçu {max_consecutive_errors})")
        self._source: CaptureSource = source
        self._target_fps: int = target_fps
        self._latest_frame: Optional[np.ndarray] = None
        self._latest_ts: float = 0.0
        self._frame_id: int = 0
        self._frame_lock = threading.Lock()
        self._frame_condition = threading.Condition(self._frame_lock)
        self._running: bool = False
        self._thread: Optional[threading.Thread] = None
        self.stop_reason: Optional[str] = None
        self._max_consecutive_errors: int = max_consecutive_errors

        ring_size = cfg.get("debug.bench.frame_dumper.ring_size", 240)
        self._ring_enabled = cfg.get("debug.bench.frame_dumper.enabled", False)
        self._frame_ring: Optional[deque] = (deque(maxlen=ring_size) if self._ring_enabled else None)

    def start(self) -> None:
        self._source.start(target_fps=self._target_fps)
        with self._frame_condition:
            self._running = True
            self.stop_reason = None
        self._thread = threading.Thread(target=self._worker, daemon=True)
        self._thread.start()
        log.info(
            f"[CaptureThread] Démarré @ {self._target_fps} fps cible "
            f"(source={self._source.name})"
        )

    def stop(self) -> None:
        with self._frame_condition:
            if self.stop_reason is None:
                self.stop_reason = "requested"
            self._running = False
            self._frame_condition.notify_all()
        if self._thread:
            self._thread.join(timeout=2.0)
        self._source.stop()
        log.info("[CaptureThread] Arrêté")

    def wait_for_frame(self, last_id: int, timeout: float) -> Tuple[FrameWaitStatus, int, float, Optional[np.ndarray]]:
        """Attend une frame plus récente, un timeout ou l'arrêt du thread."""
        deadline = time.perf_counter() + max(0.0, timeout)
        with self._frame_condition:
            while True:
                if not self._running:
                    return FrameWaitStatus.STOPPED, self._frame_id, self._latest_ts, self._latest_frame
                if self._latest_frame is not None and self._frame_id > last_id:
                    return FrameWaitStatus.FRAME, self._frame_id, self._latest_ts, self._latest_frame
                remaining = deadline - time.perf_counter()
                if remaining <= 0.0:
                    return FrameWaitStatus.TIMEOUT, self._frame_id, self._latest_ts, self._latest_frame
                self._frame_condition.wait(remaining)

    def _publish(self, frame: np.ndarray, ts: float) -> None:
        frame = frame.copy()
        frame.flags.writeable = False
        with self._frame_condition:
            self._frame_id += 1
            self._latest_frame = frame
            self._latest_ts = ts
            if self._frame_ring is not None:
                self._frame_ring.append((self._frame_id, frame.copy()))
            self._frame_condition.notify_all()

    def get_ring_frame(self, frame_id: int) -> Optional[np.ndarray]:
        """Retourne la frame copiée pour frame_id, ou None si évincée/absente."""
        with self._frame_lock:
            if self._frame_ring is None:
                return None
            for fid, buf in reversed(self._frame_ring):
                if fid == frame_id:
                    return buf
        return None

    def _worker(self) -> None:
        _diag_count = 0
        _diag_t0 = time.perf_counter()
        source_name = self._source.name

        consecutive_errors = 0
        while self._running:
            try:
                with bench.timer("capture_frame_ms"):
                    result = self._source.grab()
            except Exception:
                log.exception("[CaptureThread] Exception non gérée par grab() (source=%s)", source_name)
                result = GrabResult(GrabStatus.ERROR, None, None)

            if result.status is GrabStatus.NO_NEW_FRAME:
                bench.count("capture_no_new_frame")
                time.sleep(0.001)
                continue
            if result.status is GrabStatus.ERROR:
                bench.count("capture_error")
                log.error("[CaptureThread] Erreur de capture (source=%s)", source_name)
                consecutive_errors += 1
                if consecutive_errors >= self._max_consecutive_errors:
                    log.error(
                        "[CaptureThread] Arrêt après %d erreurs consécutives (max=%d)",
                        consecutive_errors, self._max_consecutive_errors,
                    )
                    with self._frame_condition:
                        if self.stop_reason is None:
                            self.stop_reason = "max_errors"
                        self._running = False
                        self._frame_condition.notify_all()
                    # TODO: évolution possible = redémarrer la source (stop() puis start()) avec backoff avant d'abandonner.
                continue
            if result.status is GrabStatus.CLOSED:
                bench.count("capture_closed")
                with self._frame_condition:
                    if self.stop_reason is None:
                        self.stop_reason = "closed"
                    self._running = False
                    self._frame_condition.notify_all()
                continue

            consecutive_errors = 0
            frame = result.frame
            ts = result.frame_ts
            if frame is None or ts is None:
                # Defensive handling: malformed OK results violate GrabResult contract.
                log.error("[CaptureThread] Résultat OK incomplet (source=%s)", source_name)
                bench.count("capture_error")
                consecutive_errors += 1
                if consecutive_errors >= self._max_consecutive_errors:
                    with self._frame_condition:
                        if self.stop_reason is None:
                            self.stop_reason = "max_errors"
                        self._running = False
                        self._frame_condition.notify_all()
                continue

            consecutive_errors = 0
            _diag_count += 1
            _diag_elapsed = time.perf_counter() - _diag_t0
            if _diag_elapsed >= 5.0:
                log.info(
                    f"[CaptureThread] FPS réel {source_name} : "
                    f"{_diag_count / _diag_elapsed:.1f}"
                )
                _diag_count = 0
                _diag_t0 = time.perf_counter()

            self._publish(frame, ts)
