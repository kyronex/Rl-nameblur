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

    def __init__(self, source: CaptureSource, target_fps: int, max_consecutive_errors: int,
                 expected_resolution: Tuple[int, int]) -> None:
        if max_consecutive_errors < 1:
            raise ValueError(f"max_consecutive_errors doit être >= 1 (reçu {max_consecutive_errors})")
        self._source: CaptureSource = source
        self._expected_resolution = expected_resolution
        self._initial_result: Optional[GrabResult] = None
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
        announced = self._source.resolution
        if announced is None:
            # Async sources (DXCam/WGC) announce actual size with their first frame.
            deadline = time.perf_counter() + cfg.get("capture.probe_timeout_s", 3.0)
            while announced is None and time.perf_counter() < deadline:
                result = self._source.grab()
                if result.status is GrabStatus.CLOSED:
                    break
                if result.status is GrabStatus.OK:
                    announced = self._source.resolution
                    if announced is not None:
                        self._initial_result = result
                        break
                time.sleep(0.005)
        if announced is None or announced != self._expected_resolution:
            self._source.stop()
            self.stop_reason = "invalid_frame"
            log.error("[CaptureThread] Résolution source invalide au démarrage : attendue=%s annoncée=%s",
                      self._expected_resolution, announced)
            raise RuntimeError("Résolution source absente ou différente de la configuration écran")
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

    def _validate_frame(self, frame: Optional[np.ndarray]) -> Optional[str]:
        if not isinstance(frame, np.ndarray):
            return "frame absente ou non numpy.ndarray"
        if frame.dtype != np.uint8:
            return f"dtype {frame.dtype}, attendu uint8"
        if frame.ndim != 3 or frame.shape[2] != 3:
            return f"shape {frame.shape}, attendu (H, W, 3)"
        actual_resolution = (frame.shape[1], frame.shape[0])
        if actual_resolution != self._expected_resolution:
            return f"résolution frame {actual_resolution}, attendue {self._expected_resolution}"
        return None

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
        last_invalid_cause = None
        while self._running:
            try:
                if self._initial_result is not None:
                    result = self._initial_result
                    self._initial_result = None
                else:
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
                if last_invalid_cause != "erreur signalée par la source":
                    log.error("[CaptureThread] Erreur de capture (source=%s)", source_name)
                    last_invalid_cause = "erreur signalée par la source"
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

            frame = result.frame
            ts = result.frame_ts
            cause = self._validate_frame(frame)
            if cause is None and (frame is None or ts is None):
                cause = "résultat OK incomplet (frame ou frame_ts absent)"
            announced = self._source.resolution
            if cause is None and announced is not None and announced != self._expected_resolution:
                cause = f"résolution annoncée {announced}, attendue {self._expected_resolution}"
            if cause is not None:
                if cause != last_invalid_cause:
                    log.error("[CaptureThread] Frame rejetée (source=%s) : %s", source_name, cause)
                    last_invalid_cause = cause
                bench.count("capture_error")
                consecutive_errors += 1
                if consecutive_errors >= self._max_consecutive_errors:
                    log.error("[CaptureThread] Arrêt après %d frames invalides consécutives (max=%d)",
                              consecutive_errors, self._max_consecutive_errors)
                    with self._frame_condition:
                        self.stop_reason = "invalid_frame"
                        self._running = False
                        self._frame_condition.notify_all()
                continue

            # Seule une frame validée remet à zéro le streak.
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
