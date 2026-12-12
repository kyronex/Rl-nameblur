# threads/detect_thread.py
import threading
import time
import logging
from dataclasses import dataclass

from core.box import Box
from threads.capture_thread import FrameContext
from detection.detect import detect_plates

log = logging.getLogger("threads.detect_thread")

@dataclass(frozen=True, slots=True)
class SlowResult:
    ctx: FrameContext
    boxes: tuple[Box, ...]
    done_ts: float
    seq: int

    @property
    def source_frame_id(self) -> int:
        return self.ctx.frame_id

class DetectThread:
    """Slow detect — full frame, scale lent."""
    def __init__(self):
        self._latest_ctx = None
        self._latest_result = None
        self._frame_lock = threading.Lock()
        self._result_lock = threading.Lock()
        self._running = False
        self._thread = None
        self._detect_count = 0

    def start(self):
        self._running = True
        self._thread = threading.Thread(target=self._worker, daemon=True)
        self._thread.start()
        log.info("[DetectThread/Slow] Démarré")

    def stop(self):
        self._running = False
        if self._thread:
            self._thread.join(timeout=1.0)
        log.info("[DetectThread/Slow] Arrêté")

    def give_frame(self, ctx: FrameContext):
        with self._frame_lock:
            self._latest_ctx = ctx

    def get_result(self) -> SlowResult | None:
        with self._result_lock:
            return self._latest_result

    def _worker(self):
        last_processed_ts = None
        while self._running:
            with self._frame_lock:
                ctx = self._latest_ctx
            if ctx is None:
                time.sleep(0.001)
                continue
            if last_processed_ts == ctx.frame_ts:
                time.sleep(0.001)
                continue
            last_processed_ts = ctx.frame_ts
            zones = detect_plates(ctx.frame)
            done_ts = time.perf_counter()
            with self._result_lock:
                self._detect_count += 1
                self._latest_result = SlowResult(
                    ctx=ctx, boxes=tuple(zones), done_ts=done_ts, seq=self._detect_count
                )
