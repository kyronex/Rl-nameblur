# main_freeze.py

"""Fine test wrapper for send-side freezes and capture error injection."""
import argparse
import logging
import time

from capture.base import GrabResult, GrabStatus
from main import main

log = logging.getLogger("main_freeze")


def _parse_freeze_durations(value):
    try:
        durations = [int(item.strip()) for item in value.split(",")]
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            "durées attendues en millisecondes, séparées par des virgules"
        ) from exc
    if not durations or any(duration <= 0 for duration in durations):
        raise argparse.ArgumentTypeError("chaque durée doit être strictement positive")
    return durations


def _parse_cli_args(argv=None):
    parser = argparse.ArgumentParser(description="Tests ciblés de Rl-nameblur")
    parser.add_argument("--freeze-test", action="store_true", help="active le gel périodique côté envoi")
    parser.add_argument(
        "--freeze-durations-ms", type=_parse_freeze_durations,
        default=[100, 250, 500, 1000, 3000],
        help="durées de gel en ms, séparées par des virgules (défaut: 100,250,500,1000,3000)",
    )
    parser.add_argument(
        "--freeze-period-s", type=float, default=10.0,
        help="délai entre la fin d'un gel et le début du suivant, en secondes (défaut: 10)",
    )
    parser.add_argument(
        "--inject-errors", action="store_true",
        help="injecte GrabStatus.ERROR dans grab() pour valider l'arrêt max_errors",
    )
    args = parser.parse_args(argv)
    if args.freeze_period_s <= 0:
        parser.error("--freeze-period-s doit être strictement positif")
    return args


class _FreezeSendGate:
    """Bloque uniquement send(); borrow/publish et le pipeline restent actifs."""

    def __init__(self, camera, durations_ms, period_s, enabled):
        import threading
        self._camera = camera
        self._lock = threading.Lock()
        self._paused = False
        self._resuming = False
        self._durations_ms = durations_ms
        self._period_s = period_s
        self._enabled = enabled
        self._index = 0
        self._started_at = 0.0
        self._until = 0.0
        self._next_at = time.perf_counter() + period_s

    def pause(self):
        with self._lock:
            self._paused = True
            self._until = float("inf")
            self._resuming = False

    def resume(self):
        with self._lock:
            self._paused = False
            self._until = 0.0
            self._resuming = True

    def _advance_schedule(self):
        if not self._enabled:
            return
        now = time.perf_counter()
        if not self._paused and now >= self._next_at:
            duration_ms = self._durations_ms[self._index % len(self._durations_ms)]
            self._paused = True
            self._started_at = now
            self._until = now + duration_ms / 1000.0
            log.info("[freeze-test] Début du gel #%d : durée demandée=%d ms", self._index + 1, duration_ms)
        elif self._paused and now >= self._until:
            actual_ms = (now - self._started_at) * 1000.0
            self._paused = False
            self._resuming = True
            log.info("[freeze-test] Fin du gel #%d : durée réelle=%.1f ms", self._index + 1, actual_ms)
            self._index += 1
            self._next_at = now + self._period_s

    def send(self, frame):
        with self._lock:
            self._advance_schedule()
            if self._paused:
                return
            resumed = self._resuming
            try:
                self._camera.send(frame)
            except Exception:
                log.exception(
                    "[freeze-test] Exception pyvirtualcam.send%s",
                    " lors de la reprise" if resumed else "",
                )
                self._resuming = False
                raise
            self._resuming = False


def _wrap_sender(args):
    def wrap_sender(camera):
        return _FreezeSendGate(
            camera,
            durations_ms=args.freeze_durations_ms,
            period_s=args.freeze_period_s,
            enabled=args.freeze_test,
        )
    return wrap_sender


def _inject_errors(grab):
    """Return the real GrabResult ERROR enum without fabricating frame data."""
    def injected_grab():
        return GrabResult(GrabStatus.ERROR, None, None)
    return injected_grab


def _run():
    args = _parse_cli_args()
    if args.freeze_test:
        log.setLevel(logging.INFO)
    hooks = {}
    if args.freeze_test:
        hooks["wrap_sender"] = _wrap_sender(args)
    if args.inject_errors:
        hooks["wrap_grab"] = _inject_errors
    main(hooks=hooks or None)


if __name__ == "__main__":
    _run()
