# main.py
import argparse
import logging
import threading
from functools import wraps
from config import cfg
from bench import bench

def setup_logging():
    level_str = cfg.get("debug.log_level", "WARNING")
    level = getattr(logging, level_str.upper(), logging.WARNING)
    logging.basicConfig(
        level=level,
        format="%(name)s | %(levelname)s | %(message)s"
    )
setup_logging()
if cfg.get("debug.bench.enabled", False):
    bench.enable()

import sys
import time
from datetime import datetime
import numpy as np
import pyvirtualcam
from capture.config   import CaptureConfig
from capture.selector import SourceSelector
from capture.base     import CaptureSourceNotFound
from threads                 import CaptureThread, DetectThread, FastTrackThread, SendThread

from core.mask_manager       import draw_debug, pad_rect
from core.blur               import apply_blur
from core.mask               import MaskState
from core.bank               import Bank
from tracker.tracker         import Tracker
from tracker.models          import TrackerConfig , Detection
from bench.frame_dumper      import FrameDumperWriter

log = logging.getLogger("main")


class _WgcCallbackStats:
    """Compteurs par fenêtre pour callbacks WGC et frames observées par grab()."""

    def __init__(self):
        self._lock = threading.Lock()
        self._callbacks = 0
        self._distinct_frames = 0
        self._last_callback_ts = None
        self._min_interval = None
        self._max_interval = None
        self._last_frame = None  # référence forte : évite la réutilisation prématurée des id()

    def reset(self):
        with self._lock:
            self._callbacks = 0
            self._distinct_frames = 0
            self._last_callback_ts = None
            self._min_interval = None
            self._max_interval = None
            self._last_frame = None

    def record_callback(self):
        now = time.perf_counter()
        with self._lock:
            self._callbacks += 1
            if self._last_callback_ts is not None:
                interval = now - self._last_callback_ts
                self._min_interval = interval if self._min_interval is None else min(self._min_interval, interval)
                self._max_interval = interval if self._max_interval is None else max(self._max_interval, interval)
            self._last_callback_ts = now

    def observe_frame(self, frame):
        if frame is None:
            return
        with self._lock:
            if frame is not self._last_frame:
                self._distinct_frames += 1
                self._last_frame = frame

    def take_window(self):
        with self._lock:
            result = (self._callbacks, self._distinct_frames, self._min_interval, self._max_interval)
            self._callbacks = 0
            self._distinct_frames = 0
            self._min_interval = None
            self._max_interval = None
            return result


def _start_wgc_stats_logger(stats, capturer):
    """Démarre le rapport périodique, FPS mesuré via l'ID de CaptureThread."""
    stop_event = threading.Event()

    def report():
        previous_time = time.perf_counter()
        previous_frame_id = capturer.get_frame_id()
        while not stop_event.wait(1.0):
            now = time.perf_counter()
            frame_id = capturer.get_frame_id()
            elapsed = now - previous_time
            callbacks, distinct_frames, min_interval, max_interval = stats.take_window()
            fps = (frame_id - previous_frame_id) / elapsed if elapsed > 0 else 0.0
            interval_text = (
                "n/a" if min_interval is None else
                f"{min_interval * 1000:.1f}/{max_interval * 1000:.1f} ms"
            )
            log.info(
                "[WGC stats] callbacks/s=%.1f (%d/%.2fs) | frames distinctes vues par CaptureThread=%d | "
                "FPS capture=%.1f | intervalle callbacks min/max=%s",
                callbacks / elapsed if elapsed > 0 else 0.0, callbacks, elapsed,
                distinct_frames, fps, interval_text,
            )
            previous_time = now
            previous_frame_id = frame_id

    thread = threading.Thread(target=report, name="WgcCallbackStats", daemon=True)
    thread.start()
    return stop_event, thread


def _parse_freeze_durations(value):
    try:
        durations = [int(item.strip()) for item in value.split(",")]
    except ValueError as exc:
        raise argparse.ArgumentTypeError("durées attendues en millisecondes, séparées par des virgules") from exc
    if not durations or any(duration <= 0 for duration in durations):
        raise argparse.ArgumentTypeError("chaque durée de gel doit être strictement positive")
    return durations


def _parse_cli_args():
    parser = argparse.ArgumentParser(description="Rl-nameblur")
    parser.add_argument("--freeze-test", action="store_true", help="active les gels périodiques de test de sortie")
    parser.add_argument(
        "--wgc-callback-stats", action="store_true",
        help="journalise chaque seconde les callbacks WGC et le débit de capture",
    )
    parser.add_argument(
        "--freeze-durations-ms", type=_parse_freeze_durations,
        default=[100, 250, 500, 1000, 3000],
        help="durées de gel en ms, liste séparée par des virgules (défaut: 100,250,500,1000,3000)",
    )
    parser.add_argument(
        "--freeze-period-s", type=float, default=10.0,
        help="délai entre la fin d'un gel et le début du suivant, en secondes (défaut: 10)",
    )
    args = parser.parse_args()
    if args.freeze_period_s <= 0:
        parser.error("--freeze-period-s doit être strictement positif")
    return args


class _FreezeSendGate:
    """Empêche les appels réels à pyvirtualcam.send pendant un gel de test."""

    def __init__(self, camera):
        import threading
        self._camera = camera
        self._lock = threading.Lock()
        self._paused = False
        self._resuming = False

    def pause(self):
        with self._lock:
            self._paused = True
            self._resuming = False

    def resume(self):
        with self._lock:
            self._paused = False
            self._resuming = True

    def send(self, frame):
        with self._lock:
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


_cli_args = _parse_cli_args()

# ── PARAMÈTRES ──
SCREEN_WIDTH  = cfg.get("screen.width")
SCREEN_HEIGHT = cfg.get("screen.height")
CAPTURE_FPS   = cfg.get("screen.capture_fps")
VCAM_FPS      = cfg.get("screen.vcam_fps")
cfg.start_watcher()

# ═══════════════════════════════════════════════════════
#  RÉSOLUTION SOURCE CAPTURE                            ← AJOUT Phase 6
# ═══════════════════════════════════════════════════════
_wgc_stats = None
_wgc_event_original = None
_wgc_module = None
if _cli_args.wgc_callback_stats:
    # Les métriques restent visibles même si le niveau configuré est WARNING.
    log.setLevel(logging.INFO)
    _wgc_stats = _WgcCallbackStats()
    # WgcSource enregistre le callback local via WindowsCapture.event dans start().
    # Intercepter temporairement l'enregistrement, avant le probe du selector.
    import capture.wgc_source as _wgc_module
    _wgc_event_original = _wgc_module.WindowsCapture.event

    def _instrumented_wgc_event(capture, callback, *event_args, **event_kwargs):
        if getattr(callback, "__name__", None) == "on_frame_arrived":
            original_callback = callback

            @wraps(original_callback)
            def _counted_callback(*callback_args, **callback_kwargs):
                _wgc_stats.record_callback()
                return original_callback(*callback_args, **callback_kwargs)

            callback = _counted_callback
        return _wgc_event_original(capture, callback, *event_args, **event_kwargs)

    _wgc_module.WindowsCapture.event = _instrumented_wgc_event

try:
    capture_cfg = CaptureConfig()
    _source      = SourceSelector.resolve(capture_cfg)
except CaptureSourceNotFound:
    log.error(
        "\n[ERREUR] Aucune source de capture disponible.\n"
        "\n"
        "Solutions :\n"
        "  1. Lancez Rocket League en mode Borderless Window\n"
        "  2. OU lancez OBS avec une source \"Game Capture\"\n"
        "     et activez la Virtual Camera\n"
        "\n"
        "Puis relancez le script."
    )
    sys.exit(1)
finally:
    # Garder le patch actif pour le démarrage live de CaptureThread : le probe
    # arrête la source et WgcSource.start() réenregistre les callbacks ensuite.
    if _wgc_event_original is not None and getattr(locals().get("_source"), "name", None) != "wgc":
        _wgc_module.WindowsCapture.event = _wgc_event_original

if _wgc_stats is not None:
    if getattr(_source, "name", None) == "wgc":
        # Le selector démarre la source pendant sa probe : exclure ces callbacks.
        _wgc_stats.reset()
        _original_wgc_grab = _source.grab

        def _tracked_wgc_grab():
            frame = _original_wgc_grab()
            _wgc_stats.observe_frame(frame)
            return frame

        _source.grab = _tracked_wgc_grab
    else:
        log.warning(
            "--wgc-callback-stats demandé mais la source retenue est %r, pas WGC; instrumentation ignorée",
            getattr(_source, "name", None),
        )
        _wgc_stats = None

# ═══════════════════════════════════════════════════════
#  LANCEMENT
# ═══════════════════════════════════════════════════════
capturer = CaptureThread(source=_source, target_fps=CAPTURE_FPS)
capturer.start()
# Le callback live a été enregistré synchroniquement pendant start(); restaurer
# l'API de classe tout en conservant le wrapper déjà enregistré par WGC.
if _wgc_event_original is not None:
    _wgc_module.WindowsCapture.event = _wgc_event_original
_wgc_stats_stop = _wgc_stats_thread = None
if _wgc_stats is not None:
    _wgc_stats_stop, _wgc_stats_thread = _start_wgc_stats_logger(_wgc_stats, capturer)

# ── Frame Dumper
frame_dumper = None
if cfg.get("debug.bench.frame_dumper.enabled", False):
    frame_dumper = FrameDumperWriter(capturer, bench._session_id)
    frame_dumper.start()

detector = DetectThread()
detector.start()

tracker = Tracker(TrackerConfig())

fast_enabled = cfg.get("detect.fast.enabled", True)
fast_tracker = None
if fast_enabled:
    fast_tracker = FastTrackThread(registry=tracker.registry)
    fast_tracker.start()

bank = Bank()

with pyvirtualcam.Camera(width=SCREEN_WIDTH, height=SCREEN_HEIGHT, fps=VCAM_FPS) as vcam:
    log.info(f"✅ Caméra virtuelle prête → {vcam.device}")
    debug_draw = cfg.get("debug.overlay.enabled", False)

    if fast_enabled:
        log.info("⚡ FAST TRACKING ACTIVÉ")
    log.info("📸 En cours... (Ctrl+C pour arrêter)")

    send_gate = _FreezeSendGate(vcam) if _cli_args.freeze_test else None
    sender = SendThread(send_gate if send_gate is not None else vcam, SCREEN_WIDTH, SCREEN_HEIGHT)
    sender.start()


    try:
        confirmed_masks       = []
        fast_views            = []
        last_detect_version   = 0
        last_fast_version     = 0
        last_frame_id         = 0
        fps_timer             = time.perf_counter()
        last_detected_frame_ts = 0.0
        freeze_active = False
        freeze_index = 0
        freeze_started_at = 0.0
        freeze_until = 0.0
        freeze_next_at = time.perf_counter() + _cli_args.freeze_period_s

        while True:
            tracker.maybe_reload()
            if fast_tracker is not None:
                fast_tracker.maybe_reload()
            now = time.perf_counter()
            if _cli_args.freeze_test:
                if not freeze_active and now >= freeze_next_at:
                    duration_ms = _cli_args.freeze_durations_ms[freeze_index % len(_cli_args.freeze_durations_ms)]
                    send_gate.pause()
                    freeze_active = True
                    freeze_started_at = now
                    freeze_until = now + duration_ms / 1000.0
                    log.info("[freeze-test] Début du gel #%d : durée demandée=%d ms", freeze_index + 1, duration_ms)
                elif freeze_active and now >= freeze_until:
                    actual_ms = (now - freeze_started_at) * 1000.0
                    send_gate.resume()
                    freeze_active = False
                    log.info("[freeze-test] Fin du gel #%d : durée réelle=%.1f ms", freeze_index + 1, actual_ms)
                    freeze_index += 1
                    freeze_next_at = now + _cli_args.freeze_period_s

            # ── 1. Capture (NON BLOQUANT) ──
            with bench.timer("main_capture_wait_ms"):
                frame, frame_ts = capturer.get_frame()
            if frame is None:
                time.sleep(0.001)
                continue

            with bench.timer("main_loop_ms"):
                # ── 2. Nouvelle frame → distribuer aux threads ──
                with bench.timer("main_distribute_ms"):
                    frame_id = capturer.get_frame_id()
                    bench.gauge("main_frame_id", frame_id)
                    if frame_id > last_frame_id:
                        last_frame_id = frame_id
                        detector.give_frame(frame, frame_ts)
                        if fast_enabled :
                            snapshot = [m for m in tracker.all_masks() if m.state == MaskState.CONFIRMED or m.state == MaskState.PENDING]
                            if snapshot:
                                views = [m.to_fast_view() for m in snapshot]
                                fast_tracker.give_frame_and_views(frame, views, frame_ts, frame_id)
                updated_uids = set()
                # ── 3. Slow detect ──
                with bench.timer("main_slow_poll_ms"):
                    new_plates, detect_ts, current_version, detected_frame_ts = detector.get_result()
                slow_updated = current_version > last_detect_version
                if slow_updated:
                    last_detect_version = current_version
                    if detected_frame_ts is not None:
                        last_detected_frame_ts = detected_frame_ts
                if slow_updated and new_plates:
                    with bench.timer("main_match_ms"):
                        dets = [Detection(
                            rect=pad_rect(*box.rect, SCREEN_WIDTH, SCREEN_HEIGHT),
                            source="slow",
                            confidence=box.confidence,
                            template=box.template,
                            scores=box.scores,
                            signature=box.signature,
                            frame_id=frame_id,
                        ) for box in new_plates]
                        matched, created = tracker.apply_slow_detections(frame, dets, detected_frame_ts)
                        updated_uids |= matched | created
                # ── 3b. Fast track ──
                if fast_enabled and not slow_updated:
                    with bench.timer("main_fast_poll_ms"):
                        fast_version, fast_results, fast_ts = fast_tracker.get_results()
                    if fast_version > last_fast_version:
                        last_fast_version = fast_version
                        fast_views = [t[5] for t in fast_results]
                        uid_to_rect = {
                            uid: (pad_rect(*new_rect, SCREEN_WIDTH, SCREEN_HEIGHT), vx_f, vy_f)
                            for uid, new_rect, _score, vx_f, vy_f, _view in fast_results
                            if new_rect is not None
                        }
                        if uid_to_rect:
                            matched = tracker.apply_fast_detections(frame, uid_to_rect, fast_ts, last_detected_frame_ts)
                            updated_uids |= matched
                # ── 4. Tick (predict + TTL + purge) ──
                with bench.timer("main_predict_ms"):
                    confirmed_masks = tracker.tick(now, updated_uids, last_detected_frame_ts)

                # ── 4bis. Bank (observation passive) ──
                bank.add_observation(
                    source="fast" if fast_enabled and not slow_updated else "slow",
                    frame_id=frame_id,
                    frame_ts=frame_ts,
                    masks=tracker.registry.masks,
                    views=fast_views,
                )
                bank.flush_if_needed(frame_id)
                fast_views = []

                # ── 5. Blur / debug draw ──
                with bench.timer("main_prepare_ms"):
                    blur_zones = [(m.rect[0], m.rect[1], m.rect[2], m.rect[3]) for m in confirmed_masks]
                    buf = sender.borrow()

                with bench.timer("main_copy_ms"):
                    np.copyto(buf, frame)

                with bench.timer("main_blur_ms"):
                    apply_blur(frame, buf, blur_zones)
                    if debug_draw:
                        draw_debug(buf, confirmed_masks)

                # ── 6. Envoi ──
                with bench.timer("main_send_ms"):
                    if not freeze_active:
                        sender.publish()

                # ── 7. Stats ──
                with bench.timer("main_stats_ms"):
                    bench.count("main_frames_total")
                    bench.gauge("main_masks_total", len(confirmed_masks))

                if frame_dumper is not None:
                    frame_dumper.on_events(bench.last_events())
                bench.push_frame()
                bench.push_events()
                bench.push_detections()
                # ── 8. FPS print toutes les 2s ──
                elapsed = time.perf_counter() - fps_timer
                if elapsed >= 2.0:
                    fps  = bench.rate("main_frames_total", window_s=elapsed)
                    mode     = "DEBUG" if debug_draw else "PROD"
                    fast_tag = "+FAST" if fast_enabled else ""

                    # Stats tracker — lues depuis bench (gauges posées dans tracker.tick)
                    n_confirmed = bench.read_gauge("tracker_confirmed") or 0
                    n_pending   = bench.read_gauge("tracker_pending")   or 0
                    n_lost      = bench.read_gauge("tracker_lost")      or 0

                    # Stats motion — bench.last = valeur instantanée la plus récente
                    stale_last = bench.last("motion_staleness_slow_ms")
                    if stale_last is not None:
                        motion_tag = f"staleness_slow last={stale_last:.1f}ms"
                    else:
                        motion_tag = "staleness_slow n/a"

                    ts_str = datetime.now().strftime("%H:%M:%S")

                    log.info(
                        f"[{ts_str}] ⚡ {fps:.1f} FPS | fid={frame_id} |"
                        f"masks C={n_confirmed} P={n_pending} L={n_lost} | "
                        f"{motion_tag} | "
                        f"{mode} {fast_tag}"
                    )

                    fps_timer = time.perf_counter()

    except KeyboardInterrupt:
        log.info("\n🛑 Arrêt propre")

    finally:
        if _wgc_stats_stop is not None:
            _wgc_stats_stop.set()
            _wgc_stats_thread.join(timeout=2.0)
        if frame_dumper is not None:
            frame_dumper.stop()
            log.info("FrameDumper stats: %s", frame_dumper.stats())
        sender.stop()
        if fast_enabled:
            fast_tracker.stop()
        detector.stop()
        capturer.stop()
        bank.stop()
        bench.shutdown()