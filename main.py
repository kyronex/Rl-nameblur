# main.py
import logging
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

import sys
import time
from typing import Optional
from datetime import datetime
import numpy as np
import pyvirtualcam
from config.config import build_runtime_config, ConfigError
from capture.selector import SourceSelector
from capture.base     import CaptureSourceNotFound
from threads                 import CaptureThread, DetectThread, FastTrackThread, SendThread
from threads.capture_thread import FrameWaitStatus

from core.timebase           import is_elapsed, is_elapsed_counted
from core.mask_manager       import draw_debug, pad_rect
from core.blur               import apply_blur
from core.mask               import MaskState
from core.bank               import Bank
from tracker.tracker         import Tracker
from tracker.models          import Detection
from bench.frame_dumper      import FrameDumperWriter
from bench.jsonl_writer      import BenchJsonlWriter

log = logging.getLogger("main")


def _distribute_events(events, events_writer, frame_dumper):
    """Fan out one drained batch while benchmarking is active."""
    if not bench.active:
        return
    if events_writer is not None:
        events_writer.push_events(events)
    if frame_dumper is not None:
        frame_dumper.on_events(events)


def _drain_and_distribute_events(events_writer, frame_dumper):
    """Drain and fan out pending lifecycle events, if benchmarking is active."""
    if not bench.active:
        return
    _distribute_events(bench.drain(), events_writer, frame_dumper)


def _finalize_events_and_shutdown(events_writer, frame_dumper, shutdown):
    """Ensure shutdown runs even if the final event drain or distribution fails."""
    try:
        _drain_and_distribute_events(events_writer, frame_dumper)
    finally:
        shutdown()

def shutdown(*, events_writer, frame_dumper, sender, fast_enabled,
             fast_tracker, detector, capturer, bank, log, bench):
    """Stop runtime components in their established shutdown order."""
    if events_writer is not None:
        events_writer.stop()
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


def main(hooks=None):
    """Run the application with optional narrow test adapters.

    ``hooks`` may contain ``wrap_sender(camera) -> send_target`` (installed
    when the virtual camera is created) and ``wrap_grab(grab) -> wrapped_grab``
    (installed on the selected source before CaptureThread starts). The H1-b
    capture-side freeze is the A1 reference test; this harness's send hook
    exercises only H1-a. With no hooks, normal runtime behavior is unchanged.
    """
    # ── PARAMÈTRES ──
    try:
        runtime = build_runtime_config(cfg.flat)
    except ConfigError as exc:
        log.error("Configuration invalide: %s", exc)
        raise SystemExit(1) from exc
    if runtime.bench.enabled:
        bench.configure(runtime.bench)
    else:
        bench.disable()
    SCREEN_WIDTH  = runtime.capture.screen_w
    SCREEN_HEIGHT = runtime.capture.screen_h
    CAPTURE_FPS   = runtime.capture.capture_fps
    VCAM_FPS      = cfg.get("screen.vcam_fps")
    # Hot reload intentionally frozen until L8.2 (Global_Bug.md).
    # cfg.start_watcher()

    # ═══════════════════════════════════════════════════════
    #  RÉSOLUTION SOURCE CAPTURE                            ← AJOUT Phase 6
    # ═══════════════════════════════════════════════════════
    try:
        capture_cfg = runtime.capture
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
    if hooks and "wrap_grab" in hooks:
        _source.grab = hooks["wrap_grab"](_source.grab)

    # ═══════════════════════════════════════════════════════
    #  LANCEMENT
    # ═══════════════════════════════════════════════════════
    frame_dumper_enabled = bench.active and cfg.get("debug.bench.frame_dumper.enabled", False)
    frame_ring_size = cfg.get("debug.bench.frame_dumper.ring_size", 240)
    capturer = CaptureThread(
        source=_source, target_fps=CAPTURE_FPS,
        max_consecutive_errors=capture_cfg.max_consecutive_errors,
        expected_resolution=(capture_cfg.screen_w, capture_cfg.screen_h),
        capture_config=capture_cfg, frame_dumper_enabled=frame_dumper_enabled,
        frame_ring_size=frame_ring_size,
    )
    try:
        capturer.start()
    except Exception as exc:
        log.error("[Capture] ERROR au démarrage : %s", exc)
        raise SystemExit(1) from exc

    # ── Frame Dumper
    frame_dumper = None
    if frame_dumper_enabled:
        frame_dumper = FrameDumperWriter(capturer, bench._session_id)
        frame_dumper.start()

    detector = DetectThread()
    detector.start()

    tracker = Tracker(runtime.tracker)

    fast_enabled = cfg.get("detect.fast.enabled", True)
    fast_tracker = None
    if fast_enabled:
        fast_tracker = FastTrackThread()
        fast_tracker.start()

    bank = Bank()

    with pyvirtualcam.Camera(width=SCREEN_WIDTH, height=SCREEN_HEIGHT, fps=VCAM_FPS) as vcam:
        sender_target = hooks["wrap_sender"](vcam) if hooks and "wrap_sender" in hooks else vcam
        log.info(f"✅ Caméra virtuelle prête → {vcam.device}")
        debug_draw = cfg.get("debug.overlay.enabled", False)

        if fast_enabled:
            log.info("⚡ FAST TRACKING ACTIVÉ")
        log.info("📸 En cours... (Ctrl+C pour arrêter)")

        sender = SendThread(sender_target, SCREEN_WIDTH, SCREEN_HEIGHT, gap_timeout_s=capture_cfg.capture_gap_s)
        sender.start()

        events_writer = None
        try:
            if (bench.active and cfg.get("debug.bench.writer.enabled", False)
                    and cfg.get("debug.bench.events.enabled", False)):
                events_writer = BenchJsonlWriter(
                    bench, mode="events", path=cfg.get("debug.bench.events.path", "logs/json/bench_events.jsonl"),
                    session_id=bench._session_id,
                    queue_maxsize=int(cfg.get("debug.bench.writer.queue_maxsize", 10000)),
                    shutdown_timeout_s=float(cfg.get("debug.bench.writer.shutdown_timeout_s", 2.0)),
                    max_chars=cfg.get("debug.bench.writer.max_chars", None),
                )
                if not events_writer.start():
                    events_writer = None
            confirmed_masks       = []
            fast_views            = []
            last_detect_seq       = 0
            last_slow_frame_ts     = None
            last_accepted_slow_frame_id = None
            slow_generation        = 0
            a1_frames_since_slow   = 0
            a1_is_frozen           = False
            last_fast_version     = 0
            last_frame_id         = 0
            last_processed_ctx    = None
            fps_timer             = time.perf_counter()
            fps_frame_count       = 0
            loop_count            = 0
            timeout_count         = 0
            last_detected_ts: Optional[float] = None

            while True:
                # ── 1. Attente d'un nouveau contexte de frame ──
                with bench.timer("main_capture_wait_ms"):
                    wait_status, ctx = capturer.wait_for_frame(
                        last_frame_id, capture_cfg.capture_gap_s
                    )
                loop_count += 1
                if wait_status is FrameWaitStatus.STOPPED:
                    if capturer.stop_reason == "invalid_frame":
                        log.error("[Capture] ERROR : arrêt pour frame invalide")
                    elif capturer.stop_reason == "max_errors":
                        log.error("[Capture] ERROR : seuil max_consecutive_errors atteint")
                    else:
                        log.info("[Capture] STOPPED (stop_reason=%s)", capturer.stop_reason)
                    break
                if wait_status is FrameWaitStatus.TIMEOUT:
                    timeout_count += 1
                    if timeout_count == 1 or timeout_count % 4 == 0:
                        log.warning("[Capture] Gel de capture (timeouts=%d)", timeout_count)
                    continue

                if ctx is None:
                    continue
                frame_id = ctx.frame_id
                frame_ts = ctx.frame_ts
                frame = ctx.frame
                last_processed_ctx = ctx
                fps_frame_count += 1
                # Hot reload remains disabled until L8.2 (Global_Bug.md).
                #tracker.maybe_reload()
                #    if fast_tracker is not None:
                #        fast_tracker.maybe_reload()

                with bench.timer("main_loop_ms"):
                    # ── 2. Nouvelle frame → distribuer aux threads ──
                    with bench.timer("main_distribute_ms"):
                        bench.gauge("main_frame_id", frame_id)
                        last_frame_id = frame_id
                        detector.give_frame(ctx)
                        if fast_enabled :
                            snapshot = [m for m in tracker.all_masks() if m.state in (MaskState.CONFIRMED, MaskState.PENDING, MaskState.TENTATIVE)]
                            if snapshot:
                                views = [m.to_fast_view() for m in snapshot]
                                fast_tracker.give_frame_and_views(ctx, views, slow_generation)
                    updated_uids = set()
                    one_shot_blur_zones = []
                    # ── 3. Slow detect ──
                    with bench.timer("main_slow_poll_ms"):
                        slow_result = detector.get_result()
                    if (last_slow_frame_ts is not None and not a1_is_frozen
                            and is_elapsed_counted(ctx.frame_ts, last_slow_frame_ts,
                                                  runtime.tracker.max_slow_age_s, tracker.negative_dt_counter)):
                        bench.count("a1_freeze_total")
                        a1_is_frozen = True
                    slow_updated = False
                    if slow_result is not None and slow_result.seq > last_detect_seq:
                        # Consommer le seq avant les gardes: un résultat rejeté ne sera pas retraité.
                        last_detect_seq = slow_result.seq
                        result_frame_ts = slow_result.ctx.frame_ts
                        if last_slow_frame_ts is not None and result_frame_ts <= last_slow_frame_ts:
                            bench.count("slow_result_nonmonotonic_total")
                        elif is_elapsed_counted(ctx.frame_ts, result_frame_ts,
                                                   runtime.tracker.max_slow_age_s, tracker.negative_dt_counter):
                            bench.count("slow_result_stale_total")
                        else:
                            slow_updated = True
                            bench.gauge("slow_result_lag_frames", frame_id - slow_result.source_frame_id)
                            last_slow_frame_ts = result_frame_ts
                            last_accepted_slow_frame_id = slow_result.ctx.frame_id
                            last_detected_ts = result_frame_ts
                            slow_generation += 1
                            bench.gauge("slow_generation", slow_generation)
                            if a1_is_frozen:
                                bench.count("a1_resume_total")
                                a1_is_frozen = False
                    if last_accepted_slow_frame_id is None:
                        a1_frames_since_slow = frame_id
                    else:
                        a1_frames_since_slow = max(0, frame_id - last_accepted_slow_frame_id)
                    bench.gauge("a1_frames_since_slow", a1_frames_since_slow)
                    if slow_updated and slow_result.boxes:
                        with bench.timer("main_match_ms"):
                            dets = [Detection(
                                rect=pad_rect(*box.rect, SCREEN_WIDTH, SCREEN_HEIGHT),
                                source_frame_id=slow_result.source_frame_id,
                                source="slow",
                                confidence=box.confidence,
                                template=box.template,
                                scores=box.scores,
                                signature=box.signature,
                            ) for box in slow_result.boxes]
                            matched, created = tracker.apply_slow_detections(
                                slow_result.ctx.frame, dets, slow_result.ctx.frame_ts
                            )
                            updated_uids |= matched | created
                            one_shot_blur_zones = tracker.take_slow_blur_zones()
                    if slow_updated:
                        for mask in tracker.all_masks():
                            if mask.uid not in updated_uids:
                                mask.fast_match_streak = 0
                    # ── 3b. Fast track ──
                    if fast_enabled and not slow_updated:
                        with bench.timer("main_fast_poll_ms"):
                            fast_result = fast_tracker.get_result()
                        if fast_result is not None:
                            if fast_result.snapshot_frame_id != fast_result.ctx.frame_id:
                                bench.count("fast_snapshot_ctx_mismatch_total")
                            reports = fast_result.lost_reports
                            bench.count("fast_lost_report_total", len(reports))
                            current_reports = []
                            for report in reports:
                                uid, reason, report_ts, report_frame_id, report_generation = report
                                if report_generation < slow_generation:
                                    bench.count("fast_lost_report_stale_generation_total")
                                else:
                                    current_reports.append(report)
                            if fast_result.generation < slow_generation:
                                bench.count("fast_result_stale_generation_total")
                            else:
                                lost_uids = {report[0] for report in current_reports}
                                uid_to_rect = {
                                    uid: (pad_rect(*new_rect, SCREEN_WIDTH, SCREEN_HEIGHT), vx_f, vy_f)
                                    for uid, new_rect, _score, vx_f, vy_f, _view in fast_result.updates
                                    if new_rect is not None and uid not in lost_uids
                                }
                                uid_to_kind = {uid: view.fast_update_kind for uid, _rect, _score, _vx, _vy, view in fast_result.updates}
                                accepted_fast_uids = {view.uid for view in fast_result.view if view.uid not in lost_uids}
                                overridden = sum(1 for uid, *_ in fast_result.updates if uid in lost_uids)
                                if overridden:
                                    bench.count("fast_lost_report_override_total", overridden)
                                if current_reports:
                                    for uid, reason, report_ts, report_frame_id, _generation in current_reports:
                                        mask = tracker.registry.get(uid)
                                        if mask is not None and mask.state == MaskState.TENTATIVE:
                                            if not mask.fast_suspect:
                                                mask.fast_suspect = True
                                                mask.fast_suspect_since_frame_ts = report_ts
                                                bench.count("fast_suspect_set_total")
                                        else:
                                            tracker.registry.force_lost(
                                                uid, report_ts, event_frame_id=report_frame_id, reason=reason
                                            )
                                fast_views = [t[5] for t in fast_result.updates]
                                if last_accepted_slow_frame_id is None:
                                    bench.count("fast_apply_no_slow_total")
                                else:
                                    uid_to_event_frame_id = {view.uid: view.last_detected_frame_id for view in fast_views}
                                    if last_detected_ts is None:
                                        bench.count("fast_apply_missing_last_detected_ts_total")
                                    else:
                                        matched = tracker.apply_fast_detections(
                                            fast_result.ctx.frame, uid_to_rect,
                                            fast_result.ctx.frame_ts, last_detected_ts,
                                            uid_to_event_frame_id, uid_to_kind, accepted_fast_uids,
                                        )
                                        updated_uids |= matched
                    for mask in tracker.all_masks():
                        if (mask.state == MaskState.TENTATIVE and mask.fast_suspect
                                and mask.fast_suspect_since_frame_ts is not None
                                and is_elapsed(ctx.frame_ts, mask.fast_suspect_since_frame_ts,
                                                  runtime.tracker.fast_suspect_timeout_s)):
                            mask.transition("suspect_timeout", ctx.frame_ts, ctx.frame_ts, ctx.frame_id, reason="suspect_timeout")
                            bench.count("fast_suspect_cleared_total")
                    # ── 4. Tick (predict + TTL + purge) ──
                    with bench.timer("main_predict_ms"):
                        confirmed_masks = tracker.tick(ctx.frame_ts, ctx.frame_id, updated_uids, ctx.frame_ts)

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
                        blurred_masks = [m for m in tracker.all_masks() if m.state in (MaskState.TENTATIVE, MaskState.CONFIRMED)]
                        blur_zones = [(m.rect[0], m.rect[1], m.rect[2], m.rect[3]) for m in blurred_masks]
                        buf = sender.borrow()

                    with bench.timer("main_copy_ms"):
                        np.copyto(buf, frame)

                    with bench.timer("main_blur_ms"):
                        apply_blur(frame, buf, blur_zones + one_shot_blur_zones)
                        if debug_draw:
                            draw_debug(buf, blurred_masks)

                    # ── 6. Envoi ──
                    with bench.timer("main_send_ms"):
                        sender.publish()

                    # ── 7. Stats ──
                    with bench.timer("main_stats_ms"):
                        bench.count("main_frames_total")
                        bench.gauge("main_masks_total", len(confirmed_masks))

                    events = bench.drain()
                    _distribute_events(events, events_writer, frame_dumper)
                    bench.push_frame()
                    bench.push_detections()
                    # ── 8. FPS print toutes les 2s ──
                    elapsed = time.perf_counter() - fps_timer
                    if elapsed >= 2.0:
                        fps = fps_frame_count / elapsed
                        loop_hz = loop_count / elapsed
                        mode     = "DEBUG" if debug_draw else "PROD"
                        fast_tag = "+FAST" if fast_enabled else ""

                        # Stats tracker — lues depuis bench (gauges posées dans tracker.tick)
                        n_confirmed = bench.read_gauge("tracker_confirmed") or 0
                        n_pending   = bench.read_gauge("tracker_pending")   or 0
                        n_tentative = bench.read_gauge("tracker_tentative") or 0
                        n_lost      = bench.read_gauge("tracker_lost")      or 0

                        # Stats motion — bench.last = valeur instantanée la plus récente
                        stale_last = bench.last("motion_staleness_slow_ms")
                        if stale_last is not None:
                            motion_tag = f"staleness_slow last={stale_last:.1f}ms"
                        else:
                            motion_tag = "staleness_slow n/a"

                        ts_str = datetime.now().strftime("%H:%M:%S")

                        log.info(
                            f"[{ts_str}] ⚡ {fps:.1f} FPS | loop_hz={loop_hz:.1f} | fid={frame_id} |"
                            f"masks C={n_confirmed} P={n_pending} T={n_tentative} L={n_lost} | "
                            f"{motion_tag} | "
                            f"{mode} {fast_tag}"
                        )

                        fps_timer = time.perf_counter()
                        fps_frame_count = 0
                        loop_count = 0

        except KeyboardInterrupt:
            log.info("\n🛑 Arrêt propre")

        finally:
            _finalize_events_and_shutdown(
                events_writer, frame_dumper,
                lambda: shutdown(
                    events_writer=events_writer, frame_dumper=frame_dumper,
                    sender=sender, fast_enabled=fast_enabled,
                    fast_tracker=fast_tracker, detector=detector,
                    capturer=capturer, bank=bank, log=log, bench=bench,
                ),
            )

if __name__ == "__main__":
    main()
