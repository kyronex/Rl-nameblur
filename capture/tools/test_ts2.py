"""Synthetic TS-2 timestamp tests; no capture device or GPU required."""
import numpy as np
import sys
import types
from dataclasses import dataclass

from core.box import Box
from core.mask import FastMaskView, MaskKinematics, MaskState
from core.timebase import MissingTimestampCounter
from types import SimpleNamespace
# Import the production worker without threads/__init__.py's capture-device imports.
_threads_pkg = types.ModuleType("threads")
_threads_pkg.__path__ = [str(__import__("pathlib").Path.cwd() / "threads")]
sys.modules.setdefault("threads", _threads_pkg)
_capture_stub = types.ModuleType("threads.capture_thread")
@dataclass(frozen=True)
class FrameContext:
    frame_id: int
    frame_ts: float
    frame: np.ndarray
_capture_stub.FrameContext = FrameContext
sys.modules.setdefault("threads.capture_thread", _capture_stub)

from threads.fast_track_config import FastTrackConfig
from threads.fast_track_thread import FastTrackThread
from tracker.models import TrackerConfig
from tracker.registry import MaskRegistry
from bench import bench


def test_box_without_template_has_absent_capture_timestamp():
    box = Box.from_rect((1, 2, 3, 4))
    assert box.template is None
    assert box.template_capture_frame_ts is None


def test_fast_worker_accepts_first_frame_and_deduplicates_nonmonotonic_ts(monkeypatch):
    """Drive the real _worker synchronously with a deterministic event/ctx harness."""
    thread = FastTrackThread(FastTrackConfig())
    frame = np.zeros((8, 8, 3), dtype=np.uint8)
    frame.flags.writeable = False
    first = SimpleNamespace(frame_id=1, frame_ts=0.0, frame=frame)
    duplicate = SimpleNamespace(frame_id=2, frame_ts=0.0, frame=frame)
    view = FastMaskView(
        uid=1, rect=(1, 1, 2, 2), template=np.zeros((2, 2), np.uint8),
        last_detected_frame_ts=0.0, last_matched_tick_frame_ts=0.0,
        last_seen_detect_frame_ts=0.0, vx=0.0, vy=0.0, vw=0.0, vh=0.0,
        state=MaskState.PENDING, confidence=1.0, created_frame_ts=0.0,
    )
    count_calls = []
    monkeypatch.setattr(bench, "count", lambda name, n=1: count_calls.append((name, n)))

    class TwoFrameEvent:
        n = 0
        def wait(self, timeout=None):
            self.n += 1
            if self.n == 1:
                thread._latest_ctx = first
                thread._latest_views = [view]
                thread._latest_generation = 1
                return True
            if self.n == 2:
                thread._latest_ctx = duplicate
                thread._latest_views = [view]
                thread._latest_generation = 1
                return True
            thread._running = False
            return False
        def clear(self):
            pass

    thread._new_frame_event = TwoFrameEvent()
    thread._running = True
    thread._worker()

    assert thread._last_processed_ts == 0.0
    result = thread.get_result()
    assert result is not None
    assert result.ctx is first
    assert count_calls.count(("fast_frame_dropped_dedup_total", 1)) == 1


def _minimal_tracker_config():
    # Exact config shape the production registry consumes; expiration thresholds
    # are deliberately inert in this registry.mark_matched test.
    return TrackerConfig(
        screen_w=8, screen_h=8, max_masks=4, lost_after_s=1.0,
        max_slow_age_s=0.5, expire_after_lost_s=2.0, confirm_after=1,
        fast_max_drift_s=0.5, fast_tentative_min_matches=2,
        fast_tentative_max_misses=2, fast_suspect_timeout_s=0.25,
        fast_lost_after_s=1.0, weights_source_slow=(0.5, 0.5),
        weights_source_fast=(0.5, 0.5), match_score_min_slow=0.0,
        match_score_min_fast=0.0, source_confidence_slow=0.0,
        source_confidence_fast=0.0, geo_gate_base_radius_px=1.0,
        geo_gate_velocity_k=1.0, geo_gate_dt_ref=1.0,
        continuity_bonus_max=0.0, continuity_tau_s=1.0, smooth_alpha=0.5,
        dead_zone_min_px=0.0, dead_zone_rel=0.0, velocity_dead_zone=0.0,
        dt_slow_max=1.0, teleport_thresh=1.0, vx_max=1.0, vy_max=1.0,
        vw_max=1.0, vh_max=1.0, dt_cap=0.35, damping_rate=0.0,
        min_mask_size=1.0, hash_history_max=4, hash_top_k=1,
    )


def _registry_with_one_mask():
    missing = MissingTimestampCounter()
    registry = MaskRegistry(_minimal_tracker_config(), missing_ts_counter=missing)
    mask = registry.create((1, 1, 2, 2), event_frame_id=1,
                           detected_frame_ts=0.0,
                           template=np.zeros((2, 2), dtype=np.uint8))
    assert mask is not None
    return registry, mask, missing


def test_registry_missing_detected_timestamp_counts_once(monkeypatch):
    registry, mask, missing = _registry_with_one_mask()
    counts = []
    monkeypatch.setattr(bench, "count", lambda name, n=1: counts.append((name, n)))
    registry.mark_matched(mask.uid, ts=0.0, event_frame_id=2,
                          detected_frame_ts=None)
    assert missing.total == 1
    assert counts.count(("registry_mark_matched_missing_ts_total", 1)) == 1


def test_timestamp_zero_is_valid_on_registry_and_mask_path(monkeypatch):
    registry, mask, missing = _registry_with_one_mask()
    counts = []
    monkeypatch.setattr(bench, "count", lambda name, n=1: counts.append((name, n)))
    registry.mark_matched(mask.uid, ts=0.0, event_frame_id=2,
                          detected_frame_ts=0.0, source="slow")
    assert missing.total == 0
    assert not any(name == "registry_mark_matched_missing_ts_total" for name, _ in counts)
    assert mask.last_matched_tick_frame_ts == 0.0
    assert mask.last_seen_detect_frame_ts == 0.0
def _registry_with_lifecycle_config(lost_after_s=1.0, fast_lost_after_s=1.0):
    config = _minimal_tracker_config()
    values = {name: getattr(config, name) for name in config.__dataclass_fields__}
    values["lost_after_s"] = lost_after_s
    values["fast_lost_after_s"] = fast_lost_after_s
    return MaskRegistry(TrackerConfig(**values))


def _create_lifecycle_mask(registry, ts=0.0):
    return registry.create((1, 1, 2, 2), event_frame_id=1, detected_frame_ts=ts,
                           template=np.zeros((2, 2), dtype=np.uint8))


def _tick_registry(registry, ts):
    registry.tick_and_expire(ts, event_frame_id=2, updated_uids=set(), detected_frame_ts=ts)


def test_stale_slow_without_fast_update_transitions_to_lost():
    registry = _registry_with_lifecycle_config()
    mask = _create_lifecycle_mask(registry, 0.0)
    _tick_registry(registry, 1.0)
    assert mask.state == MaskState.LOST


def test_recent_fast_update_prevents_lost_when_slow_reference_is_stale():
    registry = _registry_with_lifecycle_config()
    mask = _create_lifecycle_mask(registry, 0.0)
    mask.fast_kin = MaskKinematics(vx_f=0.0, vy_f=0.0, last_fast_frame_ts=1.5)
    _tick_registry(registry, 2.0)
    assert mask.state != MaskState.LOST

def test_stale_slow_and_fast_references_transition_to_lost():
    registry = _registry_with_lifecycle_config()
    mask = _create_lifecycle_mask(registry, 0.0)
    mask.fast_kin = MaskKinematics(vx_f=0.0, vy_f=0.0, last_fast_frame_ts=0.0)
    _tick_registry(registry, 1.0)
    assert mask.state == MaskState.LOST


def test_never_slow_updated_uses_continuity_reference_timestamp():
    registry = _registry_with_lifecycle_config(lost_after_s=0.75)
    mask = _create_lifecycle_mask(registry, 1.0)
    assert mask.last_slow_frame_ts is None
    assert mask.continuity_ref_frame_ts == 1.0
    # A prior match-time value would make the threshold elapsed; initial continuity ref does not.
    mask.last_matched_tick_frame_ts = 0.0
    _tick_registry(registry, 1.5)
    assert mask.state != MaskState.LOST


def test_registry_create_rejects_fast_source():
    registry = _registry_with_lifecycle_config()
    try:
        registry.create((1, 1, 2, 2), event_frame_id=1, detected_frame_ts=0.0,
                        template=np.zeros((2, 2), dtype=np.uint8), source="fast")
    except ValueError:
        pass
    else:
        raise AssertionError("source='fast' must raise ValueError")

def test_fast_motion_update_records_processed_fast_frame_timestamp():
    from tracker.motion import apply_detection

    registry = _registry_with_lifecycle_config()
    mask = _create_lifecycle_mask(registry, 0.0)
    apply_detection(mask, (2, 1, 2, 2), detect_ts=7.5, source="fast",
                    config=registry.cfg, vx_f=1.0, vy_f=2.0)
    assert mask.fast_kin.last_fast_frame_ts == 7.5
def _registry_with_lifecycle_config(lost_after_s=1.0, fast_lost_after_s=1.0):
    config = _minimal_tracker_config()
    values = {name: getattr(config, name) for name in config.__dataclass_fields__}
    values["lost_after_s"] = lost_after_s
    values["fast_lost_after_s"] = fast_lost_after_s
    return MaskRegistry(TrackerConfig(**values))


def _create_lifecycle_mask(registry, ts=0.0):
    return registry.create((1, 1, 2, 2), event_frame_id=1, detected_frame_ts=ts,
                           template=np.zeros((2, 2), dtype=np.uint8))


def _tick_registry(registry, ts):
    registry.tick_and_expire(ts, event_frame_id=2, updated_uids=set(), detected_frame_ts=ts)


def test_stale_slow_without_fast_update_transitions_to_lost():
    registry = _registry_with_lifecycle_config()
    mask = _create_lifecycle_mask(registry, 0.0)
    _tick_registry(registry, 1.0)
    assert mask.state == MaskState.LOST


def test_recent_fast_update_prevents_lost_when_slow_reference_is_stale():
    registry = _registry_with_lifecycle_config()
    mask = _create_lifecycle_mask(registry, 0.0)
    mask.fast_kin = MaskKinematics(vx_f=0.0, vy_f=0.0, last_fast_frame_ts=1.5)
    _tick_registry(registry, 2.0)
    assert mask.state != MaskState.LOST

def test_stale_slow_and_fast_references_transition_to_lost():
    registry = _registry_with_lifecycle_config()
    mask = _create_lifecycle_mask(registry, 0.0)
    mask.fast_kin = MaskKinematics(vx_f=0.0, vy_f=0.0, last_fast_frame_ts=0.0)
    _tick_registry(registry, 1.0)
    assert mask.state == MaskState.LOST


def test_never_slow_updated_uses_continuity_reference_timestamp():
    registry = _registry_with_lifecycle_config(lost_after_s=0.75)
    mask = _create_lifecycle_mask(registry, 1.0)
    assert mask.last_slow_frame_ts is None
    assert mask.continuity_ref_frame_ts == 1.0
    # A prior match-time value would make the threshold elapsed; initial continuity ref does not.
    mask.last_matched_tick_frame_ts = 0.0
    _tick_registry(registry, 1.5)
    assert mask.state != MaskState.LOST


def test_registry_create_rejects_fast_source():
    registry = _registry_with_lifecycle_config()
    try:
        registry.create((1, 1, 2, 2), event_frame_id=1, detected_frame_ts=0.0,
                        template=np.zeros((2, 2), dtype=np.uint8), source="fast")
    except ValueError:
        pass
    else:
        raise AssertionError("source='fast' must raise ValueError")

def test_fast_motion_update_records_processed_fast_frame_timestamp():
    from tracker.motion import apply_detection

    registry = _registry_with_lifecycle_config()
    mask = _create_lifecycle_mask(registry, 0.0)
    apply_detection(mask, (2, 1, 2, 2), detect_ts=7.5, source="fast",
                    config=registry.cfg, vx_f=1.0, vy_f=2.0)
    assert mask.fast_kin.last_fast_frame_ts == 7.5

