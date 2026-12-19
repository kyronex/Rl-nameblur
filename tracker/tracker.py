# tracker/tracker.py
"""
Orchestrateur principal du tracking.
"""

import logging
import threading
import numpy as np
from config import cfg as _global_cfg
from tracker.models import TrackerConfig, Detection
from tracker.registry import MaskRegistry
from tracker.associator import Associator
from tracker.motion import apply_detection, predict_position
from tracker.hasher import compute_phash
from core.mask import MaskState
from bench.bench             import bench
from bench.lifecycle import LifecycleEvent
from core.timebase import MissingTimestampCounter, NegativeDtCounter, is_elapsed

log = logging.getLogger("tracker.tracker")

class Tracker:

    def __init__(self, config: TrackerConfig = None, negative_dt_counter: NegativeDtCounter = None, missing_ts_counter: MissingTimestampCounter = None):
        self.cfg = config or TrackerConfig()
        self.negative_dt_counter = negative_dt_counter or NegativeDtCounter()
        self.missing_ts_counter = missing_ts_counter or MissingTimestampCounter()
        self._missing_ts_log_lock = threading.Lock()
        self._missing_ts_warning_emitted = False
        self.registry = MaskRegistry(self.cfg, self.negative_dt_counter, self.missing_ts_counter)
        self._slow_blur_zones = []
        self.associator = Associator(self.cfg)
        self._cfg_version = _global_cfg.version

    # ───────────────────────────────────────────────
    #  API PUBLIQUE
    # ───────────────────────────────────────────────

    def take_slow_blur_zones(self) -> list:
        """Return and clear one-shot blur zones from the latest Slow apply call."""
        zones = self._slow_blur_zones
        self._slow_blur_zones = []
        return zones

    def apply_slow_detections(self, frame: np.ndarray, detections: list,detected_frame_ts: float = None) -> tuple:
        """
        Applique une vague de détections SLOW.
        Calcule le phash, met à jour les masks matchés et crée les nouveaux masks.
        Returns: (matched_uids, created_uids)
        """
        with bench.timer("tracker_apply_slow_detections_ms"):
            self._slow_blur_zones = []
            if detected_frame_ts is None:
                self._skip_missing_frame_ts("apply_slow_detections")
                return set(), set()
            ts = detected_frame_ts
            H, W = frame.shape[:2]
            bench.count("tracker_detections_in", len(detections))
            # ── 1. Detection objects + phash ──
            det_objects = []
            for d in detections:
                x, y, w, h = (int(v) for v in d.rect)
                # 3. Clamp aux bornes du frame (sécurité anti-crash)
                x = max(0, min(x, W - 1))    # x dans [0, W-1]
                y = max(0, min(y, H - 1))    # y dans [0, H-1]
                w = max(1, min(w, W - x))    # w >= 1, et x+w <= W
                h = max(1, min(h, H - y))
                clamped_rect = (x, y, w, h)
                crop = frame[y:y+h, x:x+w]
                phash = compute_phash(crop)
                #log.info("phash=%s ", phash)
                det_objects.append(Detection(
                    rect=clamped_rect,
                    phash=phash,
                    source=d.source or "slow",
                    confidence=d.confidence,
                    template=d.template,
                    scores=d.scores,
                    signature=d.signature,
                    source_frame_id=d.source_frame_id
                ))
            for det in det_objects:
                bench.emit_detection(det)
            active = self.registry.masks
            # ── 2. Association ──
            matches, unmatched_dets, unmatched_masks = self.associator.associate(det_objects, active, ts)
            # ── 3. Matchés : maj motion + phash + champs métier ──
            matched_uids = set()
            for det_idx, mask_idx in matches:
                mask = active[mask_idx]
                det = det_objects[det_idx]
                apply_detection(mask, det.rect, ts, det.source, self.cfg, negative_dt_counter=self.negative_dt_counter)
                if det.phash is not None:
                    mask.hash_history.append(det.phash)
                mask.confidence = det.confidence
                if det.template is not None:
                    mask.template = det.template
                    mask.template_capture_frame_ts = detected_frame_ts
                if det.scores:
                    mask.scores = det.scores
                if det.signature is not None:
                    mask.signature = det.signature
                mask.last_detected_frame_id = det.source_frame_id
                bench.emit_lifecycle(LifecycleEvent.DETECTED, mask, event_frame_id=det.source_frame_id, reason="slow_detections")
                self.registry.mark_matched(mask.uid, ts=ts, event_frame_id=det.source_frame_id, detected_frame_ts=detected_frame_ts, source="slow")
                matched_uids.add(mask.uid)
            # ── 4. Nouveaux masks ──
            created_uids = set()
            for det_idx in unmatched_dets:
                det = det_objects[det_idx]
                if det.template is None:
                    bench.count("tracker_create_missing_template_total")
                    self._slow_blur_zones.append(det.rect)
                    continue
                mask = self.registry.create(det.rect, event_frame_id=det.source_frame_id, source=det.source, detected_frame_ts=detected_frame_ts, template=det.template, last_detected_frame_id=det.source_frame_id, created_frame_id=det.source_frame_id)
                if mask is None:
                    continue
                if det.phash is not None:
                    mask.hash_history.append(det.phash)
                mask.confidence = det.confidence
                mask.template = det.template
                mask.template_capture_frame_ts = detected_frame_ts
                mask.scores = det.scores
                mask.signature = det.signature
                bench.emit_lifecycle(LifecycleEvent.CREATED, mask, event_frame_id=det.source_frame_id, reason=None)
                if mask.state == MaskState.CONFIRMED:
                    bench.emit_lifecycle(LifecycleEvent.CONFIRMED, mask, event_frame_id=det.source_frame_id, reason=None)
                created_uids.add(mask.uid)
            return matched_uids, created_uids

    def apply_fast_detections(self,frame: np.ndarray,uid_to_rect: dict,fast_ts: float,detected_frame_ts: float,uid_to_event_frame_id: dict[int, int], uid_to_kind: dict = None, accepted_fast_uids: set = None) -> set:
        """
        Commit direct des résultats du fast tracker
        """
        with bench.timer("tracker_apply_fast_detections_ms"):
            if fast_ts is None or detected_frame_ts is None:
                self._skip_missing_frame_ts("apply_fast_detections")
                return set()
            H, W = frame.shape[:2]
            matched_uids = set()
            uid_to_kind = uid_to_kind or {}
            accepted_fast_uids = accepted_fast_uids if accepted_fast_uids is not None else set(uid_to_rect)
            drift_skipped = 0
            drift_max_seen = 0.0
            for uid, (rect, vx_f, vy_f) in uid_to_rect.items():
                mask = self.registry.get(uid)
                if mask is None:
                    continue  # mask purgé entre-temps côté slow
                if mask.state == MaskState.LOST:
                    bench.count("fast_update_on_lost_total")
                    continue
                event_frame_id = uid_to_event_frame_id[uid]
                # ── Garde-fou drift : fast ne peut prolonger qu'un mask
                # confirmé récemment par le slow ──
                drift = fast_ts - mask.last_slow_frame_ts if mask.last_slow_frame_ts is not None else float('inf')
                # Un résultat Fast antérieur à la dernière référence Slow est obsolète.
                if mask.last_slow_frame_ts is not None and not is_elapsed(fast_ts, mask.last_slow_frame_ts, 0.0):
                    self.negative_dt_counter.increment()
                    drift_skipped += 1
                    continue
                elapsed_drift = max(0.0, drift)
                if elapsed_drift > self.cfg.fast_max_drift_s:
                    drift_skipped += 1
                    drift_max_seen = max(drift_max_seen, elapsed_drift if drift != float('inf') else 0)
                    continue
                # Clamp identique à apply_detections
                x, y, w, h = (int(v) for v in rect)
                x = max(0, min(x, W - 1))
                y = max(0, min(y, H - 1))
                w = max(1, min(w, W - x))
                h = max(1, min(h, H - y))
                clamped_rect = (x, y, w, h)
                # Pipeline de mutation strictement aligné sur la branche `matched` de apply_detections (source="fast" → skip phash, pas de template/scores)
                apply_detection(mask, clamped_rect, fast_ts, "fast", self.cfg, vx_f=vx_f, vy_f=vy_f, negative_dt_counter=self.negative_dt_counter)
                self.registry.mark_matched(mask.uid, ts=fast_ts, event_frame_id=event_frame_id, detected_frame_ts=detected_frame_ts, source="fast")
                matched_uids.add(mask.uid)
            for uid in accepted_fast_uids:
                mask = self.registry.get(uid)
                if mask is None or mask.state == MaskState.LOST:
                    continue
                if uid in matched_uids:
                    mask.fast_miss_streak = 0
                    if uid_to_kind.get(uid) == "ncc":
                        mask.fast_match_streak += 1
                        if mask.state == MaskState.PENDING and not mask.fast_suspect and mask.fast_match_streak >= self.cfg.fast_tentative_min_matches:
                            mask.transition("tentative", fast_ts, detected_frame_ts, uid_to_event_frame_id.get(uid, 0))
                    else:
                        mask.fast_match_streak = 0
                    continue
                # L5.1T / Rule 2-ter: suspect masks retain lifecycle streaks on
                # every accepted Fast no-update, whatever the no-update cause.
                if mask.state == MaskState.TENTATIVE or mask.fast_suspect:
                    bench.count("tracker_suspect_miss_frozen_total")
                    continue
                # Only a result for this mask with no update advances the fast miss counter.
                mask.fast_match_streak = 0
                mask.fast_miss_streak += 1
                if mask.state == MaskState.TENTATIVE and mask.fast_miss_streak >= self.cfg.fast_tentative_max_misses:
                    mask.transition("demoted", fast_ts, detected_frame_ts, uid_to_event_frame_id.get(uid, 0), reason="miss_streak")
            if drift_skipped:
                bench.count("tracker_fast_drift_skipped", drift_skipped)
            # Log agrégé une fois par tick fast
            if uid_to_rect:
                log.debug(
                    f"[FAST-APPLY] received={len(uid_to_rect)} "
                    f"applied={len(matched_uids)} drift_skipped={drift_skipped}"
                    + (f" max_drift={drift_max_seen:.1f}s" if drift_skipped else "")
                )
                # Warning agrégé si drift dégradé (signal B-04b)
                #if drift_skipped and drift_skipped >= len(uid_to_rect) // 2:
                    #log.warning(f"[FAST-APPLY] drift dégradé : {drift_skipped}/{len(uid_to_rect)} "f"max_drift={drift_max_seen:.1f}s")
            return matched_uids

    def tick(self,ts: float,event_frame_id: int,updated_uids: set = None,detected_frame_ts: float = None) -> list:
        """
        À appeler chaque frame : predict inertiel + TTL + purge.
        Returns: list[Mask] CONFIRMED.
        """
        with bench.timer("tracker_tick_ms"):
            if ts is None or detected_frame_ts is None:
                self._skip_missing_frame_ts("tick")
                return [m for m in self.registry.masks if m.state == MaskState.CONFIRMED]
            if updated_uids is None:
                updated_uids = set()
            # predict pour les non-matchés cette frame
            for mask in self.registry.masks:
                if mask.uid in updated_uids:
                    continue
                if mask.state == MaskState.LOST:
                    continue
                predict_position(mask, ts, self.cfg.screen_w, self.cfg.screen_h, self.cfg, self.negative_dt_counter)
            expired = self.registry.tick_and_expire(ts, event_frame_id=event_frame_id, updated_uids=updated_uids, detected_frame_ts=detected_frame_ts)
            bench.gauge("negative_dt_total", self.negative_dt_counter.total)
            bench.gauge("missing_ts_total", self.missing_ts_counter.total)

            # Comptage unique post-purge (fusionne return + instrumentation)
            confirmed = []
            n_pending = 0
            n_tentative = 0
            n_lost = 0
            for m in self.registry.masks:
                if m.state == MaskState.CONFIRMED:
                    confirmed.append(m)
                elif m.state == MaskState.PENDING:
                    n_pending += 1
                elif m.state == MaskState.TENTATIVE:
                    n_tentative += 1
                elif m.state == MaskState.LOST:
                    n_lost += 1

            n_confirmed = len(confirmed)
            bench.gauge("tracker_confirmed", n_confirmed)
            bench.gauge("tracker_pending", n_pending)
            bench.gauge("tracker_tentative", n_tentative)
            bench.gauge("tracker_lost", n_lost)
            bench.gauge("tracker_masks_total", n_confirmed + n_pending + n_tentative + n_lost)

            return confirmed

    def _skip_missing_frame_ts(self, operation: str) -> None:
        """Count and rate-limit a warning for an update lacking capture time."""
        self.missing_ts_counter.increment()
        bench.gauge("missing_ts_total", self.missing_ts_counter.total)
        with self._missing_ts_log_lock:
            if not self._missing_ts_warning_emitted:
                log.warning("[Tracker.%s] frame_ts absent; mise à jour ignorée (masques conservés)", operation)
                self._missing_ts_warning_emitted = True

    # ───────────────────────────────────────────────
    #  ACCESSEURS DEBUG
    # ───────────────────────────────────────────────

    def all_masks(self):
        return self.registry.masks

    # ───────────────────────────────────────────────
    #  HOT-RELOAD
    # ───────────────────────────────────────────────

    def reload_config(self, new_config: TrackerConfig) -> None:
        """
        Propage un nouveau snapshot de config à tous les sous-composants.
        À appeler entre deux frames (jamais pendant apply_detections/tick)
        depuis le thread main, quand cfg.version a changé.
        """
        self.cfg = new_config
        self.registry.cfg = new_config
        self.associator.cfg = new_config
        log.info("[Tracker] Config rechargée")

    def maybe_reload(self) -> bool:
        """
        Vérifie la version du singleton `cfg` global et recharge si changée.
        À appeler en début de chaque frame — coût steady-state : 1 comparaison int.
        Returns: True si reload effectué, False sinon.
        """
        current = _global_cfg.version
        if current == self._cfg_version:
            return False
        old_version = self._cfg_version
        try:
            self.reload_config(TrackerConfig())
        except Exception as e:
            log.error(f"[Tracker] Échec reload v{old_version}→v{current}: {e}")
            return False
        self._cfg_version = current
        log.info(f"[Tracker] Hot-reload v{old_version}→v{current}")
        return True