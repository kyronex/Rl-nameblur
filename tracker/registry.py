# tracker/registry.py
from __future__ import annotations
import logging
import threading
from typing import Dict, List, Optional
import numpy as np
from core.mask import Mask, MaskState
from tracker.models import TrackerConfig
from bench import bench
from bench.lifecycle import LifecycleEvent
from core.timebase import MissingTimestampCounter, NegativeDtCounter, is_elapsed

log = logging.getLogger("tracker.registry")

class MaskRegistry:
    def __init__(self, config: TrackerConfig, negative_dt_counter: NegativeDtCounter = None, missing_ts_counter: MissingTimestampCounter = None):
        self._masks: Dict[int, Mask] = {}
        self._next_uid: int = 0
        self.cfg = config
        self.negative_dt_counter = negative_dt_counter or NegativeDtCounter()
        self.missing_ts_counter = missing_ts_counter or MissingTimestampCounter()
        self._missing_ts_warning_emitted = False
        self._lock = threading.Lock()

    # ── accès ─────────────────────────────────────────────
    @property
    def masks(self) -> List[Mask]:
        with self._lock:
            return list(self._masks.values())

    def get(self, uid: int) -> Optional[Mask]:
        with self._lock:
            return self._masks.get(uid)

    def __len__(self) -> int:
        return len(self._masks)

    def __contains__(self, uid: int) -> bool:
        return uid in self._masks

    # ── CRUD ──────────────────────────────────────────────
    def _add(self, mask: Mask, event_frame_id: int) -> Mask:
        if mask.uid in self._masks:
            raise ValueError(f"uid {mask.uid} déjà présent")
        if len(self._masks) >= self.cfg.max_masks:
            self._evict_one(event_frame_id)
        self._masks[mask.uid] = mask
        return mask

    def create(self, rect: tuple, event_frame_id: int, detected_frame_ts: Optional[float], template: np.ndarray, source: str = "slow", **kwargs) -> Optional[Mask]:
        if source != "slow":
            raise ValueError(f"MaskRegistry.create only supports source='slow', got {source!r}")
        if not isinstance(template, np.ndarray):
            raise TypeError(f"MaskRegistry.create.template must be numpy.ndarray, got {type(template).__name__}")
        with self._lock:
            if detected_frame_ts is None:
                self.missing_ts_counter.increment()
                bench.gauge("missing_ts_total", self.missing_ts_counter.total)
                bench.count("registry_create_missing_detected_frame_ts_total")
                return None
            uid = self._next_uid
            self._next_uid += 1
            _frame_ts = detected_frame_ts
            # Un changement de confirm_after ne s'applique pas aux masques existants.
            initial_state = (
                MaskState.CONFIRMED if self.cfg.confirm_after <= 1 else MaskState.PENDING
            )
            mask = Mask(
                uid=uid,
                rect=rect,
                last_detected_rect=rect,
                last_detected_frame_ts=detected_frame_ts,
                last_source=source,
                template=template,
                confidence=kwargs.pop("confidence", 1.0),
                confirm_after=self.cfg.confirm_after,
                hash_history_max=self.cfg.hash_history_max,
                state=initial_state,
                frames_matched=1,
                last_matched_tick_frame_ts=_frame_ts,
                last_seen_detect_frame_ts=_frame_ts,
                created_frame_ts=_frame_ts,
                lost_since_tick_frame_ts=None,
                **kwargs,
            )
            added = self._add(mask, event_frame_id)
            bench.count("registry_create_total")
            return added

    def remove(self, uid: int) -> Optional[Mask]:
        with self._lock:
            return self._masks.pop(uid, None)

    # ── mise à jour post-match ────────────────────────────
    def mark_matched(self,uid: int,ts: Optional[float],event_frame_id: int,detected_frame_ts: Optional[float] = None,source: str = "unknown") -> None:
        with self._lock:
            mask = self._masks.get(uid)
            if mask is None:
                return
            if ts is None or detected_frame_ts is None:
                self.missing_ts_counter.increment()
                bench.gauge("missing_ts_total", self.missing_ts_counter.total)
                bench.count("registry_mark_matched_missing_ts_total")
                return
            _frame_ts = detected_frame_ts
            if source == "fast":
                # Fast updates geometry/recency only: lifecycle and confirmation
                # remain Slow-only (A7/A10).
                bench.count("mask_transition_matched_total")
                mask.total_matches_cumul += 1
                mask.last_matched_tick_frame_ts = ts
                mask.last_seen_detect_frame_ts = _frame_ts
                mask.lost_since_tick_frame_ts = None
                mask.lost_since_detect_frame_ts = None
            else:
                mask.transition("matched", ts, detected_frame_ts=_frame_ts, event_frame_id=event_frame_id)
                if source == "slow":
                    mask.last_slow_frame_ts = ts

    # ── expiration ────────────────────────────────────────
    def tick_and_expire(self,ts: float,event_frame_id: int,updated_uids: set = None,detected_frame_ts: float = None) -> List[Mask]:
        """
         Cycle de vie temporel (B-04) :
          - mask non-matché depuis les délais slow et Fast configurés → état LOST
          - mask LOST depuis > expire_after_lost_s        → purge
        """
        with self._lock:
            if ts is None:
                self.missing_ts_counter.increment()
                bench.gauge("missing_ts_total", self.missing_ts_counter.total)
                if not self._missing_ts_warning_emitted:
                    log.warning("[MaskRegistry.tick_and_expire] frame_ts absent; cycle ignoré (masques conservés)")
                    self._missing_ts_warning_emitted = True
                return []
            if detected_frame_ts is None:
                self.missing_ts_counter.increment()
                bench.gauge("missing_ts_total", self.missing_ts_counter.total)
                return []
            if updated_uids is None:
                updated_uids = set()
            expired: List[Mask] = []
            expire_after_lost_s = self.cfg.expire_after_lost_s
            lost_after_s = self.cfg.lost_after_s
            fast_lost_after_s = self.cfg.fast_lost_after_s
            for mask in list(self._masks.values()):
                is_matched_this_tick = mask.uid in updated_uids

                if not is_matched_this_tick:
                    # Transition vers LOST si hors-vue depuis trop longtemps
                    if mask.state in (MaskState.PENDING, MaskState.TENTATIVE, MaskState.CONFIRMED):
                        if ts < mask.last_matched_tick_frame_ts:
                            self.negative_dt_counter.increment()
                        slow_ref = (mask.last_slow_frame_ts if mask.last_slow_frame_ts is not None
                                    else mask.continuity_ref_frame_ts)
                        last_fast = mask.fast_kin.last_fast_frame_ts
                        slow_stale = is_elapsed(ts, slow_ref, lost_after_s)
                        fast_stale = (last_fast is None
                                      or is_elapsed(ts, last_fast, fast_lost_after_s))
                        if slow_stale and fast_stale:
                            mask.transition("missing", ts, detected_frame_ts=detected_frame_ts, event_frame_id=event_frame_id)
                            bench.count("registry_lost_total")

                # Purge des LOST trop vieux (qu'ils aient été ré-évalués ce tick ou non)
                if mask.state == MaskState.LOST and mask.lost_since_tick_frame_ts is not None:
                    if ts < mask.lost_since_tick_frame_ts:
                        self.negative_dt_counter.increment()
                    if is_elapsed(ts, mask.lost_since_tick_frame_ts, expire_after_lost_s):
                        expired.append(mask)
                        del self._masks[mask.uid]
                        bench.count("registry_expire_total")
                        bench.emit_lifecycle(LifecycleEvent.EXPIRED, mask, event_frame_id=event_frame_id, reason="ttl_expired")
            # L3.2 — gauges états courants (fin de boucle, après toutes transitions)
            confirmed = sum(1 for m in self._masks.values() if m.state == MaskState.CONFIRMED)
            pending   = sum(1 for m in self._masks.values() if m.state == MaskState.PENDING)
            tentative = sum(1 for m in self._masks.values() if m.state == MaskState.TENTATIVE)
            lost      = sum(1 for m in self._masks.values() if m.state == MaskState.LOST)
            bench.gauge("registry_confirmed", confirmed)
            bench.gauge("registry_pending",   pending)
            bench.gauge("registry_tentative", tentative)
            bench.gauge("registry_lost",      lost)
            return expired

    def force_lost(self, uid, ts, event_frame_id: int, reason="forced"):
        """3-2c : transition LOST synchrone forcée (RC-bypass-immortel).
        Réutilise le chemin transition("missing", ...) — aucune sémantique d'état nouvelle."""
        with self._lock:
            mask = self._masks.get(uid)
            if mask is None:
                return False
            if ts is None:
                self.missing_ts_counter.increment()
                bench.gauge("missing_ts_total", self.missing_ts_counter.total)
                return False
            if mask.state in (MaskState.PENDING, MaskState.TENTATIVE, MaskState.CONFIRMED):
                mask.transition("missing", ts, mask.last_seen_detect_frame_ts, event_frame_id=event_frame_id, reason=reason)
                bench.count("registry_force_lost_total")
                return True
            return False

    # ── interne ───────────────────────────────────────────
    def _evict_one(self, event_frame_id: int) -> None:
        if not self._masks:
            return
        worst = min(
            self._masks.values(),
            key=lambda m: (
                0 if m.state == MaskState.LOST else
                1 if m.state == MaskState.PENDING else
                2
            ) * 1e9 - m.last_matched_tick_frame_ts,
        )
        log.warning(
            f"[Registry] Éjection mask {worst.uid} "
            f"(état={worst.state.name}, masks={len(self._masks)}/{self.cfg.max_masks})"
        )
        del self._masks[worst.uid]
        bench.emit_lifecycle(LifecycleEvent.EVICTED, worst, event_frame_id=event_frame_id, reason="max_capacity")
        bench.count("registry_evict_total")
