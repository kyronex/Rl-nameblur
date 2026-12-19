# core/mask.py
from __future__ import annotations
from collections import deque
from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Optional, List , Deque
import numpy as np
import logging
from core.box import Box
from bench.bench     import bench
from bench.lifecycle import LifecycleEvent
from core.signature import serialize_signature

log = logging.getLogger("core.mask")
#Pk fait elle cela
_UNSPECIFIED_SOURCE = "unk" + "nown"


class MaskState(Enum):
    PENDING   = auto()   # vient d'apparaître, pas encore confirmé
    TENTATIVE = auto()  # suivi rapide plausible, flouté
    CONFIRMED = auto()   # vu assez de fois → on blur
    LOST      = auto()   # plus détecté, en sursis

@dataclass(frozen=True, slots=True)
class MaskKinematics:
    """Sous-objet cinematique FAST d'un Mask — resoud le conflit slow/fast (B-05d Axe 2-b).
    - slow (vx, vy, vw, vh, last_slow_frame_ts) RESTE sur Mask.
    - fast ecrit UNIQUEMENT dans ce sous-objet.
    - last_fast_frame_ts est mis a jour quand NCC confirme ET ncc_v_gate >= 0.55 (LOT 4a-1).
    Le slow ne write JAMAIS dans fast_kin.
    """
    vx_f:         float = 0.0
    vy_f:         float = 0.0
    last_fast_frame_ts: Optional[float] = None

@dataclass(frozen=True, slots=True)
class FastMaskView:
    """
    Évolution du contrat fast :
        Tout nouveau champ requis par le fast tracker doit être ajouté explicitement ici. Cela force la revue du contrat slow→fast à chaque évolution (résout B21).
    """
    uid:              int
    rect:             tuple
    template:         Optional[np.ndarray]
    last_detected_frame_ts: float
    last_matched_tick_frame_ts: float
    last_seen_detect_frame_ts: float
    vx:               float
    vy:               float
    vw:               float
    vh:               float
    state:            MaskState
    confidence:       float
    created_frame_ts: float
    created_frame_id:           int            = -1
    last_detected_frame_id: int            = -1
    fast_kin:  Optional[MaskKinematics] = None
    current_rect: Optional[tuple] = None
    template_capture_frame_ts: Optional[float] = None
    signature:          Optional[dict] = None
    fast_match_streak: int = 0
    fast_miss_streak: int = 0
    fast_suspect: bool = False
    fast_suspect_since_frame_ts: Optional[float] = None
    fast_update_kind: str = _UNSPECIFIED_SOURCE

    last_slow_frame_ts:        Optional[float] = None
    last_source:         str            = _UNSPECIFIED_SOURCE
    total_matches_cumul: int            = 0
    frames_matched:      int            = 0
    lost_since_tick_frame_ts:       Optional[float] = None
    scores:              dict           = field(default_factory=dict)
    hash_history:        list           = field(default_factory=list)

    # -- proprietes compat lecture: .vx_f/.vy_f/.last_fast_frame_ts delegues a fast_kin --
    @property
    def vx_f(self) -> float:
        return self.fast_kin.vx_f if self.fast_kin is not None else 0.0
    @property
    def vy_f(self) -> float:
        return self.fast_kin.vy_f if self.fast_kin is not None else 0.0
    @property
    def last_fast_frame_ts(self) -> Optional[float]:
        return self.fast_kin.last_fast_frame_ts if self.fast_kin is not None else None

def serialize_scores(scores: dict) -> dict:
    """Sérialise le dict scores (hétérogène) pour export/log."""
    out = {}
    for k, v in scores.items():
        if isinstance(v, (int, float)):
            out[k] = round(float(v), 4)
        elif hasattr(v, "to_dict"):
            out[k] = v.to_dict()
        else:
            out[k] = repr(v)
    return out

@dataclass
class Mask:
    # --- Identité & géométrie ---
    uid:                int
    rect:               tuple   # (x, y, w, h)
    last_detected_rect: tuple
    last_detected_frame_ts:   float
    last_matched_tick_frame_ts: float
    created_frame_ts: float
    last_seen_detect_frame_ts: float
    created_frame_id:           int            = -1
    last_detected_frame_id: int            = -1
    last_slow_frame_ts:       Optional[float] = None
    last_source:        str            = "new"
    last_fast_rect:     Optional[tuple] = None

    # --- Cinématique ---
    vx:                 float          = 0.0
    vy:                 float          = 0.0
    vw:                 float          = 0.0
    vh:                 float          = 0.0
    # --- Cinématique fast ---
    confidence:         float          = 0.0
    template:           Optional[np.ndarray] = None
    template_capture_frame_ts: Optional[float] = None
    signature:          Optional[dict] = None
    fast_match_streak: int = 0
    fast_miss_streak: int = 0
    fast_suspect: bool = False
    fast_suspect_since_frame_ts: Optional[float] = None
    fast_kin: MaskKinematics = field(default_factory=lambda: MaskKinematics())
    scores:             dict           = field(default_factory=dict)

    # --- Cycle de vie : état + compteurs ---
    state:              MaskState      = MaskState.PENDING
    frames_matched:     int            = 0
    total_matches_cumul: int           = 0

    # --- Cycle de vie : timestamps
    lost_since_tick_frame_ts:      Optional[float]= None

    # --- Cycle de vie : timestamps capture (latences: mask_revive_latency_ms, mask_confirm_latency_ms) ---
    lost_since_detect_frame_ts:      Optional[float]= None

    confirm_after:      int            = field(default=1, repr=False)
    lost_after_s:       float          = field(default=1.0, repr=False)
    expire_after_lost_s: float         = field(default=10.0, repr=False)
    hash_history_max:   int            = field(default=5, repr=False)

    hash_history:       Deque[int]     = field(init=False)

    @property
    def continuity_ref_frame_ts(self) -> float:
        """Référence de continuité : dernière mise à jour Slow, sinon détection initiale."""
        return (self.last_slow_frame_ts if self.last_slow_frame_ts is not None
                else self.last_detected_frame_ts)

    def __post_init__(self):
        self.hash_history = deque(maxlen=self.hash_history_max)

    def transition(self, event: str, ts: float, detected_frame_ts: float, event_frame_id: int, reason: str = None) -> MaskState:
        """Fait progresser l'état du mask en fonction d'un événement.
            `last_matched_tick_frame_ts` est rafraîchi exclusivement sur `event="matched"` toute sonde mesurant l'âge du dernier match doit lire `last_matched_tick_frame_ts`.
            `ts` et `detected_frame_ts` proviennent de timestamps de capture;
            les durées métier utilisent exclusivement l’horodatage de frame.
            Ne jamais mélanger les bases temporelles d’un même calcul de latence.
        """
        if event == "matched":
            bench.count("mask_transition_matched_total")
            if self.last_source == "slow" and self.fast_suspect:
                self.fast_suspect = False
                self.fast_suspect_since_frame_ts = None
                bench.count("fast_suspect_cleared_total")
            prev_lost_since_detect_frame_ts = self.lost_since_detect_frame_ts
            self.frames_matched += 1
            self.total_matches_cumul += 1
            self.last_matched_tick_frame_ts = ts
            self.last_seen_detect_frame_ts = detected_frame_ts
            self.lost_since_tick_frame_ts = None
            self.lost_since_detect_frame_ts = None

            if self.state == MaskState.TENTATIVE:
                self.state = MaskState.CONFIRMED
                self.fast_match_streak = self.fast_miss_streak = 0
                bench.count("mask_promote_total")
                bench.probe("mask_confirm_latency_ms", (detected_frame_ts - self.created_frame_ts) * 1000.0)
                bench.emit_lifecycle(LifecycleEvent.CONFIRMED, self, event_frame_id=event_frame_id, reason=None)
            elif self.state == MaskState.PENDING and self.frames_matched >= self.confirm_after:
                self.state = MaskState.CONFIRMED
                bench.count("mask_promote_total")
                bench.probe("mask_confirm_latency_ms", (detected_frame_ts - self.created_frame_ts) * 1000.0)
                bench.emit_lifecycle(LifecycleEvent.CONFIRMED, self, event_frame_id=event_frame_id, reason=None)
            elif self.state == MaskState.LOST:
                if prev_lost_since_detect_frame_ts is not None:
                    bench.probe("mask_revive_latency_ms", (detected_frame_ts - prev_lost_since_detect_frame_ts) * 1000.0)
                self.state = MaskState.CONFIRMED
                self.last_seen_detect_frame_ts = detected_frame_ts
                self.frames_matched = 1
                bench.count("mask_revive_total")
                if self.last_source == "slow":
                    bench.count("revive_slow_total")
                    main_frame_id = bench.read_gauge("main_frame_id")
                    if main_frame_id is None:
                        bench.count("revive_slow_lag_unchecked_total")
                    elif event_frame_id == main_frame_id:
                        bench.count("revive_slow_lag_zero_total")
                elif self.last_source == "fast":
                    bench.count("revive_fast_total")
                bench.emit_lifecycle(LifecycleEvent.REVIVE, self, event_frame_id=event_frame_id, reason=None)
        elif event == "tentative":
            if self.state == MaskState.PENDING and not self.fast_suspect:
                self.state = MaskState.TENTATIVE
                bench.emit_lifecycle(LifecycleEvent.TENTATIVE, self, event_frame_id=event_frame_id, reason=reason)
        elif event == "demoted":
            if self.state == MaskState.TENTATIVE:
                self.state = MaskState.PENDING
                self.fast_match_streak = 0
                bench.emit_lifecycle(LifecycleEvent.DEMOTED, self, event_frame_id=event_frame_id, reason=reason)
        elif event == "suspect_timeout":
            if self.state == MaskState.TENTATIVE:
                self.state = MaskState.PENDING
                self.fast_suspect = False
                self.fast_suspect_since_frame_ts = None
                self.fast_match_streak = 0
                bench.emit_lifecycle(LifecycleEvent.DEMOTED, self, event_frame_id=event_frame_id, reason=reason)
        elif event == "missing":
            bench.count("mask_transition_missing_total")
            if self.state in (MaskState.PENDING, MaskState.TENTATIVE, MaskState.CONFIRMED):
                self.state = MaskState.LOST
                self.lost_since_tick_frame_ts = ts
                self.lost_since_detect_frame_ts = detected_frame_ts
                self.frames_matched = 0
                bench.count("mask_to_lost_total")
                bench.probe("mask_lost_latency_ms", (detected_frame_ts - self.created_frame_ts) * 1000.0)
                bench.emit_lifecycle(LifecycleEvent.LOST, self, event_frame_id=event_frame_id, reason=None)
        lost_tick_defined = self.lost_since_tick_frame_ts is not None
        lost_detect_defined = self.lost_since_detect_frame_ts is not None
        invariant_ok = ((self.state == MaskState.LOST) == lost_tick_defined
                        and (self.state == MaskState.LOST) == lost_detect_defined)
        if not invariant_ok:
            bench.count("mask_transition_ct4_invariant_violation_total")
            log.warning(
                "[Mask.transition] invariant LOST violé uid=%s state=%s "
                "lost_since_tick_frame_ts=%r lost_since_detect_frame_ts=%r",
                self.uid, self.state.name, self.lost_since_tick_frame_ts,
                self.lost_since_detect_frame_ts,
            )
        return self.state

    def to_fast_view(self) -> FastMaskView:
        """
        Émet un snapshot immuable pour le thread fast tracker.
        """
        # Share the template array without copying; Fast treats it as immutable
        # and replaces its worker-local FastMaskView when refreshing a template.
        template = self.template
        if template is not None and template.flags.writeable:
            template.flags.writeable = False
        return FastMaskView(
            uid=self.uid,
            last_detected_frame_id=self.last_detected_frame_id,
            created_frame_id=self.created_frame_id,
            rect=self.rect,
            template=template,
            template_capture_frame_ts=self.template_capture_frame_ts,
            last_detected_frame_ts=self.last_detected_frame_ts,
            last_matched_tick_frame_ts=self.last_matched_tick_frame_ts,
            last_seen_detect_frame_ts=self.last_seen_detect_frame_ts,
            vx=self.vx,
            vy=self.vy,
            vw=self.vw,
            vh=self.vh,
            state=self.state,
            confidence=self.confidence,
            fast_kin=self.fast_kin,
            current_rect=self.rect,
            signature=self.signature,
            last_slow_frame_ts=self.last_slow_frame_ts,
            last_source=self.last_source,
            total_matches_cumul=self.total_matches_cumul,
            frames_matched=self.frames_matched,
            fast_match_streak=self.fast_match_streak,
            fast_miss_streak=self.fast_miss_streak,
            fast_suspect=self.fast_suspect,
            fast_suspect_since_frame_ts=self.fast_suspect_since_frame_ts,
            created_frame_ts=self.created_frame_ts,
            lost_since_tick_frame_ts=self.lost_since_tick_frame_ts,
            scores=dict(self.scores),
            hash_history=list(self.hash_history),
        )

    def to_dict(self) -> dict:
        return {
            "uid":               self.uid,
            "rx":                self.rect[0],
            "ry":                self.rect[1],
            "rw":                self.rect[2],
            "rh":                self.rect[3],
            "ldr_x":             self.last_detected_rect[0],
            "ldr_y":             self.last_detected_rect[1],
            "ldr_w":             self.last_detected_rect[2],
            "ldr_h":             self.last_detected_rect[3],
            "last_detected_frame_ts":  round(self.last_detected_frame_ts, 4),
            "last_source":       self.last_source,
            "vx":                round(self.vx, 2),
            "vy":                round(self.vy, 2),
            "vw":                round(self.vw, 2),
            "vh":                round(self.vh, 2),
            "confidence":        round(self.confidence, 4),
            "fast_match_streak": self.fast_match_streak,
            "fast_miss_streak": self.fast_miss_streak,
            "fast_suspect": self.fast_suspect,
            "fast_suspect_since_frame_ts": self.fast_suspect_since_frame_ts,
            "scores":            serialize_scores(self.scores),
            "state":             self.state.name,
            "frames_matched":    self.frames_matched,
            "total_matches_cumul":  self.total_matches_cumul,
            "last_matched_tick_frame_ts":      round(self.last_matched_tick_frame_ts, 4),
            "created_frame_ts":        round(self.created_frame_ts, 4),
            "lost_since_tick_frame_ts":     round(self.lost_since_tick_frame_ts, 4) if self.lost_since_tick_frame_ts is not None else None,
            **serialize_signature(self.signature),
        }
