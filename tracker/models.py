# tracker/models.py
from __future__ import annotations
from dataclasses import dataclass, fields, field
from typing import Optional
import math
import numpy as np

@dataclass(frozen=True)
class TrackerConfig:
    screen_w: int
    screen_h: int
    max_masks: int
    lost_after_s: float
    max_slow_age_s: float
    expire_after_lost_s: float
    confirm_after: int
    fast_max_drift_s: float
    fast_tentative_min_matches: int
    fast_tentative_max_misses: int
    fast_suspect_timeout_s: float
    fast_lost_after_s: float
    weights_source_slow: tuple[float, ...]
    weights_source_fast: tuple[float, ...]
    match_score_min_slow: float
    match_score_min_fast: float
    source_confidence_slow: float
    source_confidence_fast: float
    geo_gate_base_radius_px: float
    geo_gate_velocity_k: float
    geo_gate_dt_ref: float
    continuity_bonus_max: float
    continuity_tau_s: float
    smooth_alpha: float
    dead_zone_min_px: float
    dead_zone_rel: float
    velocity_dead_zone: float
    dt_slow_max: float
    teleport_thresh: float
    vx_max: float
    vy_max: float
    vw_max: float
    vh_max: float
    dt_cap: float
    damping_rate: float
    min_mask_size: float
    hash_history_max: int
    hash_top_k: int
    a1_enforce: bool = False

    @classmethod
    def validate(cls, values: dict) -> list[str]:
        errors: list[str] = []
        integer_rules = {
            "screen_w": ("screen.width", 1), "screen_h": ("screen.height", 1),
            "max_masks": ("masks.max_masks", 1),
            "confirm_after": ("tracker.lifecycle.confirm_after", 1),
            "fast_tentative_min_matches": ("tracker.lifecycle.fast_tentative_min_matches", 1),
            "fast_tentative_max_misses": ("tracker.lifecycle.fast_tentative_max_misses", 1),
            "hash_history_max": ("masks.hash_history_max", 1),
            "hash_top_k": ("masks.hash_top_k", 1),
        }
        for field, (path, minimum) in integer_rules.items():
            if field in values and (type(values[field]) is not int or values[field] < minimum):
                errors.append(f"{path}: doit être un int >= {minimum}, reçu {values[field]!r}")
        paths = {
            "lost_after_s":"tracker.lifecycle.lost_after_s", "max_slow_age_s":"tracker.lifecycle.max_slow_age_s",
            "expire_after_lost_s":"tracker.lifecycle.expire_after_lost_s", "fast_max_drift_s":"masks.fast_max_drift_s",
            "fast_lost_after_s":"masks.fast_lost_after_s", "fast_suspect_timeout_s":"tracker.lifecycle.fast_suspect_timeout_s", "dt_cap":"masks.motion.dt_cap",
            "dt_slow_max":"masks.motion.dt_slow_max", "continuity_tau_s":"masks.associator.continuity_tau_s",
        }
        for field, path in paths.items():
            v=values.get(field)
            if field in values and (isinstance(v,bool) or not isinstance(v,(int,float)) or not math.isfinite(v) or v <= 0):
                errors.append(f"{path}: doit être un nombre fini > 0, reçu {v!r}")
        numeric_fields = ["match_score_min_slow","match_score_min_fast","source_confidence_slow","source_confidence_fast",
            "geo_gate_base_radius_px","geo_gate_velocity_k","geo_gate_dt_ref","continuity_bonus_max","smooth_alpha",
            "dead_zone_min_px","dead_zone_rel","velocity_dead_zone","teleport_thresh","vx_max","vy_max","vw_max","vh_max","damping_rate","min_mask_size"]
        numeric_paths={
            "match_score_min_slow":"masks.associator.match_score_min_slow","match_score_min_fast":"masks.associator.match_score_min_fast",
            "source_confidence_slow":"masks.associator.source_confidence_slow","source_confidence_fast":"masks.associator.source_confidence_fast",
            "geo_gate_base_radius_px":"masks.associator.geo_gate_base_radius_px","geo_gate_velocity_k":"masks.associator.geo_gate_velocity_k",
            "geo_gate_dt_ref":"masks.associator.geo_gate_dt_ref","continuity_bonus_max":"masks.associator.continuity_bonus_max",
            "smooth_alpha":"masks.motion.smooth_alpha","dead_zone_min_px":"masks.motion.dead_zone_min_px","dead_zone_rel":"masks.motion.dead_zone_rel",
            "velocity_dead_zone":"masks.motion.velocity_dead_zone","teleport_thresh":"masks.motion.teleport_thresh",
            "vx_max":"masks.motion.vx_max","vy_max":"masks.motion.vy_max","vw_max":"masks.motion.vw_max","vh_max":"masks.motion.vh_max",
            "damping_rate":"masks.motion.damping_rate","min_mask_size":"masks.motion.min_mask_size"}
        for field in numeric_fields:
            v=values.get(field)
            if field in values and (isinstance(v,bool) or not isinstance(v,(int,float)) or not math.isfinite(v)):
                errors.append(f"{numeric_paths[field]}: doit être un nombre fini, reçu {v!r}")
        for field in ("weights_source_slow","weights_source_fast"):
            if field in values:
                w=values[field]; path="masks.associator."+field
                if not isinstance(w,tuple) or len(w)!=2 or any(isinstance(x,bool) or not isinstance(x,(int,float)) or not math.isfinite(x) for x in w):
                    errors.append(f"{path}: doit être un tuple de deux nombres finis, reçu {w!r}")
                elif abs(sum(w)-1.0)>1e-6:
                    errors.append(f"{path}: les poids doivent sommer à 1.0, reçu {w!r}")
        if all(k in values and isinstance(values[k],(int,float)) and not isinstance(values[k],bool) for k in ("fast_suspect_timeout_s","lost_after_s")) and not values["fast_suspect_timeout_s"] < values["lost_after_s"]:
            errors.append("tracker.lifecycle.fast_suspect_timeout_s: doit être < tracker.lifecycle.lost_after_s")
        if all(k in values and isinstance(values[k],(int,float)) and not isinstance(values[k],bool) for k in ("fast_lost_after_s","fast_max_drift_s")) and not values["fast_lost_after_s"] > values["fast_max_drift_s"]:
            errors.append("masks.fast_lost_after_s: doit être strictement > masks.fast_max_drift_s (C1)")
        if all(k in values and isinstance(values[k],(int,float)) and not isinstance(values[k],bool) for k in ("max_slow_age_s","lost_after_s")) and not values["max_slow_age_s"] < values["lost_after_s"]:
            errors.append("tracker.lifecycle.max_slow_age_s: doit être < tracker.lifecycle.lost_after_s (C3)")
        if all(k in values and isinstance(values[k],(int,float)) and not isinstance(values[k],bool) for k in ("lost_after_s","fast_max_drift_s","fast_lost_after_s")) and values["lost_after_s"] > values["fast_max_drift_s"]+values["fast_lost_after_s"]:
            errors.append("tracker.lifecycle.lost_after_s: doit être <= masks.fast_max_drift_s + masks.fast_lost_after_s (C6)")
        if "continuity_bonus_max" in values and isinstance(values["continuity_bonus_max"],(int,float)) and not isinstance(values["continuity_bonus_max"],bool) and values["continuity_bonus_max"] < 0:
            errors.append("masks.associator.continuity_bonus_max: doit être >= 0")
        return errors

    def __post_init__(self) -> None:
        errors=self.validate({f.name:getattr(self,f.name) for f in fields(self)})
        if errors:
            raise ValueError("\n".join(errors))


@dataclass(frozen=True, slots=True)
class MatchScore:
    """
    Résultat d'évaluation d'une paire (mask, detection) par l'associator.
    Contrat :
        - iou, hash, total ∈ [0.0, 1.0]
        - total = w_iou * iou + w_hash * hash (poids selon detection.source)
        - gated=True ⇒ paire rejetée par gating géométrique (total non significatif)
        - reason : étiquette courte de décision ("ok", "iou_only", "geo_gate", ...)
    Construction : utiliser les factories `gated_score()`, `iou_only()`, `composite()` plutôt que le constructeur direct.
    """
    iou:    float
    hash:   float
    total:  float
    gated:  bool
    reason: str
    continuity: float = 0.0

    @classmethod
    def gated_score(cls) -> "MatchScore":
        """Paire rejetée par le gate géométrique. Retourne un singleton partagé."""
        return _GATED_SCORE

    @classmethod
    def iou_only(cls, iou: float, continuity: float = 0.0, bonus_max: float = 0.0) -> "MatchScore":
        """Score basé uniquement sur l'IoU (pas d'historique hash exploitable)."""
        total = min(1.0, iou * (1.0 + bonus_max * continuity))
        return cls(iou=iou, hash=0.0, total=total, gated=False,reason="iou_only", continuity=continuity)

    @classmethod
    def composite(cls, iou: float, hsim: float, w_iou: float, w_hash: float,continuity: float = 0.0, bonus_max: float = 0.0) -> "MatchScore":
        """Score pondéré IoU + hash perceptuel."""
        raw = w_iou * iou + w_hash * hsim
        total = min(1.0, raw * (1.0 + bonus_max * continuity))
        return cls(iou=iou, hash=hsim, total=total, gated=False, reason="ok", continuity=continuity)

# Singleton pour le cas gated (immuable grâce à frozen=True, safe à partager)
_GATED_SCORE = MatchScore(iou=0.0, hash=0.0, total=0.0, gated=True,reason="geo_gate", continuity=0.0)

@dataclass
class Detection:
    rect: tuple
    source_frame_id: int
    phash: Optional[int] = None
    source: str = "slow"
    confidence: float = 1.0
    template: Optional[np.ndarray] = None
    scores: dict = field(default_factory=dict)
    signature: Optional[dict] = None