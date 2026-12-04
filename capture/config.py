# capture/config.py
"""
Configuration figée pour le sous-système de capture.

Snapshot immuable instancié au démarrage (ou injecté pour test).
Pas de hot-reload : toutes les clés capture.* sont consommées une seule fois au bootstrap (résolution de la source).
Modifier ces clés à chaud n'a aucun sens fonctionnel — relance requise.

Périmètre : CaptureConfig agrège **toutes** les valeurs dont les sources et le selector ont besoin.
Pattern cohérent avec TrackerConfig (tracker/models.py).
"""
from __future__ import annotations

from dataclasses import dataclass, fields
from typing import Optional
from capture.sources import ALLOWED_SOURCES


@dataclass(frozen=True)
class CaptureConfig:
    """Snapshot immuable des paramètres capture.*."""
    screen_w: int
    screen_h: int
    capture_fps: int
    capture_gap_s: float
    max_consecutive_errors: int
    source_priority: tuple[str, ...]
    probe_timeout_s: float
    probe_min_frames: int
    cv2_device_name: str
    mss_monitor_index: int
    wgc_target: str
    wgc_monitor_index: int
    wgc_window_name: Optional[str]

    @classmethod
    def validate(cls, values: dict) -> list[str]:
        errors: list[str] = []
        int_rules = {
            "screen_w": ("screen.width", 1), "screen_h": ("screen.height", 1),
            "capture_fps": ("screen.capture_fps", 1),
            "max_consecutive_errors": ("capture.max_consecutive_errors", 1),
            "probe_min_frames": ("capture.probe_min_frames", 1),
            "mss_monitor_index": ("capture.mss.monitor_index", 1),
            "wgc_monitor_index": ("capture.wgc.monitor_index", 0),
        }
        for field, (path, minimum) in int_rules.items():
            if field in values and (type(values[field]) is not int or values[field] < minimum):
                errors.append(f"{path}: doit être un int >= {minimum}, reçu {values[field]!r}")
        for field, path in (("capture_gap_s", "capture.capture_gap_s"), ("probe_timeout_s", "capture.probe_timeout_s")):
            value = values.get(field)
            if field in values and (isinstance(value, bool) or not isinstance(value, (int, float)) or value <= 0):
                errors.append(f"{path}: doit être un nombre > 0, reçu {value!r}")
        seq = values.get("source_priority")
        if "source_priority" in values:
            if not isinstance(seq, tuple) or not seq or any(not isinstance(x, str) or x not in ALLOWED_SOURCES for x in seq):
                errors.append(f"capture.source_priority: doit être un tuple non vide de sources autorisées, reçu {seq!r}")
        if "cv2_device_name" in values and (not isinstance(values["cv2_device_name"], str) or not values["cv2_device_name"]):
            errors.append(f"capture.cv2.device_name: doit être une chaîne non vide, reçu {values['cv2_device_name']!r}")
        if "wgc_target" in values and values["wgc_target"] not in {"monitor", "window"}:
            errors.append(f"capture.wgc.target: doit être 'monitor' ou 'window', reçu {values['wgc_target']!r}")
        name = values.get("wgc_window_name")
        if "wgc_window_name" in values and name is not None and not isinstance(name, str):
            errors.append(f"capture.wgc.window_name: doit être une chaîne ou null, reçu {name!r}")
        if values.get("wgc_target") == "window" and (not isinstance(name, str) or not name):
            errors.append("capture.wgc.window_name: obligatoire et non vide si capture.wgc.target='window'")
        return errors

    def __post_init__(self) -> None:
        errors = self.validate({f.name: getattr(self, f.name) for f in fields(self)})
        if errors:
            raise ValueError("\n".join(errors))


