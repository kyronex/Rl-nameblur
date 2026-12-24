# config/config.py
import yaml
import copy
import threading
import time
import logging
from pathlib import Path

logger = logging.getLogger(__name__)

CONFIG_PATH = Path(__file__).parent / "config.yaml"

# Clés annotées [FROID] dans config.yaml : elles ne sont jamais publiées à chaud.
_RESTART_REQUIRED_KEYS = {
    "screen.width", "screen.height", "screen.capture_fps", "screen.vcam_fps",
    "capture.capture_gap_s", "capture.max_consecutive_errors",
    "capture.source_priority", "capture.probe_timeout_s", "capture.probe_min_frames",
    "capture.cv2.device_name", "capture.mss.monitor_index",
    "capture.wgc.target", "capture.wgc.monitor_index", "capture.wgc.window_name",
    "detect.fast.enabled", "tracker.bank.path", "tracker.bank.push_every",
    "debug.log_level", "debug.bench.enabled", "debug.bench.history_window_s",
    "debug.bench.writer.enabled", "debug.bench.writer.queue_maxsize",
    "debug.bench.writer.shutdown_timeout_s", "debug.bench.writer.max_chars",
    "debug.bench.writer.session_id_format", "debug.bench.agg.enabled",
    "debug.bench.agg.path", "debug.bench.agg.interval_s", "debug.bench.frame.enabled",
    "debug.bench.frame.path", "debug.bench.fast.enabled", "debug.bench.fast.path",
    "debug.bench.fast.interval_s", "debug.bench.events.enabled", "debug.bench.events.path",
    "debug.bench.detections.enabled", "debug.bench.detections.path",
    "debug.bench.frame_dumper.enabled", "debug.bench.frame_dumper.path",
    "debug.bench.frame_dumper.jpeg_quality", "debug.bench.frame_dumper.tail_frames",
    "debug.bench.frame_dumper.ring_size", "debug.bench.frame_dumper.queue_maxsize",
    "debug.bench.compare.buckets.cold_target_s", "debug.bench.compare.buckets.hot_duration_s",
    "debug.bench.compare.buckets.max_cold_drift_s", "debug.bench.compare.buckets.boundary_guard_s",
    "debug.bench.compare.buckets.min_gap_s", "debug.bench.compare.buckets.epsilon_s",
    "debug.bench.compare.shape.skewness_min_samples", "debug.bench.compare.shape.kurtosis_min_samples",
    "debug.bench.compare.anomalies.spike_min_samples", "debug.bench.compare.anomalies.spike_mad_factor",
    "debug.bench.compare.anomalies.drift_min_samples",
    "debug.bench.compare.frame_budget.enabled", "debug.bench.compare.frame_budget.min_presence_rate",
    "debug.bench.compare.frame_budget.unaccounted_warn_pct",
    "debug.bench.compare.correlations.enabled", "debug.bench.compare.correlations.min_abs_rho",
    "debug.bench.compare.correlations.max_pairs_per_bucket",
    "debug.bench.compare.correlations.probe_aggregation",
    "debug.bench.compare.correlations.blacklist_patterns",
    "debug.bench.compare.correlations.blacklist_exact",
    "debug.bench.compare.correlations.strength.moderate",
    "debug.bench.compare.correlations.strength.strong",
    "debug.bench.compare.correlations.strength.very_strong",
}

_TUPLE_KEYS = {
    "masks.associator.weights_source_slow",
    "masks.associator.weights_source_fast",
}
def _load_yaml(path: Path) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)

def _flatten(d: dict, prefix: str = "") -> dict:
    """{'screen': {'width': 1920}} → {'screen.width': 1920}"""
    out = {}
    for k, v in d.items():
        key = f"{prefix}.{k}" if prefix else k
        if isinstance(v, dict):
            out.update(_flatten(v, key))
        else:
            out[key] = v
    return out

def _normalize_tuples(flat: dict) -> dict:
    """Convertit en tuple les clés listées dans _TUPLE_KEYS."""
    for k in _TUPLE_KEYS:
        if k in flat and isinstance(flat[k], list):
            flat[k] = tuple(flat[k])
    return flat

def _diff(old: dict, new: dict) -> set:
    keys = set(old) | set(new)
    return {k for k in keys if old.get(k) != new.get(k)}


def _set_path(data: dict, path: str, value, *, remove: bool = False):
    """Modifie un chemin pointé dans une copie de l'arbre YAML."""
    parts = path.split(".")
    node = data
    for part in parts[:-1]:
        child = node.get(part)
        if not isinstance(child, dict):
            if remove:
                return
            child = {}
            node[part] = child
        node = child
    if remove:
        node.pop(parts[-1], None)
    else:
        node[parts[-1]] = value


def _get_path(data: dict, path: str):
    node = data
    for part in path.split("."):
        if not isinstance(node, dict) or part not in node:
            return False, None
        node = node[part]
    return True, node

class Config:
    _instance = None
    _lock = threading.Lock()

    def __new__(cls):
        if cls._instance is None:
            with cls._lock:
                if cls._instance is None:
                    cls._instance = super().__new__(cls)
                    cls._instance._initialized = False
        return cls._instance

    def __init__(self):
        if self._initialized:
            return
        self._initialized = True
        self._data: dict = {}
        self._flat: dict = {}
        # État YAML observé (inclut les valeurs froides) séparé de l'état actif.
        self._observed_data: dict = {}
        self._observed_flat: dict = {}
        self._file_mtime: float = 0.0
        self._reload_lock = threading.Lock()
        self._watcher_thread: threading.Thread | None = None
        self._stop_event = threading.Event()
        self._version: int = 0

        # Chargement initial — fatal si raté
        try:
            raw = _load_yaml(CONFIG_PATH)
            self._observed_data = raw
            self._observed_flat = _normalize_tuples(_flatten(raw))
            self._data = raw
            self._flat = self._observed_flat.copy()
            self._file_mtime = CONFIG_PATH.stat().st_mtime
            logger.info(f"[Config] Chargé : {CONFIG_PATH}")
        except Exception as e:
            logger.critical(f"[Config] Impossible de charger {CONFIG_PATH} : {e}")
            raise SystemExit(1)

    # ── Accès ──────────────────────────────────────────────────────────────

    @property
    def flat(self) -> dict:
        """Copie aplatie de la configuration active."""
        with self._reload_lock:
            return dict(self._flat)


    def get(self, key: str, default=None):
        """cfg.get('screen.width') → 1920"""
        with self._reload_lock:
            return self._flat.get(key, default)

    def section(self, name: str) -> dict:
        with self._reload_lock:
            return dict(self._data.get(name, {}))

    @property
    def version(self) -> int:
        """
        Compteur incrémenté à chaque hot-reload réussi.
        Permet aux consommateurs de détecter un changement de config
        en O(1) sans comparer les dicts.
        """
        with self._reload_lock:
            return self._version

    # ── Hot-reload ─────────────────────────────────────────────────────────

    def start_watcher(self, interval: float = 1.0):
        self._stop_event.clear()
        self._watcher_thread = threading.Thread(
            target=self._watch_loop,
            args=(interval,),
            daemon=True,
            name="ConfigWatcher",
        )
        self._watcher_thread.start()
        logger.info("[Config] Watcher démarré")

    def stop_watcher(self):
        self._stop_event.set()

    def _watch_loop(self, interval: float):
        while not self._stop_event.is_set():
            time.sleep(interval)
            try:
                mtime = CONFIG_PATH.stat().st_mtime
                if mtime <= self._file_mtime:
                    continue

                raw = _load_yaml(CONFIG_PATH)
                new_flat = _normalize_tuples(_flatten(raw))
                with self._reload_lock:
                    changed = _diff(self._observed_flat, new_flat)
                    cold_changed = changed & _RESTART_REQUIRED_KEYS
                    hot_changed = changed - _RESTART_REQUIRED_KEYS

                    # Toujours mémoriser un YAML valide observé : une modification
                    # froide seule ne doit pas déclencher une alerte à chaque tour.
                    self._observed_data = raw
                    self._observed_flat = new_flat.copy()
                    self._file_mtime = mtime

                    if hot_changed:
                        active_data = raw.copy()
                        # Restaurer dans l'arbre YAML les valeurs froides réellement
                        # actives, même lors d'un changement chaud+froid simultané.
                        active_data = copy.deepcopy(active_data)
                        for key in _RESTART_REQUIRED_KEYS:
                            present, value = _get_path(self._data, key)
                            if present:
                                _set_path(active_data, key, copy.deepcopy(value))
                            else:
                                _set_path(active_data, key, None, remove=True)
                        active_flat = _normalize_tuples(_flatten(active_data))
                        self._data = active_data
                        self._flat = active_flat
                        self._version += 1

                if cold_changed:
                    logger.warning(
                        "[Config] Clés froides modifiées (valeurs actives conservées; "
                        "redémarrage requis) : %s", sorted(cold_changed)
                    )
                if hot_changed:
                    logger.info("[Config] Rechargé — clés chaudes modifiées : %s", sorted(hot_changed))

            except Exception as e:
                logger.error(
                    f"[Config] Erreur reload ({e}) — "
                    f"ancienne config conservée"
                )

cfg = Config()


class ConfigError(ValueError):
    """Violations de configuration runtime agrégées."""


_REQUIRED = object()
# Champ runtime -> chemin YAML -> défaut. L'absence de défaut rend la clé obligatoire.
_RUNTIME_FIELDS = {
    # capture (les dimensions sont partagées avec TrackerConfig)
    "screen_w": ("screen.width", _REQUIRED),
    "screen_h": ("screen.height", _REQUIRED),
    "capture_fps": ("screen.capture_fps", _REQUIRED),
    "capture_gap_s": ("capture.capture_gap_s", _REQUIRED),
    "max_consecutive_errors": ("capture.max_consecutive_errors", 30),
    "source_priority": ("capture.source_priority", ("wgc", "dxcam", "cv2", "mss")),
    "probe_timeout_s": ("capture.probe_timeout_s", 0.5),
    "probe_min_frames": ("capture.probe_min_frames", 1),
    "cv2_device_name": ("capture.cv2.device_name", "OBS"),
    "mss_monitor_index": ("capture.mss.monitor_index", 1),
    "wgc_target": ("capture.wgc.target", "monitor"),
    "wgc_monitor_index": ("capture.wgc.monitor_index", 1),
    "wgc_window_name": ("capture.wgc.window_name", "Player"),
    # tracker
    "max_masks": ("masks.max_masks", _REQUIRED),
    "lost_after_s": ("tracker.lifecycle.lost_after_s", _REQUIRED),
    "max_slow_age_s": ("tracker.lifecycle.max_slow_age_s", _REQUIRED),
    "expire_after_lost_s": ("tracker.lifecycle.expire_after_lost_s", _REQUIRED),
    "confirm_after": ("tracker.lifecycle.confirm_after", _REQUIRED),
    "fast_tentative_min_matches": ("tracker.lifecycle.fast_tentative_min_matches", _REQUIRED),
    "fast_tentative_max_misses": ("tracker.lifecycle.fast_tentative_max_misses", _REQUIRED),
    "fast_suspect_timeout_s": ("tracker.lifecycle.fast_suspect_timeout_s", _REQUIRED),
    "fast_max_drift_s": ("masks.fast_max_drift_s", _REQUIRED),
    "fast_lost_after_s": ("masks.fast_lost_after_s", _REQUIRED),
    "weights_source_slow": ("masks.associator.weights_source_slow", _REQUIRED),
    "weights_source_fast": ("masks.associator.weights_source_fast", _REQUIRED),
    "match_score_min_slow": ("masks.associator.match_score_min_slow", _REQUIRED),
    "match_score_min_fast": ("masks.associator.match_score_min_fast", _REQUIRED),
    "source_confidence_slow": ("masks.associator.source_confidence_slow", _REQUIRED),
    "source_confidence_fast": ("masks.associator.source_confidence_fast", _REQUIRED),
    "geo_gate_base_radius_px": ("masks.associator.geo_gate_base_radius_px", _REQUIRED),
    "geo_gate_velocity_k": ("masks.associator.geo_gate_velocity_k", _REQUIRED),
    "geo_gate_dt_ref": ("masks.associator.geo_gate_dt_ref", _REQUIRED),
    "continuity_bonus_max": ("masks.associator.continuity_bonus_max", _REQUIRED),
    "continuity_tau_s": ("masks.associator.continuity_tau_s", _REQUIRED),
    "smooth_alpha": ("masks.motion.smooth_alpha", _REQUIRED),
    "dead_zone_min_px": ("masks.motion.dead_zone_min_px", _REQUIRED),
    "dead_zone_rel": ("masks.motion.dead_zone_rel", _REQUIRED),
    "velocity_dead_zone": ("masks.motion.velocity_dead_zone", _REQUIRED),
    "dt_slow_max": ("masks.motion.dt_slow_max", _REQUIRED),
    "teleport_thresh": ("masks.motion.teleport_thresh", _REQUIRED),
    "vx_max": ("masks.motion.vx_max", _REQUIRED),
    "vy_max": ("masks.motion.vy_max", _REQUIRED),
    "vw_max": ("masks.motion.vw_max", _REQUIRED),
    "vh_max": ("masks.motion.vh_max", _REQUIRED),
    "dt_cap": ("masks.motion.dt_cap", _REQUIRED),
    "damping_rate": ("masks.motion.damping_rate", _REQUIRED),
    "min_mask_size": ("masks.motion.min_mask_size", _REQUIRED),
    "hash_history_max": ("masks.hash_history_max", _REQUIRED),
    "hash_top_k": ("masks.hash_top_k", _REQUIRED),
}
_CAPTURE_FIELDS = ("screen_w", "screen_h", "capture_fps", "capture_gap_s",
    "max_consecutive_errors", "source_priority", "probe_timeout_s", "probe_min_frames",
    "cv2_device_name", "mss_monitor_index", "wgc_target", "wgc_monitor_index", "wgc_window_name")
_TRACKER_FIELDS = tuple(k for k in _RUNTIME_FIELDS if k not in _CAPTURE_FIELDS)

from dataclasses import dataclass
from typing import TYPE_CHECKING
if TYPE_CHECKING:
    from capture.config import CaptureConfig
    from tracker.models import TrackerConfig

@dataclass(frozen=True)
class BenchConfig:
    enabled: bool
    max_events: int

@dataclass(frozen=True)
class RuntimeConfig:
    capture: "CaptureConfig"
    tracker: "TrackerConfig"
    bench: BenchConfig

def _map_fields(flat: dict, fields: tuple[str, ...]) -> tuple[dict, list[str]]:
    values, errors = {}, []
    for name in fields:
        path, default = _RUNTIME_FIELDS[name]
        if path in flat:
            values[name] = flat[path]
        elif default is not _REQUIRED:
            values[name] = default
        else:
            errors.append(f"{path}: clé obligatoire absente")
    return values, errors

def build_runtime_config(flat: dict) -> RuntimeConfig:
    """Mappe, valide et assemble les domaines capture, tracker et bench."""
    if "debug.bench.events.max_events" not in flat:
        raise ConfigError("Configuration invalide:\n- debug.bench.events.max_events: clé obligatoire absente")
    # Import local obligatoire : capture.__init__ importe CaptureConfig.
    from capture.config import CaptureConfig
    from tracker.models import TrackerConfig

    capture_values, errors = _map_fields(flat, _CAPTURE_FIELDS)
    tracker_values, tracker_map_errors = _map_fields(flat, _TRACKER_FIELDS)
    if "debug.bench.events.max_events" not in flat:
        errors.append("debug.bench.events.max_events: clé obligatoire absente")
    bench_enabled = flat.get("debug.bench.enabled", False)
    bench_max_events = flat.get("debug.bench.events.max_events")
    if not isinstance(bench_enabled, bool):
        errors.append("debug.bench.enabled: doit être booléen")
    if (bench_max_events is not None and
            (not isinstance(bench_max_events, int) or isinstance(bench_max_events, bool) or bench_max_events <= 0)):
        errors.append("debug.bench.events.max_events: doit être un entier strictement positif")
    # Dimensions partagées et champs locaux.
    tracker_values["screen_w"] = capture_values.get("screen_w")
    tracker_values["screen_h"] = capture_values.get("screen_h")
    errors.extend(tracker_map_errors)
    # Convertir les séquences mutables avant validation/construction.
    if isinstance(capture_values.get("source_priority"), list):
        capture_values["source_priority"] = tuple(capture_values["source_priority"])
    for key in ("weights_source_slow", "weights_source_fast"):
        if isinstance(tracker_values.get(key), list):
            tracker_values[key] = tuple(tracker_values[key])

    errors.extend(CaptureConfig.validate(capture_values))
    tracker_local_errors = TrackerConfig.validate(tracker_values)
    # C1 est aussi contrôlée par TrackerConfig en construction isolée; dans le builder,
    # son message est ordonné avec les règles post-agrégation demandées.
    errors.extend(e for e in tracker_local_errors if "(C1)" not in e)

    # Règles post-agrégation après validations locales; chaque règle applicable est collectée.
    def numeric(*items):
        return all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in items)
    age, gap, dt = (tracker_values.get("max_slow_age_s"), capture_values.get("capture_gap_s"), tracker_values.get("dt_cap"))
    drift, fast_lost = tracker_values.get("fast_max_drift_s"), tracker_values.get("fast_lost_after_s")
    if numeric(fast_lost, drift) and not fast_lost > drift:
        errors.append("masks.fast_lost_after_s: doit être strictement > masks.fast_max_drift_s (C1)")
    if numeric(age, gap) and not age > gap:
        errors.append("tracker.lifecycle.max_slow_age_s: doit être > capture.capture_gap_s (C2)")
    if numeric(dt, gap) and dt < gap:
        errors.append("masks.motion.dt_cap: doit être >= capture.capture_gap_s")
    if errors:
        raise ConfigError("Configuration invalide:\n- " + "\n- ".join(errors))
    return RuntimeConfig(CaptureConfig(**capture_values), TrackerConfig(**tracker_values),
                         BenchConfig(bool(bench_enabled), int(bench_max_events)))
