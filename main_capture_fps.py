# main_capture_fps.py
"""Mesure directe des FPS délivrés par les sources de capture en scène mouvante."""
import argparse
import hashlib
import logging
import math
import statistics
import time

from config import cfg
from config.config import ConfigError, build_runtime_config
from capture.base import GrabResult, GrabStatus

log = logging.getLogger("main_capture_fps")

_SOURCE_MODULES = {
    "wgc": ("capture.wgc_source", "WgcSource"),
    "dxcam": ("capture.dxcam_source", "DXCamSource"),
    "mss": ("capture.mss_source", "MSSSource"),
}
_SOURCE_ORDER = ("wgc", "dxcam", "mss")


def setup_logging():
    level_str = cfg.get("debug.log_level", "WARNING")
    level = getattr(logging, level_str.upper(), logging.WARNING)
    logging.basicConfig(level=level, format="%(name)s | %(levelname)s | %(message)s")


def _parse_cli_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Mesure les FPS réels des sources pendant une scène en mouvement"
    )
    parser.add_argument(
        "--duration", type=float, default=30.0,
        help="durée mesurée par source, hors warmup (défaut : 30 s)",
    )
    parser.add_argument(
        "--warmup", type=float, default=2.0,
        help="durée de warmup exclue des mesures (défaut : 2 s)",
    )
    parser.add_argument(
        "--sources", nargs="+", choices=_SOURCE_ORDER,
        help="sources à tester dans l'ordre indiqué (défaut : wgc dxcam mss)",
    )
    args = parser.parse_args(argv)
    if not math.isfinite(args.duration) or args.duration <= 0:
        parser.error("--duration doit être strictement positif et fini")
    if not math.isfinite(args.warmup) or args.warmup < 0:
        parser.error("--warmup doit être positif ou nul et fini")
    return args


def _load_capture_config():
    try:
        runtime = build_runtime_config(cfg.flat)
    except ConfigError as exc:
        log.error("Configuration invalide: %s", exc)
        raise SystemExit(1) from exc
    return runtime.capture


def _load_source(source_name, capture_config):
    module_name, class_name = _SOURCE_MODULES[source_name]
    module = __import__(module_name, fromlist=[class_name])
    source_class = getattr(module, class_name)
    return source_class(config=capture_config)


def _sample_hash(frame):
    """Même hash par sous-échantillonnage que main_capture_check.py."""
    height, width = frame.shape[:2]
    row_step = max(1, height // 64)
    col_step = max(1, width // 64)
    sample = frame[::row_step, ::col_step]
    return hashlib.blake2b(sample.tobytes(), digest_size=8).digest()


def _percentile(values, percentile):
    ordered = sorted(values)
    if not ordered:
        return None
    index = (len(ordered) - 1) * percentile / 100.0
    lower = int(index)
    upper = min(lower + 1, len(ordered) - 1)
    fraction = index - lower
    return ordered[lower] * (1.0 - fraction) + ordered[upper] * fraction


def _measure_phase(source, source_name, duration):
    """Mesure un seul passage ; toutes les statistiques sont locales à cette source."""
    stats = {
        "source": source_name,
        "calls": 0,
        "ok": 0,
        "unique": 0,
        "repeats": 0,
        "no_new": 0,
        "errors": 0,
        "unique_gaps_ms": [],
        "window_fps": [],
        "mean_grab_ms": None,
        "elapsed_s": 0.0,
    }
    previous_hash = None
    previous_unique_ts = None
    unique_offsets = []
    grab_costs_ms = []
    start = time.monotonic()
    deadline = start + duration

    # Boucle serrée : pas de sleep, y compris sur NO_NEW_FRAME ou ERROR.
    while time.monotonic() < deadline:
        before_grab = time.perf_counter()
        try:
            result = source.grab()
        except Exception:
            grab_costs_ms.append((time.perf_counter() - before_grab) * 1000.0)
            stats["calls"] += 1
            stats["errors"] += 1
            continue
        grab_costs_ms.append((time.perf_counter() - before_grab) * 1000.0)
        stats["calls"] += 1

        if result.status is GrabStatus.NO_NEW_FRAME:
            stats["no_new"] += 1
            continue
        if result.status is not GrabStatus.OK:
            # ERROR, CLOSED, et tout statut autre que OK sont comptés comme erreurs.
            stats["errors"] += 1
            continue

        if result.frame is None or result.frame_ts is None:
            stats["errors"] += 1
            continue
        stats["ok"] += 1
        try:
            digest = _sample_hash(result.frame)
            frame_ts = float(result.frame_ts)
            if not math.isfinite(frame_ts):
                raise ValueError("frame_ts non fini")
        except Exception:
            stats["errors"] += 1
            continue

        observed_at = time.monotonic()
        if digest == previous_hash:
            stats["repeats"] += 1
            continue

        stats["unique"] += 1
        unique_offsets.append(max(0.0, observed_at - start))
        if previous_unique_ts is not None:
            stats["unique_gaps_ms"].append((frame_ts - previous_unique_ts) * 1000.0)
        previous_hash = digest
        previous_unique_ts = frame_ts

    end = time.monotonic()
    elapsed = max(end - start, 1e-12)
    stats["elapsed_s"] = elapsed
    stats["calls_s"] = stats["calls"] / elapsed
    stats["ok_s"] = stats["ok"] / elapsed
    stats["unique_s"] = stats["unique"] / elapsed
    stats["mean_grab_ms"] = statistics.fmean(grab_costs_ms) if grab_costs_ms else None

    # Ne retenir que les fenêtres complètes d'une seconde, pour comparer des
    # fenêtres de durée égale (un éventuel reliquat final n'est pas normalisé).
    complete_windows = int(elapsed)
    if complete_windows:
        counts = [0] * complete_windows
        for offset in unique_offsets:
            index = int(offset)
            if 0 <= index < complete_windows:
                counts[index] += 1
        stats["window_fps"] = counts
    return stats


def _fmt(value):
    return "—" if value is None else f"{value:.1f}"


def _print_table(rows):
    headers = (
        "source", "grab/s", "OK/s", "unique/s", "répét.", "NO_NEW_FRAME",
        "erreurs", "écarts frame_ts uniques min/med/p95/max ms",
        "FPS fenêtres 1 s min/méd/max", "grab moyen ms",
    )
    rendered = []
    for row in rows:
        if "skip" in row:
            rendered.append([row["source"], "ÉCHEC", row["skip"]] + ["—"] * (len(headers) - 3))
            continue
        gaps = row["unique_gaps_ms"]
        gap_summary = "/".join(_fmt(value) for value in (
            min(gaps) if gaps else None,
            statistics.median(gaps) if gaps else None,
            _percentile(gaps, 95),
            max(gaps) if gaps else None,
        ))
        windows = row["window_fps"]
        window_summary = "/".join(_fmt(value) for value in (
            min(windows) if windows else None,
            statistics.median(windows) if windows else None,
            max(windows) if windows else None,
        ))
        rendered.append([
            row["source"], _fmt(row["calls_s"]), _fmt(row["ok_s"]),
            _fmt(row["unique_s"]), str(row["repeats"]), str(row["no_new"]),
            str(row["errors"]), gap_summary, window_summary,
            _fmt(row["mean_grab_ms"]),
        ])
    widths = [max(len(headers[i]), *(len(item[i]) for item in rendered)) for i in range(len(headers))]
    print(" | ".join(headers[i].ljust(widths[i]) for i in range(len(headers))))
    print("-+-".join("-" * width for width in widths))
    for row in rendered:
        print(" | ".join(row[i].ljust(widths[i]) for i in range(len(headers))))


def _run(argv=None):
    setup_logging()
    args = _parse_cli_args(argv)
    capture_config = _load_capture_config()
    selected_sources = args.sources if args.sources else _SOURCE_ORDER
    rows = []

    for source_name in selected_sources:
        input(
            f"\n{source_name} — démarrez/maintenez Rocket League en jeu, "
            "scène en mouvement, puis appuyez sur Entrée."
        )
        source = None
        try:
            try:
                source = _load_source(source_name, capture_config)
                source.start(target_fps=capture_config.capture_fps)
            except Exception as exc:
                rows.append({
                    "source": source_name,
                    "skip": f"indisponible : {type(exc).__name__}: {exc}",
                })
                continue

            warmup_deadline = time.monotonic() + args.warmup
            while time.monotonic() < warmup_deadline:
                try:
                    source.grab()
                except Exception:
                    # Le warmup est exclu des statistiques et n'interrompt pas le test.
                    pass
            rows.append(_measure_phase(source, source_name, args.duration))
        finally:
            if source is not None:
                try:
                    source.stop()
                except Exception as exc:
                    log.warning("[%s] stop() a échoué : %s", source_name, exc)

    _print_table(rows)
    candidates = [row for row in rows if row.get("window_fps")]
    if candidates:
        best = max(candidates, key=lambda row: statistics.median(row["window_fps"]))
        median_fps = statistics.median(best["window_fps"])
        spread = max(best["window_fps"]) - min(best["window_fps"])
        print(
            f"Source de référence suggérée : {best['source']} — "
            f"médiane {median_fps:.1f} FPS par fenêtre, "
            f"écart de stabilité min–max {spread:.1f} FPS."
        )
    else:
        print("Source de référence suggérée : indéterminée (aucune fenêtre complète mesurée).")


if __name__ == "__main__":
    _run()
