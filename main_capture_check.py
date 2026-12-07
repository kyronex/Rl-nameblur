# main_capture_check.py
"""Test direct des sources de capture en phases mouvement / immobilité."""
import argparse
import hashlib
import logging
import math
import statistics
import time

from config import cfg
from config.config import ConfigError, build_runtime_config
from capture.base import GrabStatus

log = logging.getLogger("main_capture_check")

_SOURCE_MODULES = {
    "cv2": ("capture.cv2_source", "Cv2Source"),
    "dxcam": ("capture.dxcam_source", "DXCamSource"),
    "mss": ("capture.mss_source", "MSSSource"),
    "wgc": ("capture.wgc_source", "WgcSource"),
}
_SOURCE_ORDER = ("cv2", "dxcam", "mss", "wgc")


def setup_logging():
    level_str = cfg.get("debug.log_level", "WARNING")
    level = getattr(logging, level_str.upper(), logging.WARNING)
    logging.basicConfig(level=level, format="%(name)s | %(levelname)s | %(message)s")


def _parse_cli_args(argv=None):
    parser = argparse.ArgumentParser(description="Vérification directe des sources de capture")
    parser.add_argument("--duration", type=float, default=10.0,
                        help="durée en secondes de chaque phase (défaut : 10)")
    parser.add_argument("--sources", nargs="+", choices=_SOURCE_ORDER,
                        help="sources à tester (défaut : cv2 dxcam mss wgc)")
    args = parser.parse_args(argv)
    if not math.isfinite(args.duration) or args.duration <= 0:
        parser.error("--duration doit être strictement positif et fini")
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


def _measure_phase(source, source_name, phase, duration, capture_config):
    stats = {
        "source": source_name, "phase": phase, "frames": 0, "repeats": 0,
        "gaps_ms": [], "backwards": 0, "shape_mismatch": 0,
        "dtype_mismatch": 0, "resolution_mismatch": 0,
        "calls": 0, "no_new": 0, "errors": 0,
    }
    previous_hash = None
    previous_hash_ts = None
    previous_frame_ts = None
    deadline = time.monotonic() + duration
    while time.monotonic() < deadline:
        try:
            stats["calls"] += 1
            result = source.grab()
            if result.status is GrabStatus.NO_NEW_FRAME:
                stats["no_new"] += 1
                time.sleep(min(capture_config.capture_gap_s, max(0.0, deadline - time.monotonic())))
                continue
            if result.status is not GrabStatus.OK:
                stats["errors"] += 1
                time.sleep(min(capture_config.capture_gap_s, max(0.0, deadline - time.monotonic())))
                continue
            frame = result.frame
            frame_ts = result.frame_ts
            if frame is None or frame_ts is None:
                stats["errors"] += 1
                continue
            stats["frames"] += 1
            shape = tuple(frame.shape)
            expected_shape = (capture_config.screen_h, capture_config.screen_w, 3)
            if shape != expected_shape:
                stats["shape_mismatch"] += 1
            if len(shape) >= 2 and (shape[0], shape[1]) != (capture_config.screen_h, capture_config.screen_w):
                stats["resolution_mismatch"] += 1
            if str(frame.dtype) != "uint8":
                stats["dtype_mismatch"] += 1
            if previous_frame_ts is not None:
                gap_ms = (frame_ts - previous_frame_ts) * 1000.0
                stats["gaps_ms"].append(gap_ms)
                if gap_ms < 0:
                    stats["backwards"] += 1
            previous_frame_ts = frame_ts
            digest = _sample_hash(frame)
            if digest == previous_hash and frame_ts != previous_hash_ts:
                stats["repeats"] += 1
            previous_hash, previous_hash_ts = digest, frame_ts
        except Exception:
            stats["errors"] += 1
            time.sleep(min(capture_config.capture_gap_s, max(0.0, deadline - time.monotonic())))
    return stats


def _fmt(value):
    return "—" if value is None else f"{value:.1f}"


def _print_table(rows):
    headers = ("source", "phase", "frames", "repet.", "gap min/med/p95/max ms",
               "reculs", "shape", "dtype", "résol.", "NO_NEW_FRAME", "erreurs")
    rendered = []
    for row in rows:
        if "skip" in row:
            rendered.append([row["source"], "SKIP", "—", "—", row["skip"], "—", "—", "—", "—", "—", "—"])
            continue
        gaps = row["gaps_ms"]
        gap_summary = "/".join(_fmt(v) for v in (
            min(gaps) if gaps else None,
            statistics.median(gaps) if gaps else None,
            _percentile(gaps, 95),
            max(gaps) if gaps else None,
        ))
        no_new_ratio = f"{row['no_new']}/{row['calls']} ({100.0 * row['no_new'] / row['calls']:.1f}%)" if row["calls"] else "0/0 (—)"
        rendered.append([row["source"], row["phase"], str(row["frames"]), str(row["repeats"]),
                         gap_summary, str(row["backwards"]), str(row["shape_mismatch"]),
                         str(row["dtype_mismatch"]), str(row["resolution_mismatch"]),
                         no_new_ratio, str(row["errors"])])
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
        source = None
        try:
            try:
                source = _load_source(source_name, capture_config)
                source.start(target_fps=capture_config.capture_fps)
            except Exception as exc:
                rows.append({"source": source_name, "skip": f"indisponible : {type(exc).__name__}: {exc}"})
                continue
            for phase in ("mouvement", "immobile"):
                input(f"\n{source_name} — préparez la scène « {phase} », puis appuyez sur Entrée.")
                rows.append(_measure_phase(source, source_name, phase, args.duration, capture_config))
        finally:
            if source is not None:
                try:
                    source.stop()
                except Exception as exc:
                    log.warning("[%s] stop() a échoué : %s", source_name, exc)
    _print_table(rows)


if __name__ == "__main__":
    _run()
