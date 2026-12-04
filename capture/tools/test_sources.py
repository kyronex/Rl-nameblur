# capture/tools/test_sources.py
#python -m capture.tools.test_sources --source dxcam --scenario image

"""Mesure mono-session, sans threads, d'une source de capture."""
from __future__ import annotations

import argparse
import hashlib
import logging
import signal
import time
from collections import Counter

import cv2
from config import cfg
from config.config import build_runtime_config
from capture.selector import _SOURCE_REGISTRY
from capture.base import GrabStatus


log = logging.getLogger("test_sources")


def _parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Mesure directe d'une source de capture")
    parser.add_argument("--source", required=True, choices=("wgc", "dxcam", "cv2", "mss"))
    parser.add_argument("--scenario", required=True, help="nom libre du scénario de mesure")
    parser.add_argument("--duration", type=float, default=15.0, help="durée en secondes (défaut: 30)")
    args = parser.parse_args(argv)
    if args.duration <= 0:
        parser.error("--duration doit être strictement positif")
    return args


def _new_summary():
    return {
        "statuses": Counter(),
        "exceptions": 0,
        "frame_count": 0,
        "non_monotonic": 0,
        "gaps": [],
        "false_new": 0,
        "repeated_ids": 0,
        "previous_ts": None,
        "previous_hash": None,
        "previous_frame": None,
        "previous_id": None,
    }


def _inspect_frame(result, summary):
    frame_ts = result.frame_ts
    prev_ts = summary["previous_ts"]
    if prev_ts is not None:
        gap = frame_ts - prev_ts
        summary["gaps"].append(gap)
        if gap <= 0:
            summary["non_monotonic"] += 1
    summary["previous_ts"] = frame_ts
    summary["frame_count"] += 1

    miniature = cv2.resize(result.frame, (64, 36), interpolation=cv2.INTER_AREA)
    current_hash = hashlib.blake2b(miniature.tobytes(), digest_size=16).digest()
    if summary["previous_hash"] is not None and current_hash == summary["previous_hash"]:
        summary["false_new"] += 1
    summary["previous_hash"] = current_hash

    current_id = id(result.frame)
    if summary["previous_id"] is not None and current_id == summary["previous_id"]:
        summary["repeated_ids"] += 1
    # Keep the prior object alive to prevent Python from reusing its id().
    summary["previous_frame"] = result.frame
    summary["previous_id"] = current_id


def _format_gap_stats(gaps):
    if not gaps:
        return "n/a / n/a / n/a"
    return "{:.3f} / {:.3f} / {:.3f} ms".format(
        min(gaps) * 1000.0,
        sum(gaps) / len(gaps) * 1000.0,
        max(gaps) * 1000.0,
    )


def _run(args):
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    source_cls = _SOURCE_REGISTRY[args.source]
    config = build_runtime_config(cfg.flat).capture
    source = source_cls(config=config)
    summary = _new_summary()
    started_at = time.perf_counter()
    next_log_at = started_at + 1.0
    deadline = started_at + args.duration
    interrupted = False

    def on_sigint(_signum, _frame):
        nonlocal interrupted
        interrupted = True

    previous_handler = signal.signal(signal.SIGINT, on_sigint)
    try:
        source.start(target_fps=config.capture_fps)
        while not interrupted:
            now = time.perf_counter()
            if now >= deadline:
                break
            try:
                result = source.grab()
            except Exception:
                summary["exceptions"] += 1
                summary["statuses"]["EXCEPTION"] += 1
                log.exception("source=%s scenario=%s exception dans grab()", args.source, args.scenario)
                result = None

            if result is not None:
                status = result.status
                summary["statuses"][getattr(status, "name", str(status))] += 1
                if status is GrabStatus.OK:
                    try:
                        _inspect_frame(result, summary)
                    except Exception:
                        summary["exceptions"] += 1
                        summary["statuses"]["EXCEPTION"] += 1
                        log.exception("source=%s scenario=%s exception pendant mesure de frame", args.source, args.scenario)
                elif status is GrabStatus.CLOSED:
                    raise SystemExit(
                        f"source={args.source} scenario={args.scenario} "
                        "GrabStatus.CLOSED reçu pendant l'essai"
                    )
                elif status is GrabStatus.NO_NEW_FRAME:
                    time.sleep(0.001)

            now = time.perf_counter()
            if now >= next_log_at:
                elapsed = now - started_at
                counts = " ".join(f"{name}={count}" for name, count in sorted(summary["statuses"].items())) or "aucun statut"
                log.info("source=%s scenario=%s t=%.1fs frames=%d %s", args.source, args.scenario, elapsed, summary["frame_count"], counts)
                while next_log_at <= now:
                    next_log_at += 1.0
    except KeyboardInterrupt:
        interrupted = True
    except Exception:
        summary["exceptions"] += 1
        summary["statuses"]["EXCEPTION"] += 1
        log.exception("source=%s scenario=%s échec durant start()/mesure", args.source, args.scenario)
    finally:
        try:
            source.stop()
        except Exception:
            summary["exceptions"] += 1
            summary["statuses"]["EXCEPTION"] += 1
            log.exception("source=%s scenario=%s exception dans stop()", args.source, args.scenario)
        signal.signal(signal.SIGINT, previous_handler)

    elapsed = time.perf_counter() - started_at
    gap_text = _format_gap_stats(summary["gaps"])
    status_text = ", ".join(f"{key}={value}" for key, value in sorted(summary["statuses"].items())) or "aucun"
    print("\nRécapitulatif source/scénario")
    print(f"  Source / scénario       : {args.source} / {args.scenario}")
    print(f"  Durée mesurée           : {elapsed:.3f} s (durée demandée: {args.duration:.3f} s)")
    print(f"  Statuts                 : {status_text}")
    print(f"  Frames OK               : {summary['frame_count']}")
    print(f"  frame_ts non monotones  : {summary['non_monotonic']}")
    print(f"  Écarts min/moy/max      : {gap_text}")
    print(f"  Faux nouveaux (hash)    : {summary['false_new']}")
    print(f"  id() répétés            : {summary['repeated_ids']}")
    print(f"  Exceptions              : {summary['exceptions']}")


def main(argv=None):
    _run(_parse_args(argv))


if __name__ == "__main__":
    main()
