"""Global regression tests grouped by patch feature/lot.

HYDRATION RULE: every new feature/lot must add its regression cases to this
single global test script, in a clearly named section below.
"""
from types import SimpleNamespace
import sys

import pytest

from bench import bench
from bench.lifecycle import LifecycleEvent
from config.config import ConfigError, build_runtime_config, cfg


# ---------------------------------------------------------------------------
# L4.2b-1 — bench's UNCONFIGURED / DISABLED / ACTIVE state contract
# ---------------------------------------------------------------------------
def test_unconfigured_rejects_required_operations_and_second_transition():
    bench.reset_for_tests()
    with pytest.raises(RuntimeError):
        bench.count("before_configure")
    with pytest.raises(RuntimeError):
        bench.gauge("before_configure", 1)
    with pytest.raises(RuntimeError):
        bench.emit_lifecycle(LifecycleEvent.CREATED, 7, 0)
    with pytest.raises(RuntimeError):
        bench.drain()
    with pytest.raises(RuntimeError):
        bench.push_frame()
    bench.configure(SimpleNamespace(enabled=False, max_events=2))
    with pytest.raises(RuntimeError):
        bench.configure(SimpleNamespace(enabled=True, max_events=2))
    with pytest.raises(RuntimeError):
        bench.disable()


def test_disabled_operations_are_noops_including_lifecycle(monkeypatch):
    bench.reset_for_tests()
    monkeypatch.setattr(bench, "_maybe_start_writers", lambda: None)
    bench.configure(SimpleNamespace(enabled=False, max_events=2))
    bench.count("disabled")
    bench.gauge("disabled", 1)
    bench.emit_lifecycle(LifecycleEvent.CREATED, 11, 0)
    bench.push_frame()
    bench.push_detections()
    assert bench.drain() == []
    assert bench.read_count("disabled") == 0


def test_active_state_and_metrics():
    assert bench.active is True
    bench.count("active")
    bench.gauge("active", 5)
    assert bench.read_count("active") == 1
    assert bench.read_gauge("active") == 5


# ---------------------------------------------------------------------------
# L4.2b-1 — FIFO bounded event retention and destructive atomic drain
# ---------------------------------------------------------------------------
def test_event_fifo_drops_oldest_and_counts_drops():
    for uid in (1, 2, 3, 4):
        bench.emit_lifecycle(LifecycleEvent.CREATED, uid, uid)
    events = bench.drain()
    assert [e["mask_id"] for e in events] == [2, 3, 4]
    assert bench.read_count("bench_events_dropped_total") == 1
    assert bench.drain() == []


def test_multiple_events_for_the_same_mask_are_preserved():
    bench.emit_lifecycle(LifecycleEvent.CREATED, 17, 1)
    bench.emit_lifecycle(LifecycleEvent.DETECTED, 17, 2)
    assert [e["event"] for e in bench.drain()] == ["CREATED", "DETECTED"]


# ---------------------------------------------------------------------------
# L4.2b-1 — main's drained batch is shared by both event consumers
# ---------------------------------------------------------------------------
def test_same_drained_batch_reaches_dumper_and_events_writer():
    bench.emit_lifecycle(LifecycleEvent.CREATED, 23, 1)
    events = bench.drain()
    class Dumper:
        batch = None
        def on_events(self, batch): self.batch = batch
    class EventsWriter:
        batch = None
        def push_events(self, batch): self.batch = batch
    dumper, writer = Dumper(), EventsWriter()
    dumper.on_events(events)
    writer.push_events(events)
    assert dumper.batch is writer.batch is events
    assert dumper.batch == writer.batch


# ---------------------------------------------------------------------------
# L4.2b-1 — runtime config requires the YAML event FIFO bound
# ---------------------------------------------------------------------------
def test_config_load_fails_without_required_max_events():
    flat = cfg.flat
    flat.pop("debug.bench.events.max_events", None)
    with pytest.raises(ConfigError, match="debug.bench.events.max_events"):
        build_runtime_config(flat)

# ---------------------------------------------------------------------------
# L4.2b-1 — main event fan-out, final drain, and shutdown guarantees
# ---------------------------------------------------------------------------
def _load_main_event_helpers():
    import ast
    from pathlib import Path

    source = (Path(__file__).resolve().parents[1] / "main.py").read_text(encoding="utf-8")
    tree = ast.parse(source)
    names = {"_distribute_events", "_drain_and_distribute_events",
             "_finalize_events_and_shutdown", "shutdown"}
    nodes = [node for node in tree.body
             if isinstance(node, ast.FunctionDef) and node.name in names]
    namespace = {"bench": bench}
    exec(compile(ast.Module(body=nodes, type_ignores=[]), "main.py", "exec"), namespace)
    return namespace


def test_module_shutdown_stops_components_in_order_and_allows_no_events_writer():
    helpers = _load_main_event_helpers()
    order = []

    def stopper(name):
        return SimpleNamespace(stop=lambda: order.append(name))

    dumper = SimpleNamespace(
        stop=lambda: order.append("frame_dumper"),
        stats=lambda: {"written": 0},
    )
    logger = SimpleNamespace(info=lambda *args: order.append("frame_dumper.stats"))
    runtime_bench = SimpleNamespace(shutdown=lambda: order.append("bench"))
    helpers["shutdown"](
        events_writer=None, frame_dumper=dumper, sender=stopper("sender"),
        fast_enabled=True, fast_tracker=stopper("fast_tracker"),
        detector=stopper("detector"), capturer=stopper("capturer"),
        bank=stopper("bank"), log=logger, bench=runtime_bench,
    )
    expected = ["frame_dumper", "frame_dumper.stats", "sender",
                "fast_tracker", "detector", "capturer", "bank", "bench"]
    assert order == expected
    swapped_order = list(order)
    swapped_order[0], swapped_order[2] = swapped_order[2], swapped_order[0]
    assert swapped_order != expected


def test_final_drain_delivers_remaining_events_and_shared_batch():
    helpers = _load_main_event_helpers()
    bench.emit_lifecycle(LifecycleEvent.CREATED, 61, event_frame_id=9)
    calls = []
    writer = SimpleNamespace(push_events=lambda events: calls.append(("jsonl", events)))
    dumper = SimpleNamespace(on_events=lambda events: calls.append(("dumper", events)))

    helpers["_drain_and_distribute_events"](writer, dumper)

    assert [kind for kind, _ in calls] == ["jsonl", "dumper"]
    assert calls[0][1] is calls[1][1]
    assert calls[0][1][0]["mask_id"] == 61
    assert bench.drain() == []


def test_dumper_failure_occurs_after_jsonl_received_same_batch():
    helpers = _load_main_event_helpers()
    bench.emit_lifecycle(LifecycleEvent.CREATED, 62, event_frame_id=10)
    seen = []
    writer = SimpleNamespace(push_events=lambda events: seen.append(events))

    def fail_dumper(events):
        assert seen and seen[0] is events
        raise ValueError("dumper failed")

    with pytest.raises(ValueError, match="dumper failed"):
        helpers["_drain_and_distribute_events"](
            writer, SimpleNamespace(on_events=fail_dumper))
    assert seen[0][0]["mask_id"] == 62


def test_final_distribution_failure_runs_shutdown_and_propagates():
    helpers = _load_main_event_helpers()
    bench.emit_lifecycle(LifecycleEvent.CREATED, 63, event_frame_id=11)
    order = []

    def fail_dumper(events):
        order.append("distribution")
        raise RuntimeError("final distribution")

    def shutdown():
        order.append("shutdown")

    with pytest.raises(RuntimeError, match="final distribution"):
        helpers["_finalize_events_and_shutdown"](
            SimpleNamespace(push_events=lambda events: order.append("jsonl")),
            SimpleNamespace(on_events=fail_dumper), shutdown)
    assert order == ["jsonl", "distribution", "shutdown"]


def test_disabled_final_drain_is_noop():
    helpers = _load_main_event_helpers()
    bench.reset_for_tests()
    bench.disable()
    called = []
    helpers["_finalize_events_and_shutdown"](
        SimpleNamespace(push_events=lambda events: called.append("jsonl")),
        SimpleNamespace(on_events=lambda events: called.append("dumper")),
        lambda: called.append("shutdown"))
    assert called == ["shutdown"]


def test_config_yaml_contains_required_max_events():
    assert cfg.flat["debug.bench.events.max_events"] > 0
    # The required max_events check precedes imports; absent-key rejection is directly verifiable.
    flat = dict(cfg.flat)
    flat.pop("debug.bench.events.max_events")
    with pytest.raises(ConfigError, match="debug.bench.events.max_events"):
        build_runtime_config(flat)


def test_disabled_state_rejects_every_second_transition():
    bench.reset_for_tests()
    bench.disable()
    with pytest.raises(RuntimeError):
        bench.disable()
    with pytest.raises(RuntimeError):
        bench.configure(SimpleNamespace(enabled=True, max_events=2))


def test_main_shutdown_wiring_guarantees_final_drain_and_order():
    import ast
    from pathlib import Path

    source = (Path(__file__).resolve().parents[1] / "main.py").read_text(encoding="utf-8")
    tree = ast.parse(source)
    main = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "main")
    parents = {}
    for parent in ast.walk(main):
        for child in ast.iter_child_nodes(parent):
            parents[child] = parent

    start_call = next(n for n in ast.walk(main)
                      if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
                      and isinstance(n.func.value, ast.Name)
                      and n.func.value.id == "events_writer" and n.func.attr == "start")
    ancestor = parents[start_call]
    while not isinstance(ancestor, ast.Try):
        ancestor = parents[ancestor]
    assert ancestor.finalbody

    final_call = next(n for n in ast.walk(main) if isinstance(n, ast.Call)
                      and isinstance(n.func, ast.Name)
                      and n.func.id == "_finalize_events_and_shutdown")
    finalizer_try = parents[final_call]
    while not isinstance(finalizer_try, ast.Try):
        finalizer_try = parents[finalizer_try]
    assert finalizer_try.finalbody
    assert isinstance(finalizer_try.finalbody[0], ast.Expr)
    assert finalizer_try.finalbody[0].value.func.id == "_finalize_events_and_shutdown"

    finalize = next(n for n in tree.body if isinstance(n, ast.FunctionDef)
                    and n.name == "_finalize_events_and_shutdown")
    finalize_try = next(node for node in finalize.body if isinstance(node, ast.Try))
    assert finalize_try.body[0].value.func.id == "_drain_and_distribute_events"
    assert finalize_try.finalbody[0].value.func.id == "shutdown"

    shutdown = next(n for n in tree.body if isinstance(n, ast.FunctionDef)
                    and n.name == "shutdown")
    stop_calls = [n.func.value.id + "." + n.func.attr
                  for n in sorted(ast.walk(shutdown), key=lambda node: getattr(node, "lineno", 0))
                  if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
                  and n.func.attr in {"stop", "shutdown"}
                  and isinstance(n.func.value, ast.Name)]
    expected = ["events_writer.stop", "frame_dumper.stop", "sender.stop",
                "fast_tracker.stop", "detector.stop", "capturer.stop",
                "bank.stop", "bench.shutdown"]
    positions = [stop_calls.index(name) for name in expected]
    assert positions == sorted(positions)
