from types import SimpleNamespace

import pytest

from bench import bench


@pytest.fixture(autouse=True)
def configured_bench(monkeypatch):
    """Keep every test isolated and prevent filesystem writer startup."""
    bench.reset_for_tests()
    monkeypatch.setattr(bench, "_maybe_start_writers", lambda: None)
    bench.configure(SimpleNamespace(enabled=True, max_events=3))
    yield
    bench.reset_for_tests()
