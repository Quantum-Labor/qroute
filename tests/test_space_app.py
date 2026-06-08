"""Smoke tests for the QRoute HuggingFace Space app (space/app.py).

space/ is not a package; app.py is loaded by file path with space/ prepended to
sys.path so its ``from safety import ...`` resolves. Marked ``unit`` so the
default suite covers them.
"""

from __future__ import annotations

import importlib.util
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest

_SPACE = Path(__file__).resolve().parent.parent / "space"


@pytest.fixture(scope="module")
def app() -> Any:
    if str(_SPACE) not in sys.path:
        sys.path.insert(0, str(_SPACE))
    spec = importlib.util.spec_from_file_location("_qr_space_app", _SPACE / "app.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["_qr_space_app"] = module
    spec.loader.exec_module(module)
    return module


@pytest.mark.unit
def test_app_builds_demo(app: Any) -> None:
    assert app.demo is not None


@pytest.mark.unit
def test_precomputed_json_valid(app: Any) -> None:
    assert len(app.EXAMPLES) == app.RESULTS["config"]["n_clusters"]
    for which in ("quantum", "classical"):
        r = app.RESULTS[which]
        assert r["val_acc"] == 1.0
        assert len(r["losses"]) == app.RESULTS["config"]["epochs"]
        assert len(r["utilization"]) == app.N_EXPERTS
    for ex in app.EXAMPLES:
        assert len(ex["quantum"]["probs"]) == app.N_EXPERTS
        assert len(ex["quantum"]["top2"]) == app.RESULTS["config"]["top_k"]


@pytest.mark.unit
def test_render_helpers(app: Any) -> None:
    ex = app.EXAMPLES[0]
    assert "qr-lamps" in app.render_lamps(ex)
    assert "qr-score-card" in app.render_summary(ex)
    assert app.example_choices()[0] == app.EXAMPLES[0]["id"]


@pytest.mark.unit
def test_results_markdown(app: Any) -> None:
    md = app.results_markdown()
    assert "VQC" in md and "Feasibility" in md


@pytest.mark.unit
def test_rate_limiter_blocks_rapid_calls(app: Any) -> None:
    import importlib.util as iu

    spec = iu.spec_from_file_location("_qr_safety", _SPACE / "safety.py")
    assert spec is not None and spec.loader is not None
    safety = iu.module_from_spec(spec)
    sys.modules["_qr_safety"] = safety  # register before exec so the dataclass module lookup works
    spec.loader.exec_module(safety)
    rl = safety.RateLimiter(window_seconds=300, daily_cap=10)
    t0 = datetime(2026, 6, 8, 12, 0, tzinfo=UTC)
    assert rl.check_and_register(ip="1.1.1.1", now=t0).allowed
    v2 = rl.check_and_register(ip="1.1.1.1", now=t0 + timedelta(seconds=30))
    assert not v2.allowed
    assert v2.reason == "rate_limited"
