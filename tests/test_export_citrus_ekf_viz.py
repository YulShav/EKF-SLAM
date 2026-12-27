"""Tests for the CitrusFarm EKF HTML export (no bag download)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from data.export_citrus_ekf_viz import build_payload, downsample, write_html


def test_downsample_keeps_ends():
    ts = np.arange(100.0)
    xs = ts * 2
    t2, x2 = downsample(ts, xs, max_points=11)
    assert len(t2) == 11
    assert t2[0] == 0 and t2[-1] == 99
    assert x2[0] == 0 and x2[-1] == 198


def test_f_emits_json_null_for_nan():
    from data.export_citrus_ekf_viz import _f
    assert _f([1.23456, np.nan, np.inf]) == [1.235, None, None]
    json.dumps({"k": _f([np.nan])}, allow_nan=False)


def test_downsample_noop_when_short():
    ts = np.array([1.0, 2.0, 3.0])
    out = downsample(ts, ts, max_points=10)
    assert len(out[0]) == 3


def _synthetic_events(n_pred=400, rtk_every=4):
    events = [("init", np.array([0.0, 0.0, 0.0]), 0)]
    x = 0.0
    for i in range(1, n_pred + 1):
        t = i * 20_000_000
        events.append(("predict", np.array([0.02, 0.0, 0.0, 0.02]), t))
        x += 0.02
        if i % rtk_every == 0:
            events.append(("rtk", np.array([x * 0.9, 0.0]), t))
    return events


def test_build_payload_n10_has_required_keys():
    payload = build_payload(_synthetic_events(), n=10, gate=9.21, bag_name="toy.bag")
    assert payload["meta"]["n"] == 10
    assert payload["meta"]["bag"] == "toy.bag"
    assert len(payload["rtk"]["t"]) > 10
    assert len(payload["ekf"]["t"]) == len(payload["ekf"]["x"]) == len(payload["ekf"]["yaw"])
    assert payload["stats"]["accepted"] > 0
    assert payload["stats"]["hold"]["mean"] > 0
    assert len(payload["updates"]["accepted"]) == payload["stats"]["accepted"] + payload["stats"]["rejected"]


def test_write_html_inlines_json(tmp_path: Path):
    template = ROOT / "data" / "citrus_ekf_viz_template.html"
    payload = {
        "meta": {"n": 10, "period_s": 1, "duration_s": 2, "rtk_hz": 10,
                 "q_density": [1, 2, 3], "r_xy": 0.03, "gate": 9.21,
                 "odom_m": 1, "rtk_m": 1, "bag": "t.bag"},
        "stats": {"hold": {"mean": 0.1, "p95": 0.2, "max": 0.3, "median": 0.1, "rmse": 0.1, "std": 0.01},
                  "open": {"mean": 1.0, "p95": 2.0, "max": 3.0, "median": 1, "rmse": 1, "std": 0.1},
                  "nis_mean": 2.0, "innov_mean": 0.1, "kxx": 0.8, "kyy": 0.9,
                  "accepted": 1, "rejected": 0},
        "rtk": {"t": [0, 1], "x": [0, 1], "y": [0, 0]},
        "ekf": {"t": [0, 1], "x": [0, 1], "y": [0, 0], "yaw": [0, 0]},
        "open": {"t": [0, 1], "x": [0, 1.2], "y": [0, 0]},
        "updates": {"t": [1], "x": [1], "y": [0], "innov": [0.1], "nis": [2],
                    "accepted": [True], "kxx": [0.8], "kyy": [0.9]},
        "holdout": {"t": [0.5], "err": [0.1]},
    }
    out = tmp_path / "viz.html"
    write_html(payload, out, template)
    html = out.read_text(encoding="utf-8")
    assert "/*__PAYLOAD__*/null" not in html
    assert 'id="map"' in html
    assert "function layerOn" in html
    for layer in ("layer-rtk", "layer-ekf", "layer-open", "layer-upd"):
        assert f'id="{layer}"' in html
        assert f'layerOn("{layer}")' in html
    assert "function niceScale" in html
    assert "function setView" in html
    assert "function makeWorld" in html
    assert "function fitView" in html
    assert "пик обрезан" in html
    assert 'addEventListener("wheel"' in html
    assert 'addEventListener("dblclick"' in html
    assert "zoom-hint" in html
    assert "mapUserView" in html
    raw = html.split('<script id="payload" type="application/json">', 1)[1].split("</script>", 1)[0]
    parsed = json.loads(raw)
    assert parsed["meta"]["n"] == 10
    assert parsed["stats"]["hold"]["mean"] == 0.1


if __name__ == "__main__":
    import tempfile

    test_downsample_keeps_ends()
    test_downsample_noop_when_short()
    test_build_payload_n10_has_required_keys()
    with tempfile.TemporaryDirectory() as name:
        test_write_html_inlines_json(Path(name))
    print("ok")
