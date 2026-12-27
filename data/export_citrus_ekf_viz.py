"""Run CitrusFarm EKF (sparse RTK) and write an interactive HTML report."""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
from scipy.interpolate import interp1d
from scipy.stats import chi2

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from data.citrus_farm_data_adapter import CitrusFarmDataAdapter
from ekf.class_ekf import EKF

Q_DENSITY = [0.02, 0.002, 1e-4]
R_XY_STD = 0.03
P0 = [0.05**2, 0.05**2, 0.03**2]
GATE_PROB = 0.99
MAX_REJECTS = 5
TEMPLATE = Path(__file__).with_name("citrus_ekf_viz_template.html")


def downsample(ts, *cols, max_points: int = 4000):
    ts = np.asarray(ts)
    if len(ts) <= max_points:
        return (ts,) + tuple(np.asarray(c) for c in cols)
    idx = np.unique(np.linspace(0, len(ts) - 1, max_points).astype(int))
    return (ts[idx],) + tuple(np.asarray(c)[idx] for c in cols)


def _f(arr, nd=3):
    """Round floats; JSON has no NaN, so non-finite values become null."""
    out = []
    for value in np.asarray(arr, dtype=float).tolist():
        if isinstance(value, list):
            out.append(_f(value, nd))
            continue
        if value is None or not math.isfinite(value):
            out.append(None)
        else:
            out.append(round(float(value), nd))
    return out


def _stats(error):
    error = np.asarray(error, dtype=float)
    if len(error) < 30:
        return {k: None for k in ("mean", "median", "p95", "max", "std", "rmse")}
    return {
        "mean": float(np.mean(error)),
        "median": float(np.median(error)),
        "p95": float(np.percentile(error, 95)),
        "max": float(np.max(error)),
        "std": float(np.std(error)),
        "rmse": float(np.sqrt(np.mean(error**2))),
    }


def run_ekf(events, n, gate, r_std=R_XY_STD, q_scale=1.0):
    ekf = EKF(q_density=np.asarray(Q_DENSITY) * q_scale, r_xy=r_std)
    est_t, est_x, est_y, est_yaw = [], [], [], []
    upd = []
    rtk_counter = 0
    reject_streak = 0

    def push():
        est_t.append(ekf_time)
        est_x.append(float(ekf.x[0]))
        est_y.append(float(ekf.x[1]))
        est_yaw.append(float(ekf.x[2]))

    ekf_time = 0
    for action, value, timestamp in events:
        ekf_time = timestamp
        if action == "init":
            ekf.set_pose(value, P0)
            push()
        elif action == "predict":
            ekf.predict(value)
            push()
        elif action == "rtk":
            rtk_counter += 1
            if n is not None and rtk_counter % n == 0:
                info = ekf.update_pos(value[:2], gate=gate, force=reject_streak >= MAX_REJECTS)
                innov = float(np.linalg.norm(info["innov"]))
                accepted = bool(info["accepted"])
                if accepted:
                    reject_streak = 0
                    K = info["K"]
                    push()
                    upd.append((timestamp, float(value[0]), float(value[1]), innov,
                                float(info["nis"]), 1.0, float(K[0, 0]), float(K[1, 1])))
                else:
                    reject_streak += 1
                    upd.append((timestamp, float(value[0]), float(value[1]), innov,
                                float(info["nis"]), 0.0, math.nan, math.nan))
    return {
        "t": np.array(est_t),
        "x": np.array(est_x),
        "y": np.array(est_y),
        "yaw": np.array(est_yaw),
        "upd": np.array(upd).reshape(-1, 8),
    }


def holdout_error(est, gt_t, gt_x, gt_y, used_t):
    t, idx = np.unique(est["t"], return_index=True)
    mask = (gt_t >= t[0]) & (gt_t <= t[-1])
    if used_t is not None and len(used_t):
        mask &= ~np.isin(gt_t, used_t)
    ix = interp1d(t, est["x"][idx], kind="linear", fill_value="extrapolate")
    iy = interp1d(t, est["y"][idx], kind="linear", fill_value="extrapolate")
    err = np.hypot(ix(gt_t[mask]) - gt_x[mask], iy(gt_t[mask]) - gt_y[mask])
    return gt_t[mask], err


def build_payload(events, n: int, gate: float, bag_name: str) -> dict:
    gt = np.array([(ts, v[0], v[1]) for a, v, ts in events if a == "rtk"], dtype=float)
    gt_t, gt_x, gt_y = gt[:, 0], gt[:, 1], gt[:, 2]
    t0 = float(gt_t[0])
    duration = float((gt_t[-1] - gt_t[0]) / 1e9)
    rtk_hz = len(gt_t) / duration
    odom_m = float(sum(math.hypot(v[0], v[1]) for a, v, ts in events if a == "predict"))
    rtk_m = float(np.sum(np.hypot(np.diff(gt_x), np.diff(gt_y))))

    fused = run_ekf(events, n, gate)
    open_loop = run_ekf(events, None, gate)
    used = fused["upd"][fused["upd"][:, 5] == 1.0, 0] if len(fused["upd"]) else np.array([])
    ho_t, ho_err = holdout_error(fused, gt_t, gt_x, gt_y, used)
    op_t, op_err = holdout_error(open_loop, gt_t, gt_x, gt_y, None)

    ekf_t, ekf_x, ekf_y, ekf_yaw = downsample(
        (fused["t"] - t0) / 1e9, fused["x"], fused["y"], fused["yaw"]
    )
    op_ts, op_x, op_y = downsample(
        (open_loop["t"] - t0) / 1e9, open_loop["x"], open_loop["y"]
    )
    rtk_ts = (gt_t - t0) / 1e9
    # RTK at 10 Hz for ~17 min is ~10k points; keep every 2nd for the path.
    rtk_t, rtk_x, rtk_y = downsample(rtk_ts, gt_x, gt_y, max_points=6000)

    upd = fused["upd"]
    acc = upd[:, 5] == 1.0 if len(upd) else np.array([], dtype=bool)
    kxx = float(np.nanmean(upd[acc, 6])) if np.any(acc) else float("nan")
    kyy = float(np.nanmean(upd[acc, 7])) if np.any(acc) else float("nan")

    return {
        "meta": {
            "bag": bag_name,
            "n": n,
            "period_s": n / rtk_hz,
            "duration_s": duration,
            "rtk_hz": rtk_hz,
            "q_density": Q_DENSITY,
            "r_xy": R_XY_STD,
            "gate": gate,
            "odom_m": odom_m,
            "rtk_m": rtk_m,
        },
        "stats": {
            "hold": _stats(ho_err),
            "open": _stats(op_err),
            "nis_mean": float(np.mean(upd[:, 4])) if len(upd) else None,
            "innov_mean": float(np.mean(upd[:, 3])) if len(upd) else None,
            "kxx": kxx,
            "kyy": kyy,
            "accepted": int(np.sum(acc)),
            "rejected": int(np.sum(~acc)) if len(upd) else 0,
        },
        "rtk": {"t": _f(rtk_t, 2), "x": _f(rtk_x), "y": _f(rtk_y)},
        "ekf": {"t": _f(ekf_t, 2), "x": _f(ekf_x), "y": _f(ekf_y), "yaw": _f(ekf_yaw, 4)},
        "open": {"t": _f(op_ts, 2), "x": _f(op_x), "y": _f(op_y)},
        "updates": {
            "t": _f((upd[:, 0] - t0) / 1e9, 2) if len(upd) else [],
            "x": _f(upd[:, 1]) if len(upd) else [],
            "y": _f(upd[:, 2]) if len(upd) else [],
            "innov": _f(upd[:, 3], 4) if len(upd) else [],
            "nis": _f(upd[:, 4], 3) if len(upd) else [],
            "accepted": [bool(v) for v in acc],
            "kxx": _f(upd[:, 6], 3) if len(upd) else [],
            "kyy": _f(upd[:, 7], 3) if len(upd) else [],
        },
        "holdout": {
            "t": _f((ho_t - t0) / 1e9, 2),
            "err": _f(ho_err, 4),
        },
    }


def write_html(payload: dict, out_html: Path, template: Path = TEMPLATE) -> None:
    text = template.read_text(encoding="utf-8")
    blob = json.dumps(payload, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    if "/*__PAYLOAD__*/null" not in text:
        raise RuntimeError("viz template is missing the payload placeholder")
    out_html.parent.mkdir(parents=True, exist_ok=True)
    out_html.write_text(text.replace("/*__PAYLOAD__*/null", blob), encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bag", type=Path, default=ROOT / "citrus_farm_7_14.bag")
    parser.add_argument("-n", type=int, default=10, help="Use every N-th RTK message")
    parser.add_argument(
        "-o", "--output", type=Path, default=ROOT / "results" / "citrus_ekf_viz.html"
    )
    args = parser.parse_args(argv)

    gate = float(chi2.ppf(GATE_PROB, 2))
    adapter = CitrusFarmDataAdapter(args.bag)
    events = list(adapter)
    payload = build_payload(events, args.n, gate, args.bag.name)
    write_html(payload, args.output)
    json_path = args.output.with_suffix(".json")
    json_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False),
        encoding="utf-8",
    )
    s = payload["stats"]["hold"]
    print(f"wrote {args.output} ({args.output.stat().st_size / 1024:.0f} KB)")
    print(f"also  {json_path}")
    print(
        f"N={args.n}: hold-out mean={s['mean']:.3f} m  p95={s['p95']:.3f} m  max={s['max']:.3f} m  "
        f"NIS={payload['stats']['nis_mean']:.2f}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
