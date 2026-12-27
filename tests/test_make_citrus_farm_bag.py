"""Tests for data/make_citrus_farm_bag.py — merge/filter, not the S3 download."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from rosbags.rosbag1 import Reader, Writer
from rosbags.typesys import Stores, get_typestore

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from data.make_citrus_farm_bag import TOPICS, merge_bags

ODOM = "/jackal_velocity_controller/odom"
IMU = "/microstrain/imu/data"
GT = "/gps/fix/odometry"
NOISE = "/velodyne_points"

TYPESTORE = get_typestore(Stores.ROS1_NOETIC)


def _header(nsec: int, seq: int = 0):
    Time = TYPESTORE.types["builtin_interfaces/msg/Time"]
    Header = TYPESTORE.types["std_msgs/msg/Header"]
    return Header(
        seq=seq,
        stamp=Time(sec=int(nsec // 1_000_000_000), nanosec=int(nsec % 1_000_000_000)),
        frame_id="base_link",
    )


def _vec(x=0.0, y=0.0, z=0.0):
    return TYPESTORE.types["geometry_msgs/msg/Vector3"](x=float(x), y=float(y), z=float(z))


def _quat():
    return TYPESTORE.types["geometry_msgs/msg/Quaternion"](x=0.0, y=0.0, z=0.0, w=1.0)


def _odom_msg(nsec: int):
    Point = TYPESTORE.types["geometry_msgs/msg/Point"]
    Pose = TYPESTORE.types["geometry_msgs/msg/Pose"]
    PWC = TYPESTORE.types["geometry_msgs/msg/PoseWithCovariance"]
    Twist = TYPESTORE.types["geometry_msgs/msg/Twist"]
    TWC = TYPESTORE.types["geometry_msgs/msg/TwistWithCovariance"]
    Odometry = TYPESTORE.types["nav_msgs/msg/Odometry"]
    pose = PWC(
        pose=Pose(position=Point(x=0.0, y=0.0, z=0.0), orientation=_quat()),
        covariance=np.zeros(36),
    )
    twist = TWC(twist=Twist(linear=_vec(0.4), angular=_vec()), covariance=np.zeros(36))
    return Odometry(header=_header(nsec), child_frame_id="base_link", pose=pose, twist=twist)


def _imu_msg(nsec: int):
    Imu = TYPESTORE.types["sensor_msgs/msg/Imu"]
    return Imu(
        header=_header(nsec),
        orientation=_quat(),
        orientation_covariance=np.zeros(9),
        angular_velocity=_vec(z=0.01),
        angular_velocity_covariance=np.zeros(9),
        linear_acceleration=_vec(z=9.8),
        linear_acceleration_covariance=np.zeros(9),
    )


def _write_bag(path: Path, records: list[tuple[str, str, int, object]]) -> None:
    grouped: dict[str, tuple[str, object]] = {}
    for topic, msgtype, nsec, msg in records:
        grouped.setdefault(topic, (msgtype, msg))
    with Writer(path) as writer:
        conns = {}
        for topic, (msgtype, _) in grouped.items():
            conns[topic] = writer.add_connection(topic, msgtype, typestore=TYPESTORE)
        for topic, msgtype, nsec, msg in records:
            writer.write(conns[topic], nsec, TYPESTORE.serialize_ros1(msg, msgtype))


def _read_bag(path: Path) -> list[tuple[str, int]]:
    with Reader(path) as reader:
        return [(c.topic, t) for c, t, _ in reader.messages()]


def test_merge_filters_topics_and_sorts_by_time(tmp_path: Path) -> None:
    odom_bag = tmp_path / "odom.bag"
    imu_bag = tmp_path / "imu.bag"
    gt_bag = tmp_path / "gt.bag"
    # Interleaved across files; IMU bag also has a lidar distractor.
    _write_bag(odom_bag, [
        (ODOM, "nav_msgs/msg/Odometry", 30, _odom_msg(30)),
        (ODOM, "nav_msgs/msg/Odometry", 10, _odom_msg(10)),
    ])
    _write_bag(imu_bag, [
        (IMU, "sensor_msgs/msg/Imu", 15, _imu_msg(15)),
        (NOISE, "sensor_msgs/msg/Imu", 16, _imu_msg(16)),
        (IMU, "sensor_msgs/msg/Imu", 5, _imu_msg(5)),
    ])
    _write_bag(gt_bag, [
        (GT, "nav_msgs/msg/Odometry", 20, _odom_msg(20)),
    ])

    out = tmp_path / "merged.bag"
    counts = merge_bags([odom_bag, imu_bag, gt_bag], out, TOPICS)

    assert counts == {ODOM: 2, IMU: 2, GT: 1}
    records = _read_bag(out)
    assert [topic for topic, _ in records] == [IMU, ODOM, IMU, GT, ODOM]
    assert [t for _, t in records] == [5, 10, 15, 20, 30]
    assert NOISE not in {topic for topic, _ in records}


def test_merge_replaces_symlink(tmp_path: Path) -> None:
    real = tmp_path / "odom.bag"
    imu = tmp_path / "imu.bag"
    gt = tmp_path / "gt.bag"
    _write_bag(real, [(ODOM, "nav_msgs/msg/Odometry", 1, _odom_msg(1))])
    _write_bag(imu, [(IMU, "sensor_msgs/msg/Imu", 2, _imu_msg(2))])
    _write_bag(gt, [(GT, "nav_msgs/msg/Odometry", 3, _odom_msg(3))])

    target = tmp_path / "other.bag"
    _write_bag(target, [(ODOM, "nav_msgs/msg/Odometry", 9, _odom_msg(9))])
    out = tmp_path / "citrus_farm_7_14.bag"
    out.symlink_to(target)

    merge_bags([real, imu, gt], out, TOPICS)
    assert out.is_file() and not out.is_symlink()
    topics = {topic for topic, _ in _read_bag(out)}
    assert topics == set(TOPICS)


def test_merge_raises_if_topic_missing(tmp_path: Path) -> None:
    odom = tmp_path / "odom.bag"
    gt = tmp_path / "gt.bag"
    _write_bag(odom, [(ODOM, "nav_msgs/msg/Odometry", 1, _odom_msg(1))])
    _write_bag(gt, [(GT, "nav_msgs/msg/Odometry", 2, _odom_msg(2))])
    try:
        merge_bags([odom, gt], tmp_path / "out.bag", TOPICS)
    except RuntimeError as exc:
        assert IMU in str(exc)
    else:
        raise AssertionError("expected RuntimeError for missing IMU")


if __name__ == "__main__":
    import tempfile

    with tempfile.TemporaryDirectory() as name:
        root = Path(name)
        for label, fn in (
            ("sort", test_merge_filters_topics_and_sorts_by_time),
            ("symlink", test_merge_replaces_symlink),
            ("missing", test_merge_raises_if_topic_missing),
        ):
            d = root / label
            d.mkdir()
            fn(d)
    print("ok")
