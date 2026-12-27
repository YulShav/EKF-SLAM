"""Download CitrusFarm 07_14B shards and merge odom + IMU + RTK into one bag.

The EKF citrus test expects a single file ``citrus_farm_7_14.bag`` with:

- ``/jackal_velocity_controller/odom``
- ``/microstrain/imu/data``
- ``/gps/fix/odometry``

Official shards keep those topics in separate bags (IMU sits in ~4 GB
``base_*`` files next to LiDAR). This script downloads the 07_14B pieces,
keeps only the three topics, and writes a timestamp-sorted bag.

Example::

    python data/make_citrus_farm_bag.py
    python data/make_citrus_farm_bag.py --inputs a.bag b.bag -o out.bag
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

from rosbags.rosbag1 import Reader, Writer

S3_BASE = "https://ucr-robotics.s3.us-west-2.amazonaws.com/citrus-farm-dataset"

TOPICS = (
    "/jackal_velocity_controller/odom",
    "/microstrain/imu/data",
    "/gps/fix/odometry",
)

SHARDS = (
    "07_14B_Jackal/odom_2023-07-16-18-31-20.bag",
    "07_14B_Jackal/base_2023-07-16-18-31-20_0.bag",
    "07_14B_Jackal/base_2023-07-16-18-39-54_1.bag",
    "ground_truth/07_14B_Jackal/gt.bag",
)

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CACHE = REPO_ROOT / "data" / "samples" / "citrusfarm" / "07_14B"
DEFAULT_OUTPUT = REPO_ROOT / "citrus_farm_7_14.bag"


def remote_size(url: str) -> int:
    result = subprocess.run(
        ["curl", "-sI", "-L", "--fail", "--max-time", "30", url],
        check=True,
        capture_output=True,
        text=True,
    )
    for line in result.stdout.splitlines():
        if line.lower().startswith("content-length:"):
            return int(line.split(":", 1)[1].strip())
    raise RuntimeError(f"No Content-Length for {url}")


def download_file(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    try:
        expected = remote_size(url)
    except subprocess.CalledProcessError as exc:
        raise RuntimeError(f"HEAD failed for {url}") from exc

    if dest.exists() and dest.stat().st_size == expected:
        print(f"skip {dest.name} ({expected} bytes already)")
        return

    print(f"download {url} -> {dest} ({expected} bytes)")
    subprocess.run(
        [
            "curl", "-L", "--fail", "--retry", "5", "-C", "-",
            "--progress-bar", "-o", str(dest), url,
        ],
        check=True,
    )
    if dest.stat().st_size != expected:
        raise RuntimeError(
            f"Size mismatch for {dest.name}: got {dest.stat().st_size}, expected {expected}"
        )


def merge_bags(
    inputs: list[Path],
    output: Path,
    topics: set[str] | tuple[str, ...] = TOPICS,
) -> dict[str, int]:
    """Filter ``topics`` from ``inputs`` and write a timestamp-sorted bag."""
    topics = set(topics)
    if not inputs:
        raise ValueError("No input bags")
    for path in inputs:
        if not path.is_file():
            raise FileNotFoundError(path)

    conn_info: dict[str, tuple[str, str, str]] = {}
    for path in inputs:
        with Reader(path) as reader:
            for connection in reader.connections:
                if connection.topic in topics and connection.topic not in conn_info:
                    conn_info[connection.topic] = (
                        connection.msgtype,
                        connection.msgdef.data,
                        connection.digest,
                    )

    missing = topics - set(conn_info)
    if missing:
        raise RuntimeError(f"Missing topics in inputs: {sorted(missing)}")

    counts = {topic: 0 for topic in topics}
    messages: list[tuple[str, int, bytes]] = []
    for path in inputs:
        with Reader(path) as reader:
            selected = [c for c in reader.connections if c.topic in topics]
            if not selected:
                continue
            for connection, timestamp, data in reader.messages(connections=selected):
                messages.append((connection.topic, timestamp, bytes(data)))
                counts[connection.topic] += 1
    messages.sort(key=lambda item: item[1])

    tmp = output.with_name(output.name + ".tmp")
    if tmp.exists() or tmp.is_symlink():
        tmp.unlink()
    tmp.parent.mkdir(parents=True, exist_ok=True)

    with Writer(tmp) as writer:
        conn_map = {
            topic: writer.add_connection(topic, msgtype, msgdef=msgdef, md5sum=digest)
            for topic, (msgtype, msgdef, digest) in conn_info.items()
        }
        for topic, timestamp, data in messages:
            writer.write(conn_map[topic], timestamp, data)

    if output.exists() or output.is_symlink():
        output.unlink()
    tmp.replace(output)
    return counts


def download_shards(cache: Path) -> list[Path]:
    paths = []
    for rel in SHARDS:
        dest = cache / Path(rel).name
        download_file(f"{S3_BASE}/{rel}", dest)
        paths.append(dest)
    return paths


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "-o", "--output", type=Path, default=DEFAULT_OUTPUT,
        help=f"Merged bag (default: {DEFAULT_OUTPUT})",
    )
    parser.add_argument(
        "--cache", type=Path, default=DEFAULT_CACHE,
        help=f"Where to store downloaded shards (default: {DEFAULT_CACHE})",
    )
    parser.add_argument(
        "--inputs", nargs="+", type=Path,
        help="Existing bags to merge instead of downloading 07_14B",
    )
    args = parser.parse_args(argv)

    inputs = list(args.inputs) if args.inputs else download_shards(args.cache)
    print(f"merging {len(inputs)} bag(s) -> {args.output}")
    counts = merge_bags(inputs, args.output, TOPICS)
    size_mb = args.output.stat().st_size / 1024 / 1024
    for topic in TOPICS:
        print(f"  {topic}: {counts[topic]} messages")
    print(f"wrote {args.output} ({size_mb:.1f} MB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
