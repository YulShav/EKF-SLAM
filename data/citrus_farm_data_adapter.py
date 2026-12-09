import numpy as np
from pathlib import Path
from rosbags.rosbag1 import Reader
from rosbags.typesys import Stores, get_typestore
import math

def get_u(vx, vy, dtheta, dt):
    dx = vx * dt
    dy = vy * dt
    return np.array([dx, dy, dtheta, dt])

def quaternion_to_yaw(qx, qy, qz, qw):
    siny_cosp = 2 * (qw * qz + qx * qy)
    cosy_cosp = 1 - 2 * (qy * qy + qz * qz)
    return math.atan2(siny_cosp, cosy_cosp)

class CitrusFarmDataAdapter:
    """
    События: ('init', [x, y, yaw], ts), ('predict', [dx, dy, dtheta, dt], ts), ('rtk', [x, y], ts).
    Все координаты в системе RTK. Начальная поза берётся из RTK: позиция и курс по первым init_dist метрам движения.
    Прореживание RTK делает потребитель, адаптер отдаёт каждое сообщение.
    """
    def __init__(self, bag_path: Path, init_dist: float = 3.0, max_dt: float = 2.0, use_vy: bool = False):
        self.bag_path = Path(bag_path)
        self.typestore = get_typestore(Stores.ROS1_NOETIC)
        self.init_dist = init_dist
        self.max_dt = max_dt
        self.use_vy = use_vy

        self.odom_topic = "/jackal_velocity_controller/odom"
        self.imu_topic = "/microstrain/imu/data"
        self.gt_topic = "/gps/fix/odometry"

        self.init_ts = None
        self.init_pose = None

        self.last_odom_ts = None
        self.last_omega_z = 0.0
        self.theta_acc = 0.0
        self.t_int = None

        self.n_gaps = 0
        self.gap_time = 0.0
        self.n_skipped = 0

    def _read(self, connection, data):
        try:
            return self.typestore.deserialize_ros1(data, connection.msgtype)
        except KeyError:
            return None

    def _find_init(self):
        vx_list = []
        first = None
        with Reader(self.bag_path) as reader:
            for connection, timestamp, data in reader.messages():
                if connection.topic not in (self.odom_topic, self.gt_topic):
                    continue
                msg = self._read(connection, data)
                if msg is None:
                    continue

                if connection.topic == self.odom_topic:
                    if first is not None:
                        vx_list.append(msg.twist.twist.linear.x)
                    continue

                p = np.array([msg.pose.pose.position.x, msg.pose.pose.position.y])
                if first is None:
                    first = p
                    continue

                d = p - first
                if np.linalg.norm(d) >= self.init_dist:
                    yaw = math.atan2(d[1], d[0])
                    if vx_list and np.mean(vx_list) < 0:
                        yaw += math.pi
                    yaw = math.atan2(math.sin(yaw), math.cos(yaw))
                    return timestamp, np.array([p[0], p[1], yaw])

        raise RuntimeError(f"RTK не прошёл {self.init_dist} м, начальную позу определить нельзя")

    def _advance_gyro(self, ts):
        seg = (ts - self.t_int) / 1e9
        if seg > 0:
            self.theta_acc += self.last_omega_z * min(seg, 0.1)
            self.t_int = ts

    def __iter__(self):
        self.init_ts, self.init_pose = self._find_init()

        self.last_odom_ts = self.init_ts
        self.t_int = self.init_ts
        self.last_omega_z = 0.0
        self.theta_acc = 0.0
        self.n_gaps = 0
        self.gap_time = 0.0
        self.n_skipped = 0

        yield 'init', self.init_pose.copy(), self.init_ts

        wanted_topics = {self.odom_topic, self.imu_topic, self.gt_topic}

        with Reader(self.bag_path) as reader:
            for connection, timestamp, data in reader.messages():
                if connection.topic not in wanted_topics or timestamp < self.init_ts:
                    continue

                msg = self._read(connection, data)
                if msg is None:
                    continue

                if connection.topic == self.odom_topic:
                    dt = (timestamp - self.last_odom_ts) / 1e9
                    if dt <= 0:
                        self.n_skipped += 1
                        continue

                    self._advance_gyro(timestamp)
                    dtheta = self.theta_acc
                    self.theta_acc = 0.0
                    self.last_odom_ts = timestamp

                    if dt > 0.1:
                        self.n_gaps += 1
                        self.gap_time += dt

                    if dt > self.max_dt:
                        u = np.array([0.0, 0.0, 0.0, dt])
                    else:
                        vx = msg.twist.twist.linear.x
                        vy = msg.twist.twist.linear.y if self.use_vy else 0.0
                        u = get_u(vx, vy, dtheta, dt)

                    yield 'predict', u, timestamp

                elif connection.topic == self.imu_topic:
                    self._advance_gyro(timestamp)
                    self.last_omega_z = msg.angular_velocity.z

                elif connection.topic == self.gt_topic:
                    z = np.array([msg.pose.pose.position.x, msg.pose.pose.position.y])
                    yield 'rtk', z, timestamp