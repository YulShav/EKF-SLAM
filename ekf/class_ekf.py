import numpy as np


def wrap_angle(a):
    return np.arctan2(np.sin(a), np.cos(a))


class EKF:
    def __init__(self, q_density=None, r_xy=None, p0=None):
        """
        q_density = [q_long, q_lat, q_yaw] - спектральные плотности шума управления в осях тела
                    (м^2/с, м^2/с, рад^2/с). Если задано и в predict передан dt,
                    используется Q_d = G_u diag(q) G_u^T dt. Иначе - старый Q на вызов.
        r_xy      - СКО RTK по x и y, м (R_xy = r_xy^2 * I)
        p0        - диагональ начальной ковариации (3 числа)
        """
        self.x = np.zeros(3)  # [x, y, theta]
        self.P = np.eye(3) * 0.1
        self.Q = np.eye(3) * 0.05
        self.Q[2, 2] = 0.01
        self.R = np.eye(3) * 0.3

        self.q_density = None if q_density is None else np.asarray(q_density, dtype=float)
        if r_xy is not None:
            self.R[:2, :2] = np.eye(2) * r_xy ** 2
        if p0 is not None:
            self.P = np.diag(np.asarray(p0, dtype=float))

    def predict(self, u, dt=None):
        """
        u = [dx, dy, dtheta] или [dx, dy, dtheta, dt] - приращения в осях тела
        """
        u = np.asarray(u, dtype=float).ravel()
        if len(u) == 4:
            dt = u[3]
            u = u[:3]
        dx, dy, dtheta = u
        theta = self.x[2]
        cos_t = np.cos(theta)
        sin_t = np.sin(theta)

        self.x[0] += dx * cos_t - dy * sin_t
        self.x[1] += dx * sin_t + dy * cos_t
        self.x[2] = wrap_angle(self.x[2] + dtheta)

        A = np.array([
            [1, 0, -dx * sin_t - dy * cos_t],
            [0, 1,  dx * cos_t - dy * sin_t],
            [0, 0, 1]
        ])

        if self.q_density is not None and dt is not None:
            G = np.array([
                [cos_t, -sin_t, 0],
                [sin_t,  cos_t, 0],
                [0, 0, 1]
            ])
            Qd = G @ np.diag(self.q_density * dt) @ G.T
        else:
            Qd = self.Q

        self.P = A @ self.P @ A.T + Qd

    def update_pos(self, z, gate=None, force=False):
        """
        Коррекция по позиции (x, y). Возвращает словарь:
        accepted, nis, innov, K (3x2, None если отклонено)
        gate - порог на NIS = y^T S^-1 y (например chi2.ppf(0.99, 2))
        force - принять обновление даже если NIS выше порога
        """
        z = np.asarray(z, dtype=float).ravel()[:2]
        H = np.array([[1.0, 0.0, 0.0],
                      [0.0, 1.0, 0.0]])
        R = self.R[:2, :2]

        y = z - H @ self.x
        S = H @ self.P @ H.T + R
        nis = float(y @ np.linalg.solve(S, y))

        info = {'accepted': True, 'nis': nis, 'innov': y, 'K': None}
        if gate is not None and nis > gate and not force:
            info['accepted'] = False
            return info

        K = np.linalg.solve(S, H @ self.P).T
        self.x = self.x + K @ y
        self.x[2] = wrap_angle(self.x[2])

        I_KH = np.eye(3) - K @ H
        self.P = I_KH @ self.P @ I_KH.T + K @ R @ K.T
        self.P = 0.5 * (self.P + self.P.T)

        info['K'] = K
        return info

    def update(self, z):
        z = np.array(z).flatten()
        if len(z) == 2:
            z = np.array([z[0], z[1], self.x[2]])

        H = np.eye(3)
        y = z - self.x
        y[2] = np.arctan2(np.sin(y[2]), np.cos(y[2]))

        S = H @ self.P @ H.T + self.R
        K = self.P @ H.T @ np.linalg.inv(S)

        self.x = self.x + K @ y
        self.x[2] = np.arctan2(np.sin(self.x[2]), np.cos(self.x[2]))
        self.P = (np.eye(3) - K @ H) @ self.P

    def set_pose(self, x, P=None):
        x = np.array(x, dtype=float).flatten()
        if len(x) == 2:
            self.x = np.array([x[0], x[1], 0.0])
        else:
            self.x = x
        self.x[2] = np.arctan2(np.sin(self.x[2]), np.cos(self.x[2]))
        if P is not None:
            P = np.asarray(P, dtype=float)
            self.P = np.diag(P) if P.ndim == 1 else P.copy()