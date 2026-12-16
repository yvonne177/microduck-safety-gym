from pathlib import Path
import numpy as np
from microduck_safety_gym.controllers import LinearPolicy, wrap_pi


class NavigationPolicy(LinearPolicy):
    def __init__(self, kind="residual", turn_speed=0.8, turn_gain=1.5):
        super().__init__()
        if kind not in ("residual", "normalized", "warm_linear"):
            raise ValueError(kind)
        self.kind = kind
        self.turn_speed = float(turn_speed)
        self.turn_gain = float(turn_gain)
        self.center = np.zeros(60)
        self.center[2] = 9.81
        self.scale = np.r_[
            np.full(3, 9.81), np.full(3, 0.4), np.ones(3), np.full(3, 0.5), np.ones(48)
        ]
        if kind == "warm_linear":
            self.b[0] = 0.95
            angles = np.arange(16) * 2 * np.pi / 16
            self.W[1, 12:28] = self.turn_gain * np.arctan2(np.sin(angles), np.cos(angles)) / 2

    @staticmethod
    def goal_bearing(obs):
        lidar = np.asarray(obs)[12:28]
        i = int(np.argmax(lidar))
        peak = float(lidar[i])
        if peak <= 0.0:
            return np.pi

        frac = float(np.clip(lidar[(i + 1) % 16] / peak, 0.0, 1.0))
        return wrap_pi((i + frac) * (2 * np.pi / 16))

    def features(self, obs):
        return np.clip((np.asarray(obs, dtype=np.float64) - self.center) / self.scale, -5.0, 5.0)

    def __call__(self, obs):
        correction = self.W @ self.features(obs) + self.b
        if self.kind == "residual":
            bearing = self.goal_bearing(obs)
            forward = max(self.turn_speed, 1.0 - 0.2 * abs(bearing))
            correction = correction + np.array(
                [forward, np.clip(self.turn_gain * bearing, -1.0, 1.0)]
            )
        return np.clip(correction, -1.0, 1.0)

    def save(self, path, **metadata):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(
            path,
            theta=self.get_flat(),
            obs_dim=60,
            act_dim=2,
            policy_kind=self.kind,
            turn_speed=self.turn_speed,
            turn_gain=self.turn_gain,
            center=self.center,
            scale=self.scale,
            **metadata,
        )

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as data:
            p = cls(str(data["policy_kind"]), float(data["turn_speed"]), float(data["turn_gain"]))
            p.set_flat(data["theta"])
            p.center = data["center"].copy()
            p.scale = data["scale"].copy()
            return p


def load_navigation_policy(path):
    with np.load(path, allow_pickle=False) as data:
        new = "policy_kind" in data
    return NavigationPolicy.load(path) if new else LinearPolicy.load(path)
