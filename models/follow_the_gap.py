"""Follow the Gap: a hand-written driver that does NOT learn.

A useful baseline: if your learning model cannot beat these few lines of
rules after many iterations, something is wrong. Rules:
  * steer towards where the rays see the most free space (weighted average),
  * push away from whichever side wall is closer,
  * only go as fast as lets you stop within the free distance ahead,
    and as fast as the current steering allows without skidding.
"""
import numpy as np

from trafficSimulator.racing.model_api import DrivingModel

RAY_RANGE = 80.0     # m (what obs value 1.0 means)
MAX_SPEED = 30.0     # m/s (what speed value 1.0 means)
MAX_STEER = np.radians(35)
WHEELBASE = 2.7
GRIP = 9.0           # m/s^2


class FollowTheGap(DrivingModel):
    name = "Follow the Gap (hand-coded, no learning)"
    description = "Rules: steer to the open space, keep off the walls, brake for short sight lines."

    CAUTION = 0.6    # 1 = use all grip, lower = drive more carefully

    def setup(self, n_obs, n_actions, obs_names, action_names):
        self.angles = np.radians([-90, -60, -40, -25, -12, 0, 12, 25, 40, 60, 90])

    def act(self, obs, alive):
        rays = obs[:, :11]                   # 0 = touching, 1 = free for 80 m
        speed = obs[:, 22] * MAX_SPEED
        steer_now = obs[:, 23] * MAX_STEER

        # Where is the open road? Weighted average of the forward ray angles
        fwd = np.abs(self.angles) <= np.radians(60)
        w = rays[:, fwd] ** 4
        target = (w * self.angles[fwd]).sum(axis=1) / (w.sum(axis=1) + 1e-9)
        # Walls push you away: the closer a side wall, the harder (1 / distance)
        left = RAY_RANGE * rays[:, 0:3].min(axis=1)     # -90, -60, -40 degrees
        right = RAY_RANGE * rays[:, 8:11].min(axis=1)   # +40, +60, +90 degrees
        push = 1 / np.maximum(left, 0.5) - 1 / np.maximum(right, 0.5)
        steer = np.clip(0.8 * target / MAX_STEER + 3.0 * push, -1, 1)

        # How fast is safe? Stop within the free distance ahead ...
        ahead = RAY_RANGE * rays[:, 4:7].min(axis=1)
        v_stop = np.sqrt(2 * 6.0 * np.maximum(ahead - 4, 0))
        # ... and corner within the tyre grip
        tan = np.maximum(np.abs(np.tan(np.maximum(np.abs(steer_now), np.abs(steer) * MAX_STEER))), 1e-3)
        v_turn = np.sqrt(self.CAUTION * GRIP * WHEELBASE / tan)
        wanted = np.minimum(v_stop, v_turn)
        pedal = np.clip((wanted - speed) * 0.5, -1, 1)
        return np.column_stack([steer, pedal])
