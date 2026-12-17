"""Follow the Gap: a hand-written driver that does NOT learn.

A useful baseline: if your learning model cannot beat these few lines of
rules after many iterations, something is wrong. It only uses the grill
camera's depth columns, just like the learning models. Rules:
  * steer towards where the camera sees the most free space,
  * push away from whichever image edge shows a wall closer,
  * only go as fast as lets you stop within the free distance ahead,
    and as fast as the current steering allows without sliding.
"""
import numpy as np

from trafficSimulator.racing.model_api import DrivingModel
from trafficSimulator.racing.env import RAY_ANGLES, RAY_RANGE, N_RAYS

MAX_SPEED = 30.0     # m/s (what speed value 1.0 means)
MAX_STEER = np.radians(35)
WHEELBASE = 2.7
GRIP = 9.0           # m/s^2


class FollowTheGap(DrivingModel):
    name = "Follow the Gap (hand-coded, no learning)"
    description = "Rules: steer to the open space, keep off the walls, brake for short sight lines."

    CAUTION = 0.6    # 1 = use all grip, lower = drive more carefully

    def act(self, obs, alive):
        depth = obs[:, :N_RAYS]               # 0 = touching, 1 = free for 80 m
        speed = obs[:, 2 * N_RAYS] * MAX_SPEED
        steer_now = obs[:, 2 * N_RAYS + 1] * MAX_STEER

        # Where is the open road? Weighted average of the column angles
        w = depth ** 4
        target = (w * RAY_ANGLES).sum(axis=1) / (w.sum(axis=1) + 1e-9)
        # Walls push you away: the closer the wall at an image edge, the harder
        edge = max(1, N_RAYS // 6)            # outer columns on each side
        left = RAY_RANGE * depth[:, :edge].min(axis=1)
        right = RAY_RANGE * depth[:, -edge:].min(axis=1)
        push = 1 / np.maximum(left, 0.5) - 1 / np.maximum(right, 0.5)
        steer = np.clip(0.8 * target / MAX_STEER + 4.0 * push, -1, 1)

        # How fast is safe? Stop within the free distance straight ahead ...
        mid = N_RAYS // 2
        ahead = RAY_RANGE * depth[:, mid - 1:mid + 2].min(axis=1)
        v_stop = np.sqrt(2 * 6.0 * np.maximum(ahead - 4, 0))
        # ... and corner within the tyre grip
        angle = np.maximum(np.abs(steer_now), np.abs(steer) * MAX_STEER)
        v_turn = np.sqrt(self.CAUTION * GRIP * WHEELBASE / np.maximum(np.tan(angle), 1e-3))
        pedal = np.clip((np.minimum(v_stop, v_turn) - speed) * 0.5, -1, 1)
        return np.column_stack([steer, pedal])
