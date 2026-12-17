"""RaceEnv: the driving simulator that models are trained in.

Works like a standard RL environment (Gym style), but for many cars at once:

    obs = env.reset(n_cars)                 # (n_cars, n_obs)
    obs, rewards, dones, info = env.step(actions)   # actions (n_cars, 2) in [-1, 1]

actions[:, 0] = steering (-1 full left, +1 full right)
actions[:, 1] = pedal    (-1 full brake, +1 full gas)

The car's only view of the world is ONE camera in its grill, looking forward
(100 degrees wide). Per image column it measures the distance to the first
thing it sees (a depth camera) and how fast that distance shrinks. It cannot
see beside or behind itself. Besides that it only knows its own speed and
steering angle (speedometer / steering wheel). It never gets the track shape,
its position, or information about other cars. Track edges are 1 m high
walls; touching one is a crash. Rewards = metres of track progress this step.
All cars are ghosts to each other (they cannot collide with each other).
"""
import math
from dataclasses import dataclass

import numpy as np

from ..ai.sensors import car_corners, corners_to_edges, cast_rays, boxes_overlap
from .start_grid import start_pose, slot_s, GRID_SLOTS, SLOT_GAP

# The grill camera
CAMERA_FOV_DEG = 100.0       # horizontal field of view
CAMERA_COLUMNS = 21          # depth measurements across the image (every 5 degrees)
CAMERA_HEIGHT = 0.6          # m above the road (grill); every object is taller
RAY_ANGLES = np.radians(np.linspace(-CAMERA_FOV_DEG / 2, CAMERA_FOV_DEG / 2, CAMERA_COLUMNS))
RAY_RANGE = 80.0             # m the camera can measure
N_RAYS = len(RAY_ANGLES)

# Heights of things in the world (used by the 3D camera view)
WALL_HEIGHT = 1.0
CAR_HEIGHT = 1.45
CONE_HEIGHT = 0.9
BARRIER_HEIGHT = 1.0

OBS_NAMES = ([f"depth {int(round(math.degrees(a))):+d}°" for a in RAY_ANGLES]
             + [f"closing {int(round(math.degrees(a))):+d}°" for a in RAY_ANGLES]
             + ["own speed", "steering angle"])
ACTION_NAMES = ["steering", "gas / brake"]


@dataclass
class EnvConfig:
    max_time: float = 120.0      # s per iteration
    laps: int = 1                # a car has finished after this many laps
    time_bonus: float = 10.0     # score per second a finisher is faster than max_time
    n_obstacles: int = 0         # cones / barriers on the track
    n_traffic: int = 0           # slow random cars on the track
    max_speed: float = 30.0      # m/s (108 km/h)
    max_accel: float = 4.0       # m/s^2
    max_brake: float = 9.0       # m/s^2
    grip: float = 9.0            # m/s^2 sideways before the tyres slide
    max_steer_deg: float = 35.0
    steer_rate_deg: float = 120.0  # how fast the wheels turn, deg/s
    sensor_noise: float = 0.2    # m
    pace_window: float = 5.0     # s: every window a car must cover ...
    min_pace: float = 8.0        # ... at least this many metres, else "too slow"
    seed: int = 0                # obstacle / traffic layout


CAR_LENGTH, CAR_WIDTH = 4.0, 1.8
WHEELBASE, AXLE_TO_FRONT = 2.7, 3.5
RATE_FRAMES = 15
START_S = slot_s(0)      # where the cars start: pole position, just behind the line (s = 0)
CRASH_REASONS = ("hit wall", "crashed")


class TrackTraffic:
    """Slow cars driving around the track in two lanes, unpredictably."""

    def __init__(self, track, n, rng):
        self.track, self.rng, self.n = track, rng, n
        self.s = 70 + np.sort(rng.uniform(0, track.length - 100, n))
        self.lane = rng.choice([-1.0, 1.0], n) * track.width / 4
        self.v = rng.uniform(4, 9, n)
        self.target = self.v.copy()
        self.until = np.zeros(n)

    def update(self, t, dt):
        if not self.n:
            return
        rng = self.rng
        change = t >= self.until
        k = int(change.sum())
        if k:
            r = rng.random(k)
            # 10% sudden stop, otherwise a new random cruising speed
            stop = r < 0.1
            self.target[change] = np.where(stop, 0.0, rng.uniform(3, 10, k))
            self.until[change] = t + np.where(stop, rng.uniform(1, 3, k), rng.uniform(2, 7, k))
        # Do not drive into the car ahead in the same lane
        L = self.track.length
        for i in range(self.n):
            ahead = np.mod(self.s - self.s[i], L)
            same = (np.abs(self.lane - self.lane[i]) < 1) & (ahead > 0) & (ahead < 12)
            if same.any():
                self.target[i] = min(self.target[i], self.v[same].min() * 0.9)
        a = np.clip(self.target - self.v, -7, 2)
        self.v = np.maximum(self.v + a * dt, 0)
        self.s = self.s + self.v * dt

    def poses(self):
        """Front-bumper points (n, 2) and headings (n,) of the traffic cars."""
        if not self.n:
            return np.zeros((0, 2)), np.zeros(0)
        return self.track.pose_at(self.s, self.lane)

    def boxes(self):
        if not self.n:
            return np.zeros((0, 4, 2))
        fronts, heads = self.poses()
        return car_corners(fronts, heads, CAR_LENGTH)


class RaceEnv:
    obs_names = OBS_NAMES
    action_names = ACTION_NAMES
    n_obs = len(OBS_NAMES)
    n_actions = 2
    dt = 1 / 60

    def __init__(self, track, config=None):
        self.track = track
        self.cfg = config or EnvConfig()
        self.place_obstacles()
        self.n = 0
        self.t = 0.0
        self.frame_count = 0

    # ---------------------------------------------------------------- set-up
    def place_obstacles(self):
        rng = np.random.default_rng(self.cfg.seed + 1000)
        tr, boxes, kinds = self.track, [], []
        for _ in range(self.cfg.n_obstacles):
            s = rng.uniform(60, tr.length + START_S - GRID_SLOTS * SLOT_GAP)   # not on the grid
            lateral = rng.uniform(-1, 1) * (tr.width / 2 - 1.5)
            (p,), (h,) = tr.pose_at(np.array([s]), np.array([lateral]))
            if rng.random() < 0.5:
                kind, length, width = "cone", 0.7, 0.7
            else:
                kind, length, width = "barrier", 2.5, 0.8
            front = p + np.array([math.cos(h), math.sin(h)]) * length / 2
            boxes.append(car_corners(front, h, length, width)[0])
            kinds.append(kind)
        self.obstacles = np.array(boxes).reshape(-1, 4, 2)
        self.obstacle_kinds = kinds
        self.obstacle_edges = corners_to_edges(self.obstacles) if len(boxes) else np.zeros((0, 4))
        self.obstacle_centres = self.obstacles.mean(axis=1) if len(boxes) else np.zeros((0, 2))

    def reset(self, n_cars):
        cfg, tr = self.cfg, self.track
        self.n = n = n_cars
        self.t, self.frame_count = 0.0, 0
        self.rng = np.random.default_rng(cfg.seed)
        self.traffic = TrackTraffic(tr, cfg.n_traffic, np.random.default_rng(cfg.seed + 7))

        front, h = start_pose(tr)
        fwd = np.array([math.cos(h), math.sin(h)])
        self.fronts = np.tile(front, (n, 1))
        self.rear_axle = self.fronts - fwd * AXLE_TO_FRONT
        self.headings = np.full(n, h)
        self.v = np.zeros(n)
        self.a = np.zeros(n)
        self.steer = np.zeros(n)
        self.alive = np.ones(n, bool)
        self.sliding = np.zeros(n, bool)
        self.status = ["driving"] * n
        self.crashes = []

        idx, _ = tr.locate(self.fronts)
        self.track_idx = idx
        # Progress = metres past the start/finish line. Cars start a little behind
        # it (negative); best_progress only counts from the line, so a lap (and the
        # finish) is exactly when the front bumper reaches the line again.
        self.progress = np.full(n, START_S)
        self.best_progress = np.zeros(n)
        self.pace_checkpoint = np.zeros(n)     # best_progress at the last pace check
        self.next_pace_check = cfg.pace_window
        self.lap_times = [[] for _ in range(n)]
        self.finish_time = np.full(n, np.nan)

        self.dists = np.full((n, N_RAYS), RAY_RANGE)
        self.dist_history = [self.dists.copy() for _ in range(RATE_FRAMES)]
        self.sense()
        return self.observe()

    # ---------------------------------------------------------------- sensing
    def dynamic_boxes(self):
        return self.traffic.boxes()

    def sense(self):
        boxes = self.dynamic_boxes()
        extra = np.concatenate([self.obstacle_edges, corners_to_edges(boxes)]) if len(boxes) \
            else self.obstacle_edges
        for i in np.flatnonzero(self.alive):
            edges = self.track.walls_near(self.fronts[i], RAY_RANGE)
            if len(extra):
                near = np.hypot(extra[:, 0] - self.fronts[i, 0], extra[:, 1] - self.fronts[i, 1]) < RAY_RANGE + 3
                edges = np.concatenate([edges, extra[near]])
            if len(edges):
                self.dists[i] = cast_rays(self.fronts[i:i + 1], self.headings[i:i + 1], edges,
                                          angles=RAY_ANGLES, max_range=RAY_RANGE)[0]
            else:
                self.dists[i] = RAY_RANGE
        if self.cfg.sensor_noise > 0:
            self.dists = np.clip(self.dists + self.rng.normal(0, self.cfg.sensor_noise, self.dists.shape),
                                 0, RAY_RANGE)
        oldest = self.dist_history.pop(0)
        self.closing = (oldest - self.dists) / (RATE_FRAMES * self.dt)
        self.dist_history.append(self.dists.copy())
        return boxes

    def observe(self):
        cfg = self.cfg
        return np.column_stack([
            self.dists / RAY_RANGE,
            np.clip(self.closing / cfg.max_speed, -1, 1),
            self.v / cfg.max_speed,
            self.steer / math.radians(cfg.max_steer_deg),
        ])

    # ------------------------------------------------------------------ step
    def step(self, actions):
        cfg, dt = self.cfg, self.dt
        actions = np.nan_to_num(np.asarray(actions, dtype=float).reshape(self.n, 2))
        actions = np.clip(actions, -1, 1)
        live = self.alive.astype(float)

        # Physics: kinematic bicycle model
        max_steer = math.radians(cfg.max_steer_deg)
        rate = math.radians(cfg.steer_rate_deg) * dt
        self.steer += np.clip(actions[:, 0] * max_steer - self.steer, -rate, rate) * live
        pedal = actions[:, 1]
        self.a = np.where(pedal > 0, pedal * cfg.max_accel, pedal * cfg.max_brake)
        self.v = np.clip(self.v + self.a * dt * live, 0, cfg.max_speed)
        # Tyre grip: the car cannot turn sharper than the grip allows. Asking for
        # more makes it slide: it turns less than the wheels point (understeer,
        # runs wide) and scrubs off speed.
        wanted_yaw = self.v / WHEELBASE * np.tan(self.steer)
        max_yaw = cfg.grip / np.maximum(self.v, 0.1)
        yaw_rate = np.clip(wanted_yaw, -max_yaw, max_yaw)
        slip = np.maximum(np.abs(wanted_yaw) / max_yaw - 1, 0)
        self.sliding = (slip > 0.05) & self.alive
        self.v = np.maximum(self.v - np.minimum(slip, 1) * 4.0 * dt * live, 0)
        self.headings += yaw_rate * dt * live
        fwd = np.stack([np.cos(self.headings), np.sin(self.headings)], axis=1)
        self.rear_axle += fwd * (self.v * dt * live)[:, None]
        self.fronts = self.rear_axle + fwd * AXLE_TO_FRONT

        self.traffic.update(self.t, dt)
        self.t += dt
        self.frame_count += 1

        # Progress along the track (handles wrapping at the start line)
        before = self.progress.copy()
        idx, _ = self.track.locate(self.fronts)
        d = self.track.s[idx] - self.track.s[self.track_idx]
        L = self.track.length
        d = np.where(d > L / 2, d - L, np.where(d < -L / 2, d + L, d))
        self.progress += d * live
        self.track_idx = np.where(self.alive, idx, self.track_idx)

        boxes = self.sense()
        self.judge(yaw_rate, boxes)

        rewards = (self.progress - before) * live
        dones = ~self.alive
        info = {"status": list(self.status), "progress": self.best_progress.copy()}
        return self.observe(), rewards, dones, info

    def kill(self, i, reason):
        self.alive[i] = False
        self.status[i] = reason
        if reason in CRASH_REASONS:
            self.crashes.append((self.fronts[i].copy(), reason))

    def judge(self, yaw_rate, boxes):
        cfg, dt = self.cfg, self.dt
        idx = np.flatnonzero(self.alive)
        if not len(idx):
            return
        corners = car_corners(self.fronts[idx], self.headings[idx], CAR_LENGTH, CAR_WIDTH)
        _, lateral = self.track.locate(corners.reshape(-1, 2))
        off = (np.abs(lateral) > self.track.width / 2).reshape(-1, 4).any(axis=1)

        solid = np.concatenate([self.obstacles, boxes]) if len(boxes) else self.obstacles
        centres = solid.mean(axis=1) if len(solid) else np.zeros((0, 2))
        n_obst = len(self.obstacles)

        for k, i in enumerate(idx):
            if off[k]:
                self.kill(i, "hit wall"); continue
            if len(solid):
                near = np.flatnonzero(np.hypot(*(centres - self.fronts[i]).T) < 7)
                fwd = np.array([math.cos(self.headings[i]), math.sin(self.headings[i])])
                hit = False
                for c in near:
                    if c >= n_obst:  # a traffic car hitting our back is not our fault
                        rel = centres[c] - (self.fronts[i] - fwd * CAR_LENGTH / 2)
                        ofwd = solid[c][0] - solid[c][3]
                        ofwd = ofwd / (np.linalg.norm(ofwd) + 1e-9)
                        if rel @ fwd < 0 and ofwd @ fwd > 0.7:
                            continue
                    if boxes_overlap(corners[k], solid[c]):
                        hit = True; break
                if hit:
                    self.kill(i, "crashed"); continue

            # Progress bookkeeping: laps and the finish line
            if self.progress[i] > self.best_progress[i]:
                laps_before = int(self.best_progress[i] // self.track.length)
                self.best_progress[i] = self.progress[i]
                if int(self.best_progress[i] // self.track.length) > laps_before:
                    self.lap_times[i].append(self.t)
                    if len(self.lap_times[i]) >= cfg.laps:
                        self.finish_time[i] = self.t
                        self.kill(i, "finished"); continue

        # Minimum pace: crawling, standing still or driving backwards -> out
        if self.t >= self.next_pace_check:
            self.next_pace_check += cfg.pace_window
            for i in np.flatnonzero(self.alive):
                if self.best_progress[i] - self.pace_checkpoint[i] < cfg.min_pace:
                    self.kill(i, "too slow")
            self.pace_checkpoint = self.best_progress.copy()

    # --------------------------------------------------------------- results
    @property
    def done(self):
        return not self.alive.any() or self.t >= self.cfg.max_time

    def scores(self):
        """Score per car.

        Not finished: metres of track covered.
        Finished:     full race distance + time_bonus for every second faster
                      than max_time, so a faster lap always scores higher.
        """
        cfg = self.cfg
        score = self.best_progress.copy()
        done = ~np.isnan(self.finish_time)
        race = cfg.laps * self.track.length
        score[done] = race + cfg.time_bonus * (cfg.max_time - self.finish_time[done])
        return score

    def best_lap(self, i):
        times = [0.0] + self.lap_times[i]
        laps = np.diff(times)
        return float(laps.min()) if len(laps) else None
