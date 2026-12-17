"""Neuroevolution trainer: AI cars learn to steer, accelerate and brake.

The AI car is fully "insulated": it has NO map, NO route and NO knowledge of
roads, lanes or intersections. Its only inputs are its own sensors:
  * 11 distance rays (they hit curbs and cars, with noise)
  * how fast each ray distance is shrinking (radar-like closing speed)
  * its own speed and steering angle
From that alone it must learn to stay on the road and not hit anything.

Knowledge of the world is used only OUTSIDE the car, by the trainer, to judge
it (like a driving examiner): did it leave the road, did it hit a car, how
much new road did it cover.
"""
import math
import random

import numpy as np

from ..core.city import populate_city
from .network import PopulationBrain, random_genomes, next_generation
from .sensors import (RAY_ANGLES, RAY_RANGE, RoadArea, car_corners,
                      corners_to_edges, cast_rays, boxes_overlap)
from .traffic_chaos import TrafficChaos

N_RAYS = len(RAY_ANGLES)
INPUT_NAMES = (
    [f"ray {int(round(math.degrees(a))):+d}°" for a in RAY_ANGLES]
    + [f"closing {int(round(math.degrees(a))):+d}°" for a in RAY_ANGLES]
    + ["own speed", "steering angle"])
OUTPUT_NAMES = ["steering", "gas / brake"]
N_INPUTS = len(INPUT_NAMES)
N_HIDDEN = 16
N_OUTPUTS = len(OUTPUT_NAMES)

# Car (kinematic bicycle model)
CAR_LENGTH = 4.0
WHEELBASE = 2.7        # m between front and rear axle
AXLE_TO_FRONT = 3.5    # m from rear axle to front bumper (2.7 + 0.8 overhang)
MAX_STEER = math.radians(35)
STEER_RATE = math.radians(90)  # how fast the wheels can turn (per second)
MAX_SPEED = 13.9       # m/s (50 km/h, speed limiter)
MAX_ACCEL = 3.0        # m/s^2 full throttle
MAX_BRAKE = 9.0        # m/s^2 full brake (about 1 g, same as traffic)
SKID_ACCEL = 7.0       # m/s^2 sideways: above this the tyres slip

# Sensors
RATE_FRAMES = 15       # closing speed over 15 frames (0.25 s), like radar
RATE_SCALE = 15.0      # m/s that maps to input 1.0

# Judging (trainer only)
EPISODE_TIME = 60.0    # s per generation
STUCK_TIME = 5.0       # s nearly standing still -> out
NO_PROGRESS_TIME = 12.0  # s without reaching new road (e.g. circling) -> out
CELL = 4.0             # m: size of the grid squares used to count new road
# Extra score lost when crashing. 0 on purpose: a crash already ends the run,
# so the car misses all the road it could still have covered. A big penalty
# made the cars learn that standing still is "safest" (tested: worse).
CRASH_PENALTY = 0.0


class Trainer:
    def __init__(self, sim, population=40, n_traffic=24, seed=None, genome=None):
        self.sim = sim
        self.city = sim.city
        self.population = population
        self.n_traffic = n_traffic
        self.rng = np.random.default_rng(seed)
        self.py_rng = random.Random(seed)
        self.road = RoadArea(self.city)
        self.chaos = TrafficChaos(self.py_rng)

        size = PopulationBrain.genome_size(N_INPUTS, N_HIDDEN, N_OUTPUTS)
        genomes = random_genomes(population, size, self.rng)
        if genome is not None and len(genome) == size:
            # Continue from a saved brain: keep it, plus mutated copies of it
            genomes[0] = genome
            genomes[1:population // 2] = genome + self.rng.normal(0, 0.1, (population // 2 - 1, size))
        self.brain = PopulationBrain(N_INPUTS, N_HIDDEN, N_OUTPUTS, genomes)

        self.generation = 1
        self.history = []            # (generation, best, average, crashed share)
        self.best_fitness = -math.inf
        self.best_genome = genomes[0].copy()
        self.start_generation()

    # ------------------------------------------------------------- set-up
    def reset_traffic(self, exclude):
        sim = self.sim
        for seg in sim.segments:
            seg.vehicles.clear()
        sim.vehicles.clear()
        for inter in sim.intersections:
            inter.inside.clear()
            inter.waiting.clear()
            inter.owner = None
        sim.t, sim.frame_count = 0.0, 0
        self.chaos.reset()
        populate_city(sim, n_traffic=self.n_traffic, ego=False,
                      seed=self.py_rng.random(), exclude_lanes=exclude)

    def start_generation(self):
        # All AI cars start at the same spot: the beginning of a random lane,
        # pointing along it. That is the only time the road is used for them.
        lane = self.py_rng.choice(self.city.road_lanes)
        seg = self.sim.segments[lane]
        (x0, y0), (x1, y1) = seg.points[0], seg.points[-1]
        heading = math.atan2(y1 - y0, x1 - x0)
        self.reset_traffic(exclude={lane})

        P = self.population
        fwd = np.array([math.cos(heading), math.sin(heading)])
        self.fronts = np.tile(np.array([x0, y0]) + fwd * (CAR_LENGTH + 1.0), (P, 1))
        self.rear_axle = self.fronts - fwd * AXLE_TO_FRONT
        self.headings = np.full(P, heading)
        self.v = np.zeros(P)
        self.a = np.zeros(P)
        self.steer = np.zeros(P)
        self.alive = np.ones(P, bool)
        self.status = ["driving"] * P
        self.stuck = np.zeros(P)
        self.since_new = np.zeros(P)
        self.visited = [set() for _ in range(P)]
        self.penalty = np.zeros(P)
        self.crashes = []                    # (position, reason) this generation
        self.dists = np.full((P, N_RAYS), RAY_RANGE)
        self.dist_history = [self.dists.copy() for _ in range(RATE_FRAMES)]
        self.closing = np.zeros((P, N_RAYS))
        self.inputs = np.zeros((P, N_INPUTS))
        self.hidden = np.zeros((P, N_HIDDEN))
        self.outputs = np.zeros((P, N_OUTPUTS))

    # ------------------------------------------------------------ helpers
    def traffic_boxes(self):
        sim = self.sim
        cars = [sim.vehicles[vid] for seg in sim.segments for vid in seg.vehicles]
        if not cars:
            return cars, np.zeros((0, 4, 2))
        poses = [sim.vehicle_pose(c) for c in cars]
        fronts = np.array([p[0] for p in poses], dtype=float)
        heads = np.array([p[1] for p in poses])
        return cars, car_corners(fronts, heads, [c.l for c in cars])

    # --------------------------------------------------------------- step
    def update(self):
        sim, dt = self.sim, self.sim.dt
        self.chaos.update(sim, dt)
        sim.update()

        cars, boxes = self.traffic_boxes()
        edges = np.concatenate([self.road.walls, corners_to_edges(boxes)]) if len(cars) else self.road.walls

        # 1. SENSE: rays + closing speed (nothing else!)
        alive = self.alive
        if alive.any():
            self.dists[alive] = cast_rays(self.fronts[alive], self.headings[alive], edges, self.rng)
        oldest = self.dist_history.pop(0)
        self.closing = (oldest - self.dists) / (RATE_FRAMES * dt)
        self.dist_history.append(self.dists.copy())
        self.inputs = np.column_stack([
            self.dists / RAY_RANGE,
            np.clip(self.closing / RATE_SCALE, -1, 1),
            self.v / MAX_SPEED,
            self.steer / MAX_STEER,
        ])

        # 2. THINK: every brain picks a steering angle and gas/brake
        self.outputs, self.hidden = self.brain.forward(self.inputs)
        steer_target = self.outputs[:, 0] * MAX_STEER
        pedal = self.outputs[:, 1]

        # 3. ACT: bicycle-model physics
        live = alive.astype(float)
        step = np.clip(steer_target - self.steer, -STEER_RATE * dt, STEER_RATE * dt)
        self.steer = self.steer + step * live
        self.a = np.where(pedal > 0, pedal * MAX_ACCEL, pedal * MAX_BRAKE)
        self.v = np.clip(self.v + self.a * dt * live, 0, MAX_SPEED)
        yaw_rate = self.v / WHEELBASE * np.tan(self.steer)
        self.headings = self.headings + yaw_rate * dt * live
        fwd = np.stack([np.cos(self.headings), np.sin(self.headings)], axis=1)
        # The rear axle rolls straight ahead; the car pivots around it
        self.rear_axle = self.rear_axle + fwd * (self.v * dt * live)[:, None]
        self.fronts = self.rear_axle + fwd * AXLE_TO_FRONT

        # 4. JUDGE (trainer only)
        self.check_events(cars, boxes, yaw_rate, dt)

        if not self.alive.any() or sim.t >= EPISODE_TIME:
            self.end_generation()

    def run(self, steps):
        for _ in range(steps):
            self.update()

    def kill(self, i, reason):
        self.alive[i] = False
        self.status[i] = reason
        if reason in ("crashed", "off road", "skidded"):
            self.penalty[i] = CRASH_PENALTY
            self.crashes.append((self.fronts[i].copy(), reason))

    def check_events(self, cars, boxes, yaw_rate, dt):
        agent_boxes = car_corners(self.fronts, self.headings, CAR_LENGTH)
        idx = np.flatnonzero(self.alive)
        if len(idx) == 0:
            return

        # Left the road: any corner on a curb / block / outside the city
        off = self.road.off_road(agent_boxes[idx].reshape(-1, 2)).reshape(-1, 4).any(axis=1)
        car_fronts = boxes[:, :2].mean(axis=1) if len(cars) else np.zeros((0, 2))

        for n, i in enumerate(idx):
            if off[n]:
                self.kill(i, "off road")
                continue
            # Turning too sharply for the speed: tyres lose grip
            if abs(self.v[i] * yaw_rate[i]) > SKID_ACCEL:
                self.kill(i, "skidded")
                continue
            # Hit a traffic car (being rear-ended by traffic does not count)
            if len(cars):
                near = np.flatnonzero(np.hypot(*(car_fronts - self.fronts[i]).T) < 8.0)
                fwd = np.array([math.cos(self.headings[i]), math.sin(self.headings[i])])
                centre = self.fronts[i] - fwd * CAR_LENGTH / 2
                hit = False
                for c in near:
                    other = boxes[c]
                    rel = other.mean(axis=0) - centre
                    other_fwd = other[0] - other[3]
                    other_fwd = other_fwd / (np.linalg.norm(other_fwd) + 1e-9)
                    if rel @ fwd < 0 and other_fwd @ fwd > 0.7:
                        continue  # it drove into our back: not our fault
                    if boxes_overlap(agent_boxes[i], other):
                        hit = True
                        break
                if hit:
                    self.kill(i, "crashed")
                    continue
            # Count new road covered
            cell = (int(self.fronts[i, 0] // CELL), int(self.fronts[i, 1] // CELL))
            if cell not in self.visited[i]:
                self.visited[i].add(cell)
                self.since_new[i] = 0.0
            else:
                self.since_new[i] += dt
            self.stuck[i] = self.stuck[i] + dt if self.v[i] < 0.5 else 0.0
            if self.stuck[i] > STUCK_TIME:
                self.kill(i, "stuck")
            elif self.since_new[i] > NO_PROGRESS_TIME:
                self.kill(i, "circling")

    def fitness(self):
        covered = np.array([len(v) for v in self.visited], dtype=float) * CELL
        return covered - self.penalty

    def end_generation(self):
        fit = self.fitness()
        crashed = float(np.mean([st in ("crashed", "off road", "skidded") for st in self.status]))
        self.history.append((self.generation, float(fit.max()), float(fit.mean()), crashed))
        self._last_status = list(self.status)  # how each car's run ended
        best = int(np.argmax(fit))
        if fit[best] > self.best_fitness:
            self.best_fitness = float(fit[best])
            self.best_genome = self.brain.genomes[best].copy()
        self.brain.set_genomes(next_generation(self.brain.genomes, fit, self.rng))
        self.generation += 1
        self.start_generation()

    # ----------------------------------------------------------- queries
    @property
    def t(self):
        return self.sim.t

    def leader(self):
        """Index of the best-scoring agent (preferring ones still driving)."""
        fit = self.fitness()
        if self.alive.any():
            idx = np.flatnonzero(self.alive)
            return int(idx[np.argmax(fit[idx])])
        return int(np.argmax(fit))

    def save_best(self, path):
        np.save(path, self.best_genome)
