"""Builds a city grid (intersections connected by two-way streets) in a Simulation.

Coordinates are in metres with y pointing DOWN (screen convention), so a
right turn is clockwise on screen. Traffic drives on the right.
"""
import math
import random

from .intersection import Intersection
from .vehicle import Vehicle

# Directions as unit vectors: east, south, west, north (y down)
DIRECTIONS = [(1, 0), (0, 1), (-1, 0), (0, -1)]

STRAIGHT_WEIGHT = 2   # at an intersection, straight is twice as likely as a turn
LATERAL_ACCEL = 2.5   # m/s^2 comfortable sideways acceleration when cornering
CITY_SPEED = 13.9     # m/s (50 km/h)


def _right_of(d):
    """Unit vector pointing to the driver's right when driving in direction d."""
    return (-d[1], d[0])


def _add(p, d, s=1.0):
    return (p[0] + d[0] * s, p[1] + d[1] * s)


class CityMap:
    """Everything the visualizer needs to draw the city (no simulation logic)."""

    def __init__(self, rows, cols, block, lane_width, half, sidewalk):
        self.rows = rows
        self.cols = cols
        self.block = block            # distance between intersection centres
        self.lane_width = lane_width
        self.road_half = lane_width   # one lane each way -> half road width = 1 lane
        self.half = half              # half size of the intersection box
        self.sidewalk = sidewalk
        self.nodes = {}               # (row, col) -> (x, y) intersection centre
        self.streets = []             # (pos_a, pos_b) street between two nodes
        self.blocks = []              # (x0, y0, x1, y1, kind) area between streets
        self.road_lanes = []          # segment indices of the normal road lanes

    @property
    def bounds(self):
        xs = [p[0] for p in self.nodes.values()]
        ys = [p[1] for p in self.nodes.values()]
        return min(xs), min(ys), max(xs), max(ys)


def build_city_grid(sim, rows=4, cols=4, block=80.0, lane_width=3.5,
                    half=8.0, sidewalk=3.0, park_chance=0.25, seed=None):
    """Create a rows x cols grid of intersections in `sim` and return a CityMap."""
    rng = random.Random(seed)
    city = CityMap(rows, cols, block, lane_width, half, sidewalk)

    # 1. Intersection centres, with the whole grid centred on (0, 0)
    for r in range(rows):
        for c in range(cols):
            city.nodes[(r, c)] = ((c - (cols - 1) / 2) * block,
                                  (r - (rows - 1) / 2) * block)

    intersections = {n: Intersection(p) for n, p in city.nodes.items()}
    sim.intersections.extend(intersections.values())

    # 2. Road lanes: one per direction between each pair of neighbours
    lanes = {}  # (node_a, node_b) -> segment index of the lane a -> b
    for a, pa in city.nodes.items():
        for d in DIRECTIONS:
            b = (a[0] + d[1], a[1] + d[0])
            if b not in city.nodes:
                continue
            pb = city.nodes[b]
            off = _right_of(d)
            start = _add(_add(pa, d, half), off, lane_width / 2)
            end = _add(_add(pb, d, -half), off, lane_width / 2)
            sim.create_segment(start, end)
            idx = len(sim.segments) - 1
            seg = sim.segments[idx]
            seg.kind = "road"
            seg.approach_to = intersections[b]  # this lane ends at intersection b
            lanes[(a, b)] = idx
            city.road_lanes.append(idx)
            if a < b:
                city.streets.append((pa, pb))

    # 3. Movements inside each intersection (no U-turns)
    for (m, n), lane_in in lanes.items():
        pn = city.nodes[n]
        d_in = (n[1] - m[1], n[0] - m[0])
        p_in = sim.segments[lane_in].points[-1]
        sim.next_segments.setdefault(lane_in, [])

        for k_dir in DIRECTIONS:
            k = (n[0] + k_dir[1], n[1] + k_dir[0])
            if k == m or (n, k) not in lanes:
                continue
            lane_out = lanes[(n, k)]
            p_out = sim.segments[lane_out].points[0]

            if k_dir == d_in:
                sim.create_segment(p_in, p_out)
                maneuver, limit, weight = "straight", None, STRAIGHT_WEIGHT
                radius = math.inf
            else:
                # Control point = where the incoming and outgoing lane lines cross
                if d_in[1] == 0:
                    control = (p_out[0], p_in[1])
                else:
                    control = (p_in[0], p_out[1])
                sim.create_quadratic_bezier_curve(p_in, control, p_out)
                cross = d_in[0] * k_dir[1] - d_in[1] * k_dir[0]
                maneuver = "right" if cross > 0 else "left"
                radius = math.dist(p_in, control)
                limit = math.sqrt(LATERAL_ACCEL * radius)
                weight = 1

            turn = len(sim.segments) - 1
            seg = sim.segments[turn]
            seg.kind = "turn"
            seg.maneuver = maneuver
            seg.speed_limit = limit
            seg.radius = radius
            seg.intersection = intersections[n]
            sim.next_segments[lane_in].append((turn, weight))
            sim.next_segments[turn] = [(lane_out, 1)]

    # 4. City blocks between the streets (buildings or parks), for drawing
    for r in range(rows - 1):
        for c in range(cols - 1):
            x0, y0 = city.nodes[(r, c)]
            x1, y1 = city.nodes[(r + 1, c + 1)]
            kind = "park" if rng.random() < park_chance else "building"
            city.blocks.append((x0, y0, x1, y1, kind))

    sim.city = city
    return city


def populate_city(sim, n_traffic=14, ego=True, min_gap=15.0, seed=None, exclude_lanes=()):
    """Place the ego car and AI traffic on random road lanes."""
    rng = random.Random(seed)
    city = sim.city
    placements = {}  # lane -> list of (x, config)
    lanes = [l for l in city.road_lanes if l not in exclude_lanes]

    def place(config):
        for _ in range(200):
            lane = rng.choice(lanes)
            length = sim.segments[lane].length
            x = rng.uniform(2.0, length - 25.0)
            taken = placements.get(lane, [])
            if all(abs(x - other) > min_gap for other, _ in taken):
                placements.setdefault(lane, []).append((x, config))
                return
        # City is full: skip this car

    if ego:
        place({"is_ego": True, "v_max": CITY_SPEED})
    for _ in range(n_traffic):
        place({
            "v_max": rng.uniform(0.8, 1.0) * CITY_SPEED,  # some drivers are slower
            "T": rng.uniform(1.0, 1.6),                   # preferred time gap (s)
        })

    # Add front-most first: segment.vehicles[0] must be the lead vehicle
    for lane, cars in placements.items():
        for x, config in sorted(cars, key=lambda c: -c[0]):
            veh = Vehicle({**config, "path": [lane], "x": x, "v": 0.0})
            sim.add_vehicle(veh)
            if config.get("is_ego"):
                sim.ego = veh
