"""Ray-cast distance sensors (a simple lidar model) and collision helpers.

Each ray starts at the car's front bumper and returns the distance to the
first edge it crosses: other cars and curbs. City blocks are solid, so the
car cannot see around corners. Every reading gets a little noise.
The car is NOT told what it hit (curb or car): only how far away it is.
"""
import math

import numpy as np

RAY_ANGLES = np.radians([-90, -60, -40, -25, -12, 0, 12, 25, 40, 60, 90])
RAY_RANGE = 50.0     # m
NOISE_STD = 0.2      # m, standard deviation of the sensor noise
CAR_WIDTH = 1.8


def rounded_rect_points(x0, y0, x1, y1, r, steps=3):
    """Corner points of a rectangle with rounded corners (closed loop)."""
    r = max(0.0, min(r, (x1 - x0) / 2, (y1 - y0) / 2))
    pts = []
    for cx, cy, start in ((x1 - r, y1 - r, 0), (x0 + r, y1 - r, 90),
                          (x0 + r, y0 + r, 180), (x1 - r, y0 + r, 270)):
        for k in range(steps + 1):
            a = math.radians(start + 90 * k / steps)
            pts.append((cx + r * math.cos(a), cy + r * math.sin(a)))
    return pts


def loop_edges(pts):
    return [(*pts[i], *pts[(i + 1) % len(pts)]) for i in range(len(pts))]


class RoadArea:
    """Where a car may drive: inside the city's outer curb, outside every block.

    Used by the trainer to detect crashes and to build the walls the rays
    see. The car itself never gets this information.
    """

    def __init__(self, city):
        R = city.road_half
        self.r = city.half - R  # curb corner radius (same as drawn)
        x0, y0, x1, y1 = city.bounds
        self.outer = (x0 - R, y0 - R, x1 + R, y1 + R)
        self.blocks = np.array([(bx0 + R, by0 + R, bx1 - R, by1 - R)
                                for bx0, by0, bx1, by1, _ in city.blocks])
        walls = loop_edges(rounded_rect_points(*self.outer, self.r))
        for b in self.blocks:
            walls += loop_edges(rounded_rect_points(*b, self.r))
        self.walls = np.array(walls, dtype=float)

    def _inside(self, pts, rects):
        """pts (N,2), rects (M,4) -> (N,M) True where a point is in a rounded rect."""
        px, py = pts[:, 0:1], pts[:, 1:2]
        x0, y0, x1, y1 = (rects[:, k][None, :] for k in range(4))
        r = self.r
        qx = np.clip(px, x0 + r, x1 - r)
        qy = np.clip(py, y0 + r, y1 - r)
        in_box = (px >= x0) & (px <= x1) & (py >= y0) & (py <= y1)
        return in_box & ((px - qx) ** 2 + (py - qy) ** 2 <= r * r)

    def off_road(self, pts):
        """(N,2) points -> (N,) True if the point is not on the road."""
        in_block = self._inside(pts, self.blocks).any(axis=1)
        in_city = self._inside(pts, np.array([self.outer]))[:, 0]
        return in_block | ~in_city


def car_corners(fronts, headings, lengths, width=CAR_WIDTH):
    """Corners (N, 4, 2) of cars given front-bumper points and headings."""
    fronts = np.asarray(fronts, dtype=float).reshape(-1, 2)
    headings = np.asarray(headings, dtype=float).reshape(-1)
    lengths = np.broadcast_to(np.asarray(lengths, dtype=float), headings.shape)
    fwd = np.stack([np.cos(headings), np.sin(headings)], axis=1)
    right = np.stack([-fwd[:, 1], fwd[:, 0]], axis=1)
    rear = fronts - fwd * lengths[:, None]
    hw = width / 2
    return np.stack([fronts - right * hw, fronts + right * hw,
                     rear + right * hw, rear - right * hw], axis=1)


def corners_to_edges(corners):
    """(N, 4, 2) corners -> (N*4, 4) edges x1, y1, x2, y2."""
    nxt = np.roll(corners, -1, axis=1)
    return np.concatenate([corners, nxt], axis=2).reshape(-1, 4)


def cast_rays(origins, headings, edges, rng=None, angles=RAY_ANGLES, max_range=RAY_RANGE):
    """Distances (A, R) from each origin along each ray to the nearest edge."""
    A, R = len(origins), len(angles)
    if A == 0:
        return np.zeros((0, R))
    ang = headings[:, None] + angles[None, :]
    d = np.stack([np.cos(ang), np.sin(ang)], axis=-1)[:, :, None, :]   # (A,R,1,2)
    o = origins[:, None, None, :]                                       # (A,1,1,2)
    p = edges[None, None, :, :2]                                        # (1,1,E,2)
    s = edges[None, None, :, 2:] - edges[None, None, :, :2]

    def cross(a, b):
        return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]

    denom = cross(d, s)
    po = p - o
    with np.errstate(divide="ignore", invalid="ignore"):
        t = cross(po, s) / denom     # distance along the ray
        u = cross(po, d) / denom     # position along the edge (0..1)
    hit = (np.abs(denom) > 1e-9) & (t > 0.05) & (u >= 0) & (u <= 1)
    t = np.where(hit, t, np.inf)
    dist = np.minimum(t.min(axis=2), max_range)

    if rng is not None:
        dist = np.clip(dist + rng.normal(0, NOISE_STD, dist.shape), 0, max_range)
    return dist


def boxes_overlap(a, b):
    """Separating-axis test for two convex quads (4, 2). True if they touch."""
    for quad in (a, b):
        for i in range(4):
            edge = quad[(i + 1) % 4] - quad[i]
            axis = np.array([-edge[1], edge[0]])
            pa, pb = a @ axis, b @ axis
            if pa.max() < pb.min() or pb.max() < pa.min():
                return False
    return True
