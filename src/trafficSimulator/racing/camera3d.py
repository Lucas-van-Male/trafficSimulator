"""3D view from the grill camera: what the model sees.

A tiny 3D renderer with Dear PyGui drawing commands:
  1. Every world point (x, y, height) is turned into camera coordinates:
     right, up, ahead, as seen from the camera in the car's grill.
  2. Perspective: screen_x = focal * right / ahead (far = small).
  3. Painter's algorithm: ground first (asphalt, kerbs), then all upright
     things (walls, cars, cones, trees) sorted from far to near.
  4. Polygons that are partly behind the camera are clipped first.

The red dots are the depth camera's actual measurements: they are taken at
grill height, so they form one line across the image. The strip at the
bottom shows exactly the numbers that go into the model.
Other AI cars are not drawn: they are ghosts that the model cannot see.
"""
import math

import numpy as np
import dearpygui.dearpygui as dpg

from ..ai.sensors import car_corners
from .start_grid import ground_marks, gantry_boxes, gantry_lights, GANTRY_S
from .env import (RAY_ANGLES, RAY_RANGE, CAMERA_FOV_DEG, CAMERA_HEIGHT, WALL_HEIGHT,
                  CAR_HEIGHT, CONE_HEIGHT, BARRIER_HEIGHT, CAR_LENGTH, CAR_WIDTH)

NEAR = 0.15            # m: closer than this is clipped away
VIEW_DIST = 120.0      # m: ground and walls further than this are not drawn
SKY_TOP, SKY_LOW = (65, 125, 205), (190, 215, 240)
GRASS_FAR, GRASS_NEAR = (125, 160, 110), (90, 135, 72)
ASPHALT = (78, 80, 86)
KERB_RED, KERB_WHITE = (200, 35, 35), (238, 238, 238)
WALL = (178, 178, 184)
TRAFFIC_COLORS = [(40, 90, 200), (235, 235, 235), (40, 130, 75), (210, 170, 40), (110, 70, 160), (30, 30, 35)]
LIGHT = np.array([0.6, -0.8])   # direction of the sun on the ground plane


def make_scenery(track, seed, n=70):
    """Trees on the grass outside the walls: (n, 4) x, y, height, crown radius."""
    rng = np.random.default_rng(seed + 99)
    trees = []
    for _ in range(n * 20):
        if len(trees) >= n:
            break
        i = rng.integers(track.n)
        side = rng.choice([-1.0, 1.0])
        p = track.center[i] + track.normal[i] * side * (track.width / 2 + rng.uniform(5, 40))
        dist, _ = track.tree.query(p)
        if dist < track.width / 2 + 4:
            continue  # would stand on (another part of) the track
        trees.append((p[0], p[1], rng.uniform(6, 11), rng.uniform(2.0, 3.4)))
    return np.array(trees).reshape(-1, 4)


def _clip_near(pts):
    """Sutherland-Hodgman clip of a camera-space polygon against z >= NEAR."""
    out = []
    n = len(pts)
    for k in range(n):
        a, b = pts[k], pts[(k + 1) % n]
        a_in, b_in = a[2] >= NEAR, b[2] >= NEAR
        if a_in:
            out.append(a)
        if a_in != b_in:
            t = (NEAR - a[2]) / (b[2] - a[2])
            out.append(a + (b - a) * t)
    return out


def _shade(color, factor):
    return tuple(int(min(255, c * factor)) for c in color[:3])


class GrillCamera:
    def __init__(self, width, height, fov_deg=CAMERA_FOV_DEG, cam_height=CAMERA_HEIGHT, pitch_deg=2.0):
        self.W, self.H = width, height
        self.F = (width / 2) / math.tan(math.radians(fov_deg) / 2)   # focal length in pixels
        self.h = cam_height
        self.pitch = math.radians(pitch_deg)                          # looking slightly down
        self.cp, self.sp = math.cos(self.pitch), math.sin(self.pitch)
        self.show_dots = False   # red dots where each depth column hits something

    # ------------------------------------------------------------ maths
    def look(self, pos, heading):
        self.pos = np.asarray(pos, dtype=float)
        self.fwd = np.array([math.cos(heading), math.sin(heading)])
        self.right = np.array([-math.sin(heading), math.cos(heading)])   # y points down

    def to_cam(self, pts):
        """World (N, 3) -> camera (N, 3): right, up, ahead."""
        pts = np.asarray(pts, dtype=float).reshape(-1, 3)
        d = pts[:, :2] - self.pos
        x = d @ self.right
        ahead = d @ self.fwd
        y = pts[:, 2] - self.h
        z = ahead * self.cp - y * self.sp
        up = ahead * self.sp + y * self.cp
        return np.stack([x, up, z], axis=1)

    def screen(self, cam):
        return self.W / 2 + self.F * cam[..., 0] / cam[..., 2], self.H / 2 - self.F * cam[..., 1] / cam[..., 2]

    def draw_poly(self, cam_pts, color, parent, outline=None):
        pts = _clip_near(list(cam_pts))
        if len(pts) < 3:
            return
        p = np.array(pts)
        sx, sy = self.screen(p)
        if sx.max() < 0 or sx.min() > self.W or sy.max() < 0 or sy.min() > self.H:
            return
        # A polygon seen edge-on (a wall piece in a corner) is a sliver on screen. Its
        # outline's very sharp corner would stick out as a long spike above the wall,
        # so slivers are filled without an outline (grown 0.6 px to hide seams).
        # Normal polygons keep the smooth anti-aliased outline.
        vx, vy = np.roll(sx, -1) - sx, np.roll(sy, -1) - sy
        lens = np.hypot(vx, vy) + 1e-9
        cos = -(vx * np.roll(vx, 1) + vy * np.roll(vy, 1)) / (lens * np.roll(lens, 1))
        sliver = cos.max() > 0.8 or lens.min() < 1.5   # a corner sharper than ~37 degrees
        if sliver:
            cx, cy = sx.mean(), sy.mean()
            dx, dy = sx - cx, sy - cy
            grow = 0.6 / np.maximum(np.hypot(dx, dy), 1e-6)
            sx, sy = sx + dx * grow, sy + dy * grow
        scr = list(zip(sx.tolist(), sy.tolist()))
        scr.append(scr[0])
        dpg.draw_polygon(scr, color=(0, 0, 0, 0) if sliver else (outline or color), fill=color,
                         thickness=0 if sliver else 1, parent=parent)

    # ---------------------------------------------------------- objects
    def _face(self, objects, world_pts, color, bias=0.0):
        cam = self.to_cam(world_pts)
        if (cam[:, 2] < NEAR).all():
            return
        objects.append((float(cam[:, 2].mean()) - bias, cam, color))

    def _box(self, objects, corners, z0, z1, color, bias=0.0):
        """Visible sides (and top) of an upright box with a 2D footprint."""
        centre = corners.mean(axis=0)
        for k in range(4):
            a, b = corners[k], corners[(k + 1) % 4]
            mid = (a + b) / 2
            n = np.array([b[1] - a[1], a[0] - b[0]])
            if n @ (mid - centre) < 0:
                n = -n
            if n @ (self.pos - mid) <= 0:
                continue        # this side faces away from the camera
            light = 0.7 + 0.3 * abs(n @ LIGHT) / (np.linalg.norm(n) + 1e-9)
            self._face(objects, [(*a, z0), (*b, z0), (*b, z1), (*a, z1)], _shade(color, light), bias)
        if self.h > z1:
            self._face(objects, [(*c, z1) for c in corners], _shade(color, 1.1), bias)

    def _car(self, objects, front, heading, body_color):
        fwd = np.array([math.cos(heading), math.sin(heading)])
        right = np.array([-fwd[1], fwd[0]])
        self._box(objects, car_corners(front - fwd * 0.3, heading, CAR_LENGTH - 0.6, CAR_WIDTH - 0.1)[0],
                  0.0, 0.3, (25, 25, 25))                                       # wheels / underbody
        self._box(objects, car_corners(front, heading, CAR_LENGTH, CAR_WIDTH)[0], 0.3, 0.95, body_color)
        self._box(objects, car_corners(front - fwd * 1.1, heading, 2.1, CAR_WIDTH - 0.3)[0],
                  0.95, CAR_HEIGHT, (60, 70, 85), bias=0.01)                    # cabin with windows
        # Tail lights on the rear face, if the camera sees the back of the car
        rear = front - fwd * CAR_LENGTH
        if (self.pos - rear) @ (-fwd) > 0:
            for side in (-1, 1):
                a = rear - fwd * 0.02 + right * side * 0.55
                b = rear - fwd * 0.02 + right * side * 0.85
                self._face(objects, [(*a, 0.6), (*b, 0.6), (*b, 0.8), (*a, 0.8)], (230, 30, 30), bias=0.05)

    def _cone(self, objects, corners):
        apex = (*corners.mean(axis=0), CONE_HEIGHT)
        centre = corners.mean(axis=0)
        for k in range(4):
            a, b = corners[k], corners[(k + 1) % 4]
            mid = (a + b) / 2
            if (mid - centre) @ (self.pos - mid) <= 0:
                continue
            self._face(objects, [(*a, 0.0), (*b, 0.0), apex], _shade((255, 120, 0), 0.8 + 0.2 * (k % 2)))

    def _tree(self, objects, x, y, height, radius):
        base = np.array([x, y])
        cam = self.to_cam([(x, y, 0.0)])[0]
        if cam[2] < 1.0 or cam[2] > VIEW_DIST * 1.6:
            return
        r = self.right
        trunk = [(*(base - r * 0.25), 0.0), (*(base + r * 0.25), 0.0),
                 (*(base + r * 0.25), 2.0), (*(base - r * 0.25), 2.0)]
        crown = [(*(base - r * radius), 1.6), (*(base + r * radius), 1.6), (x, y, height)]
        top = [(*(base - r * radius * 0.7), height * 0.55), (*(base + r * radius * 0.7), height * 0.55),
               (x, y, height * 1.12)]
        for pts, color, bias in ((trunk, (95, 65, 40), 0.0), (crown, (45, 100, 50), 0.01),
                                 (top, (55, 120, 60), 0.02)):
            self._face(objects, pts, color, bias)

    # ----------------------------------------------------------- render
    def render(self, env, i, parent, trees=(), pose=None, lights=0):
        """Draw what car i sees. pose=(front, heading) looks from another spot instead
        (pole position during the start countdown); lights = start lights that are on."""
        dpg.delete_item(parent, children_only=True)
        W, H, F = self.W, self.H, self.F
        tr = env.track
        self.lights = lights
        self.look(*(pose if pose is not None else (env.fronts[i], env.headings[i])))

        # Sky and grass, split at the horizon
        hy = H / 2 - F * math.tan(self.pitch)
        dpg.draw_rectangle((0, 0), (W, hy), multicolor=True, color_upper_left=SKY_TOP,
                           color_upper_right=SKY_TOP, color_bottom_right=SKY_LOW,
                           color_bottom_left=SKY_LOW, parent=parent)
        dpg.draw_rectangle((0, hy), (W, H), multicolor=True, color_upper_left=GRASS_FAR,
                           color_upper_right=GRASS_FAR, color_bottom_right=GRASS_NEAR,
                           color_bottom_left=GRASS_NEAR, parent=parent)

        # Track pieces near the camera, every 2 m
        idx = np.array(sorted(tr.tree.query_ball_point(self.pos, VIEW_DIST)), dtype=int)
        idx = idx[idx % 2 == 0]
        ahead = (tr.center[idx] - self.pos) @ self.fwd
        idx = idx[ahead > -tr.width]          # skip the track behind the camera
        objects = []
        if len(idx):
            nrm = tr.normal[idx]
            zeros = np.zeros((len(idx), 1))

            def cam(points, height):
                return self.to_cam(np.hstack([points, zeros + height]))

            L0, R0 = cam(tr.left[idx], 0.0), cam(tr.right[idx], 0.0)
            LK, RK = cam(tr.left[idx] + nrm * 1.0, 0.0), cam(tr.right[idx] - nrm * 1.0, 0.0)
            LT, RT = cam(tr.left[idx], WALL_HEIGHT), cam(tr.right[idx], WALL_HEIGHT)
            LS, RS = cam(tr.left[idx], WALL_HEIGHT - 0.22), cam(tr.right[idx], WALL_HEIGHT - 0.22)
            row = {int(v): k for k, v in enumerate(idx)}
            asphalt, kerbs = [], []
            for k, i0 in enumerate(idx):
                k2 = row.get(int(i0 + 2) if i0 + 2 < tr.n else 0)   # the loop closes at index 0
                if k2 is None:
                    continue
                if max(L0[k, 2], R0[k, 2], L0[k2, 2], R0[k2, 2]) < NEAR:
                    continue      # completely behind the camera
                asphalt.append(np.array([L0[k], L0[k2], R0[k2], R0[k]]))
                kerb = KERB_RED if (i0 // 4) % 2 else KERB_WHITE
                kerbs.append((np.array([L0[k], L0[k2], LK[k2], LK[k]]), kerb))
                kerbs.append((np.array([RK[k], RK[k2], R0[k2], R0[k]]), kerb))
                # Walls along both edges, with a red/white band on top
                band = (200, 40, 40) if (i0 // 6) % 2 else (240, 240, 240)
                for A0, AT, AS, shade in ((L0, LT, LS, 0.95), (R0, RT, RS, 0.85)):
                    body = np.array([A0[k], A0[k2], AS[k2], AS[k]])
                    top = np.array([AS[k], AS[k2], AT[k2], AT[k]])
                    depth = float(body[:, 2].mean())
                    objects.append((depth, body, _shade(WALL, shade)))
                    objects.append((depth - 0.01, top, band))
            for poly in asphalt:
                self.draw_poly(poly, ASPHALT, parent)
            for poly, color in kerbs:
                self.draw_poly(poly, color, parent)
            self._start_line(tr, parent)

        # Start gantry, obstacles, traffic and trees
        self._gantry(objects, tr)
        for box, kind in zip(env.obstacles, env.obstacle_kinds):
            if np.linalg.norm(box.mean(axis=0) - self.pos) > VIEW_DIST:
                continue
            if kind == "cone":
                self._cone(objects, box)
            else:
                self._box(objects, box, 0.0, BARRIER_HEIGHT, (235, 200, 40))
        fronts, heads = env.traffic.poses()
        for k, (front, heading) in enumerate(zip(fronts, heads)):
            if np.linalg.norm(front - self.pos) < VIEW_DIST:
                self._car(objects, front, heading, TRAFFIC_COLORS[k % len(TRAFFIC_COLORS)])
        for x, y, height, radius in trees:
            self._tree(objects, x, y, height, radius)

        objects.sort(key=lambda o: -o[0])
        for _, poly, color in objects:
            self.draw_poly(poly, color, parent)

        if pose is None:
            self._sensing_overlay(env, i, parent)

    def _start_line(self, tr, parent):
        """Chequered line and grid boxes: paint on the asphalt."""
        if np.linalg.norm(tr.center[0] - self.pos) > VIEW_DIST + 60:
            return
        for quad, color in self._marks(tr):
            if ((quad - self.pos) @ self.fwd).max() > -1:     # not behind the camera
                self.draw_poly(self.to_cam(np.hstack([quad, np.zeros((4, 1))])), color, parent)

    def _marks(self, tr):
        if getattr(self, "_marks_for", None) is not tr:      # same track: reuse
            self._marks_for, self._marks_cache = tr, ground_marks(tr)
        return self._marks_cache

    def _gantry(self, objects, tr):
        """The start-light gantry over the line: posts, beam and five pairs of lights."""
        if np.linalg.norm(tr.center[0] - self.pos) > VIEW_DIST:
            return
        for foot, z0, z1, color in gantry_boxes(tr):
            self._box(objects, foot, z0, z1, color)
        if (self.pos - tr.center[0]) @ tr.tangent[0] < GANTRY_S:   # lights face the grid
            for k, (quad, color) in enumerate(gantry_lights(tr, getattr(self, "lights", 0))):
                # board in front of the beam, lights in front of the board
                self._face(objects, quad, color, bias=0.4 if k == 0 else 0.7)

    def _sensing_overlay(self, env, i, parent):
        """Red dots = what the depth camera measured; strip = the model's input."""
        W, H = self.W, self.H
        heading = env.headings[i]
        xs = self.W / 2 + self.F * np.tan(RAY_ANGLES)   # screen column of each measurement
        for j, ang in enumerate(RAY_ANGLES if self.show_dots else []):
            d = env.dists[i, j]
            if d >= RAY_RANGE - 0.5:
                continue
            a = heading + ang
            hit = self.to_cam([(self.pos[0] + math.cos(a) * d, self.pos[1] + math.sin(a) * d, self.h)])[0]
            if hit[2] < NEAR:
                continue
            sx, sy = self.screen(hit)
            close = 1 - d / RAY_RANGE
            alpha = int(120 + 135 * close)
            dpg.draw_circle((sx, sy), 2 + 4 * close, color=(255, 0, 0, alpha), fill=(255, 0, 0, alpha),
                            parent=parent)
        # The model's input, one cell per column, under its column in the image
        edges = np.concatenate([[0], (xs[:-1] + xs[1:]) / 2, [W]])
        y0, y1 = H - 20, H - 4
        dpg.draw_rectangle((0, y0 - 16), (W, H), color=(0, 0, 0, 0), fill=(0, 0, 0, 150), parent=parent)
        dpg.draw_text((6, y0 - 15), "model input: depth per column (bright = close)", size=12,
                      color=(255, 255, 255), parent=parent)
        for j in range(len(RAY_ANGLES)):
            close = 1 - env.dists[i, j] / RAY_RANGE
            fill = (int(40 + 215 * close), int(20 * (1 - close)), int(20 * (1 - close)))
            dpg.draw_rectangle((edges[j] + 1, y0), (edges[j + 1] - 1, y1), color=(90, 90, 90), fill=fill,
                               parent=parent)
        # Speed and wheel, top left
        v = env.v[i] * 3.6
        steer = env.steer[i] / math.radians(env.cfg.max_steer_deg)
        dpg.draw_rectangle((4, 4), (190, 40), color=(0, 0, 0, 0), fill=(0, 0, 0, 140), rounding=4, parent=parent)
        dpg.draw_text((10, 6), f"{v:3.0f} km/h", size=18, color=(255, 255, 255), parent=parent)
        side = "R" if steer > 0 else "L"
        dpg.draw_text((10, 24), f"wheel {abs(steer):.0%} {side}   FOV {CAMERA_FOV_DEG:.0f}°", size=12,
                      color=(220, 220, 220), parent=parent)
