"""Draws a CityMap (roads, sidewalks, blocks, lane markings) with Dear PyGui.

All shapes are filled polygons in world metres, so they scale with the
camera transform instead of having a fixed pixel thickness.
"""
import math
import random

import dearpygui.dearpygui as dpg

ASPHALT = (60, 62, 66)
SIDEWALK = (185, 185, 178)
CURB = (150, 150, 145)
GRASS = (96, 140, 78)
PARK = (110, 160, 88)
TREE = (62, 110, 58)
MARKING = (235, 235, 235)
ROOFS = [(150, 120, 105), (170, 160, 150), (120, 125, 135), (160, 140, 120), (135, 135, 128)]

DASH, GAP = 3.0, 3.0          # m, centre line dashes
CENTER_W, EDGE_W, STOP_W = 0.25, 0.2, 0.4


def rounded_rect(x0, y0, x1, y1, r, steps=6):
    """Convex polygon of a rectangle with rounded corners."""
    r = max(0.0, min(r, (x1 - x0) / 2, (y1 - y0) / 2))
    corners = [(x1 - r, y1 - r, 0), (x0 + r, y1 - r, 90),
               (x0 + r, y0 + r, 180), (x1 - r, y0 + r, 270)]
    pts = []
    for cx, cy, start in corners:
        for k in range(steps + 1):
            a = math.radians(start + 90 * k / steps)
            pts.append((cx + r * math.cos(a), cy + r * math.sin(a)))
    pts.append(pts[0])
    return pts


def fill_poly(pts, color, parent):
    dpg.draw_polygon(pts, color=color, fill=color, thickness=0, parent=parent)


def fill_rect(x0, y0, x1, y1, color, parent):
    fill_poly([(x0, y0), (x1, y0), (x1, y1), (x0, y1), (x0, y0)], color, parent)


def strip(p, q, width, color, parent):
    """Filled rectangle of `width` along the axis-aligned line p -> q."""
    hw = width / 2
    vertical = abs(p[0] - q[0]) < 1e-9
    ex, ey = (hw, 0) if vertical else (0, hw)
    fill_rect(min(p[0], q[0]) - ex, min(p[1], q[1]) - ey,
              max(p[0], q[0]) + ex, max(p[1], q[1]) + ey, color, parent)


def draw_city(city, parent, seed=7):
    rng = random.Random(seed)
    R = city.road_half          # half road width
    S = city.sidewalk
    H = city.half               # half intersection box
    curb_r = H - R              # corner radius of the curbs
    x0, y0, x1, y1 = city.bounds

    # Ground, outer sidewalk ring and the asphalt of all streets
    fill_poly(rounded_rect(x0 - R - S - 0.4, y0 - R - S - 0.4,
                           x1 + R + S + 0.4, y1 + R + S + 0.4, curb_r + S), CURB, parent)
    fill_poly(rounded_rect(x0 - R - S, y0 - R - S, x1 + R + S, y1 + R + S, curb_r + S), SIDEWALK, parent)
    fill_poly(rounded_rect(x0 - R, y0 - R, x1 + R, y1 + R, curb_r), ASPHALT, parent)

    # City blocks: sidewalk + curb, then buildings or a park inside
    for bx0, by0, bx1, by1, kind in city.blocks:
        ix0, iy0, ix1, iy1 = bx0 + R, by0 + R, bx1 - R, by1 - R
        fill_poly(rounded_rect(ix0, iy0, ix1, iy1, curb_r), CURB, parent)
        fill_poly(rounded_rect(ix0 + 0.3, iy0 + 0.3, ix1 - 0.3, iy1 - 0.3, curb_r), SIDEWALK, parent)
        lx0, ly0, lx1, ly1 = ix0 + S, iy0 + S, ix1 - S, iy1 - S
        if kind == "park":
            fill_poly(rounded_rect(lx0, ly0, lx1, ly1, 2.0), PARK, parent)
            for _ in range(rng.randint(8, 14)):
                cx, cy = rng.uniform(lx0 + 4, lx1 - 4), rng.uniform(ly0 + 4, ly1 - 4)
                tr = rng.uniform(1.8, 3.2)
                fill_poly(rounded_rect(cx - tr, cy - tr, cx + tr, cy + tr, tr), TREE, parent)
        else:
            _draw_buildings(lx0, ly0, lx1, ly1, rng, parent)

    # Lane markings per street
    for pa, pb in city.streets:
        ux, uy = (pb[0] - pa[0]) / city.block, (pb[1] - pa[1]) / city.block
        nx, ny = -uy, ux
        start = (pa[0] + ux * H, pa[1] + uy * H)
        length = city.block - 2 * H

        # Dashed centre line
        s = GAP / 2
        while s + DASH <= length:
            p = (start[0] + ux * s, start[1] + uy * s)
            q = (start[0] + ux * (s + DASH), start[1] + uy * (s + DASH))
            strip(p, q, CENTER_W, MARKING, parent)
            s += DASH + GAP

        # Solid edge lines on both sides
        for side in (1, -1):
            o = side * (R - 0.35)
            p = (start[0] + nx * o, start[1] + ny * o)
            q = (p[0] + ux * length, p[1] + uy * length)
            strip(p, q, EDGE_W, MARKING, parent)

        # Stop lines across each lane where it enters an intersection
        for node, d in ((pb, (ux, uy)), (pa, (-ux, -uy))):
            rx, ry = -d[1], d[0]                       # driver's right
            base = (node[0] - d[0] * (H - 0.2), node[1] - d[1] * (H - 0.2))
            p = base
            q = (base[0] + rx * (R - 0.15), base[1] + ry * (R - 0.15))
            strip(p, q, STOP_W, MARKING, parent)


def _draw_buildings(x0, y0, x1, y1, rng, parent, gap=1.5):
    """Split a block into a few lots, each with a building of its own roof colour."""
    cols = rng.randint(2, 3)
    rows = rng.randint(2, 3)
    w = (x1 - x0 - gap * (cols - 1)) / cols
    h = (y1 - y0 - gap * (rows - 1)) / rows
    for i in range(cols):
        for j in range(rows):
            bx = x0 + i * (w + gap)
            by = y0 + j * (h + gap)
            roof = rng.choice(ROOFS)
            fill_rect(bx, by, bx + w, by + h, roof, parent)
            # Slightly lighter inner roof for some depth
            inset = min(w, h) * 0.12
            light = tuple(min(255, c + 18) for c in roof)
            fill_rect(bx + inset, by + inset, bx + w - inset, by + h - inset, light, parent)


CAR_COLORS = [(40, 90, 200), (230, 230, 230), (30, 30, 35), (150, 155, 160),
              (40, 120, 70), (200, 160, 40), (90, 60, 140)]
EGO_COLOR = (220, 30, 30)
CAR_WIDTH = 1.8


def car_shape(front, heading, length, width=CAR_WIDTH):
    """Corner helper: returns a function mapping (along, across) to world."""
    c, s = math.cos(heading), math.sin(heading)

    def at(along, across):
        # along: metres behind the front bumper; across: metres to the right
        return (front[0] - c * along - s * across, front[1] - s * along + c * across)
    return at


def _shade(color, f):
    return tuple(int(max(0, min(255, v * f))) for v in color[:3])


def draw_car(front, heading, vehicle, parent, color=None, alpha=255, steer=0.0, stripe=False):
    """Draw a car seen from above. `vehicle` needs l, a, v (and is_ego/id when no color given).

    steer: front-wheel angle in radians (wheels turn with it).
    stripe: racing stripes over the bonnet and roof.
    """
    l, w = vehicle.l, CAR_WIDTH
    at = car_shape(front, heading, l)
    if color is None:
        color = EGO_COLOR if vehicle.is_ego else CAR_COLORS[vehicle.id.int % len(CAR_COLORS)]
    if alpha < 255:
        # Ghost car (e.g. one of many AI cars): body only, see-through
        body = [at(0, -w/2), at(0, w/2), at(l, w/2), at(l, -w/2)]
        dpg.draw_quad(*body, color=(*color, alpha), fill=(*color, alpha), thickness=0, parent=parent)
        return
    hw = w / 2

    def poly(pts, fill, outline=None, thick=0):
        pts = list(pts) + [pts[0]]
        dpg.draw_polygon(pts, color=outline or fill, fill=fill, thickness=thick, parent=parent)

    # Shadow, then the four wheels (front ones turned by `steer`)
    poly([at(0.1, -hw - 0.05), at(0.1, hw + 0.15), at(l + 0.15, hw + 0.15), at(l + 0.15, -hw - 0.05)], (0, 0, 0, 70))
    cs, sn = math.cos(steer), math.sin(steer)
    for along, turned in ((0.75, True), (l - 0.75, False)):
        for side in (-1, 1):
            cx, cy = along, side * (hw - 0.12)
            pts = []
            for da, dc in ((-0.33, -0.12), (-0.33, 0.12), (0.33, 0.12), (0.33, -0.12)):
                if turned:   # rotate the tyre: + steer turns the nose to the right
                    da, dc = da * cs + dc * sn, -da * sn + dc * cs
                pts.append(at(cx + da, cy + dc))
            poly(pts, (18, 18, 18))

    # Body with chamfered corners (rounder nose, squarer tail)
    body = [at(0.0, -hw + 0.35), at(0.0, hw - 0.35), at(0.25, hw), at(l - 0.15, hw),
            at(l, hw - 0.2), at(l, -hw + 0.2), at(l - 0.15, -hw), at(0.25, -hw)]
    poly(body, color, (20, 20, 20), 1)
    # Side mirrors
    for side in (-1, 1):
        poly([at(1.45, side * hw), at(1.45, side * (hw + 0.22)), at(1.65, side * (hw + 0.2)),
              at(1.65, side * hw)], _shade(color, 0.7))
    # Cabin: windscreen, roof, rear window
    glass = (35, 48, 66)
    poly([at(1.15, -hw + 0.18), at(1.15, hw - 0.18), at(1.75, hw - 0.22), at(1.75, -hw + 0.22)], glass)
    poly([at(1.75, -hw + 0.22), at(1.75, hw - 0.22), at(l - 1.0, hw - 0.24), at(l - 1.0, -hw + 0.24)],
         _shade(color, 0.82))
    poly([at(l - 1.0, -hw + 0.24), at(l - 1.0, hw - 0.24), at(l - 0.55, hw - 0.3), at(l - 0.55, -hw + 0.3)], glass)
    # Side windows (thin strips along the roof)
    for side in (-1, 1):
        poly([at(1.8, side * (hw - 0.1)), at(1.8, side * (hw - 0.2)), at(l - 1.05, side * (hw - 0.22)),
              at(l - 1.05, side * (hw - 0.12))], glass)
    if stripe:
        for off in (-0.22, 0.12):
            poly([at(0.05, off), at(0.05, off + 0.1), at(l - 0.02, off + 0.1), at(l - 0.02, off)],
                 (245, 245, 245))
    # Headlights
    for side in (-1, 1):
        poly([at(0.06, side * (hw - 0.4)), at(0.12, side * (hw - 0.12)), at(0.32, side * (hw - 0.1)),
              at(0.3, side * (hw - 0.45))], (255, 244, 190))
    # Brake lights when braking
    braking = vehicle.a < -0.5 or vehicle.v < 0.1
    tail = (255, 40, 40) if braking else (130, 20, 20)
    for side in (-1, 1):
        poly([at(l - 0.2, side * (hw - 0.12)), at(l - 0.2, side * (hw - 0.5)), at(l - 0.02, side * (hw - 0.48)),
              at(l - 0.02, side * (hw - 0.2))], tail)

