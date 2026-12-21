#!/usr/bin/env python3
"""Offline comparison of driving strategies: poster coverage, path length and turning, on the real map.

Posters: every 30 deg around each obstacle (viewpoints.yaml), on its surface, facing outward; sides facing a wall are
left out. SEEN when the camera (0.32 m ahead of the rear axle) is within 2.5 m, the poster is inside a 90 deg field of
view, the camera is no more than 60 deg off the poster's front, and nothing blocks the line of sight.

Car paths are planned with the mission's own A* planner (mission.yaml radii); heading = direction of travel. At a
'dwell' viewpoint the car also turns on the spot to the viewpoint's yaw (as the real car does with a K-turn).

    python3 -I tools/route_coverage.py
"""
import math
import os
import sys

import cv2
import numpy as np
import yaml

SRC = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
sys.path.insert(0, SRC)
from sar_nav.grid import GridMap, Planner  # noqa: E402

RANGE, HFOV, VIEW_DEG, CAM_OFF = 2.5, 90.0, 60.0, 0.32

M = yaml.safe_load(open(os.path.join(SRC, 'maps/map.yaml')))
img = cv2.imread(os.path.join(SRC, 'maps/map.pgm'), cv2.IMREAD_UNCHANGED)
res = M['resolution']
ox, oy = M['origin'][:2]
H, W = img.shape
occ_img = img == 0
P = list(yaml.safe_load(open(os.path.join(SRC, 'config/mission.yaml'))).values())[0]['ros__parameters']
occ_grid = np.where(img[::-1] == 0, 100, np.where(img[::-1] == 205, -1, 0)).astype(np.int8)
grid = GridMap(occ_grid, res, ox, oy)
planner = Planner(grid, P['lethal_radius_m'], P['inflation_radius_m'], P['soft_radius_m'])
WP = yaml.safe_load(open(os.path.join(SRC, 'config/waypoints.yaml')))['waypoints']
OBS = yaml.safe_load(open(os.path.join(SRC, 'config/viewpoints.yaml')))['obstacles']
VPS = yaml.safe_load(open(os.path.join(SRC, 'config/viewpoints_fast.yaml')))['viewpoints']


def occupied(x, y):
    ix, iy = int((x - ox) / res), H - 1 - int((y - oy) / res)
    return True if not (0 <= ix < W and 0 <= iy < H) else occ_img[iy, ix]


posters = []
for o in OBS:
    for k in range(12):
        a = math.radians(30 * k)
        r = 0.05
        while r < o['radius'] + 0.6 and occupied(o['x'] + r * math.cos(a), o['y'] + r * math.sin(a)):
            r += 0.02
        px, py = o['x'] + (r + 0.02) * math.cos(a), o['y'] + (r + 0.02) * math.sin(a)
        qx, qy = px + 0.35 * math.cos(a), py + 0.35 * math.sin(a)
        if any(occupied(qx + dx, qy + dy) for dx in (-0.06, 0, 0.06) for dy in (-0.06, 0, 0.06)):
            continue
        posters.append((o['id'], k, px, py, a))


def los(x0, y0, x1, y1):
    d = math.hypot(x1 - x0, y1 - y0)
    n = max(2, int(d / 0.03))
    for i in range(1, n):
        t = i / n
        if d * (1 - t) < 0.12:
            break
        if occupied(x0 + t * (x1 - x0), y0 + t * (y1 - y0)):
            return False
    return True


def coverage(poses):
    seen = set()
    for p in posters:
        _, _, px, py, a = p
        for x, y, yaw in poses:
            cx, cy = x + CAM_OFF * math.cos(yaw), y + CAM_OFF * math.sin(yaw)
            d = math.hypot(px - cx, py - cy)
            if d > RANGE or d < 0.3:
                continue
            b = math.atan2(py - cy, px - cx)
            if abs(math.atan2(math.sin(b - yaw), math.cos(b - yaw))) > math.radians(HFOV / 2):
                continue
            back = math.atan2(cy - py, cx - px)
            if abs(math.atan2(math.sin(back - a), math.cos(back - a))) > math.radians(VIEW_DEG):
                continue
            if los(cx, cy, px, py):
                seen.add(p)
                break
    return seen


def drive(points, start, dwell_yaws=None):
    """Poses along A* paths start -> points[0] -> ...; returns (poses, length m, total turning deg, unreachable)."""
    poses, L, turn, bad = [], 0.0, 0.0, 0
    cur = (start[0], start[1])
    yaw = start[2]
    for i, (x, y) in enumerate(points):
        path = planner.plan(cur, (x, y))
        if not path:
            bad += 1
            continue
        for (ax, ay), (bx, by) in zip(path, path[1:]):
            seg = math.hypot(bx - ax, by - ay)
            if seg < 1e-6:
                continue
            ny = math.atan2(by - ay, bx - ax)
            turn += abs(math.degrees(math.atan2(math.sin(ny - yaw), math.cos(ny - yaw))))
            yaw = ny
            n = max(1, int(seg / 0.1))
            for k in range(n):
                poses.append((ax + (bx - ax) * k / n, ay + (by - ay) * k / n, yaw))
            L += seg
        cur = (x, y)
        if dwell_yaws is not None and dwell_yaws[i] is not None:
            target = dwell_yaws[i]
            dth = math.atan2(math.sin(target - yaw), math.cos(target - yaw))
            turn += abs(math.degrees(dth))
            for k in range(1, 9):
                poses.append((x, y, yaw + dth * k / 8))
            yaw = target
    return poses, L, turn, bad


def order_vps(start):
    """Nearest-first with a turn penalty, like the mission (simplified)."""
    left, cur, out = list(VPS), start, []
    while left:
        def cost(v):
            d = math.hypot(v['x'] - cur[0], v['y'] - cur[1])
            b = math.atan2(v['y'] - cur[1], v['x'] - cur[0])
            return d + 1.5 / math.pi * abs(math.atan2(math.sin(b - cur[2]), math.cos(b - cur[2])))
        v = min(left, key=cost)
        left.remove(v)
        out.append(v)
        cur = (v['x'], v['y'], v['yaw'])
    return out


# lawnmower through the open lanes (map analysis: vertical lanes x = -2.4, -0.9, 1.2, 2.65; horizontal y = -3.9,
# -2.0, 1.0, 3.4)
VERT = [(-2.4, -3.9), (-2.4, 3.4), (-0.9, 3.4), (-0.9, -3.9), (1.2, -3.9), (1.2, 3.4), (2.65, 3.4), (2.65, -3.9)]
HORIZ = [(2.65, -2.0), (-2.4, -2.0), (-2.4, 1.0), (2.65, 1.0)]


def lawnmower(start, with_horiz):
    pts = VERT + (HORIZ if with_horiz else [])
    # start from the end of the pattern nearest the car, mirrored/reversed so the first leg is close
    cands = []
    for mx in (1, -1):
        for rev in (False, True):
            q = [(mx * x, y) for x, y in pts]
            q = q[::-1] if rev else q
            cands.append(q)
    return min(cands, key=lambda q: math.hypot(q[0][0] - start[0], q[0][1] - start[1]))


STARTS = {'yellow': -math.pi / 2, 'red': -math.pi / 2, 'blue': math.pi / 2, 'green': math.pi / 2}

if __name__ == '__main__':
    print('%d poster spots on %d obstacles\n' % (len(posters), len({p[0] for p in posters})))
    rows = {}
    for name in ('viewpoints, stop + aim', 'viewpoints, drive through', 'lawnmower (4 vertical lanes)',
                 'lawnmower + 2 crossings'):
        res_ = []
        for c, yaw in STARTS.items():
            s = (WP[c]['x'], WP[c]['y'] + (0.4 if yaw > 0 else -0.4), yaw)
            if name.startswith('viewpoints'):
                vs = order_vps(s)
                poses, L, turn, bad = drive([(v['x'], v['y']) for v in vs], s,
                                            [v['yaw'] for v in vs] if 'aim' in name else None)
            else:
                poses, L, turn, bad = drive(lawnmower(s, 'crossings' in name), s)
            seen = coverage(poses)
            res_.append((len(seen), L, turn, bad, len({p[0] for p in seen})))
        rows[name] = res_
        cov = [r[0] for r in res_]
        print('%-30s coverage %s of %d (avg %.0f%%) | obstacles seen %s | path %s m | turning %s deg | unreachable %s'
              % (name, cov, len(posters), 100.0 * np.mean(cov) / len(posters), [r[4] for r in res_],
                 [int(r[1]) for r in res_], [int(r[2]) for r in res_], [r[3] for r in res_]))
