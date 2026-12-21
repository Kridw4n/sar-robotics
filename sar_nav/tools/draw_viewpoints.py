#!/usr/bin/env python3
"""Draw the arena map with the viewpoints (left) and the proposed lawnmower lane route (right).

    python3 -I tools/draw_viewpoints.py [out.png]
"""
import math
import os
import sys

import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import yaml  # noqa: E402

SRC = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.expanduser('~/sar_reports/map_viewpoints.png')

M = yaml.safe_load(open(os.path.join(SRC, 'maps/map.yaml')))
img = cv2.imread(os.path.join(SRC, 'maps/map.pgm'), cv2.IMREAD_UNCHANGED)
res = M['resolution']
ox, oy = M['origin'][:2]
H, W = img.shape
ext = [ox, ox + W * res, oy, oy + H * res]
WP = yaml.safe_load(open(os.path.join(SRC, 'config/waypoints.yaml')))['waypoints']
VPS = yaml.safe_load(open(os.path.join(SRC, 'config/viewpoints_fast.yaml')))['viewpoints']
OBS = yaml.safe_load(open(os.path.join(SRC, 'config/viewpoints.yaml')))['obstacles']
P = list(yaml.safe_load(open(os.path.join(SRC, 'config/mission.yaml'))).values())[0]['ros__parameters']
R_DONE = P.get('viewpoint_done_radius_m', 0.0) + P.get('viewpoint_done_margin_m', 0.0)
SQ = {'red': '#e5484d', 'blue': '#3b82f6', 'green': '#22c55e', 'yellow': '#eab308'}

VERT = [(-2.4, -3.9), (-2.4, 3.4), (-0.9, 3.4), (-0.9, -3.9), (1.2, -3.9), (1.2, 3.4), (2.65, 3.4), (2.65, -3.9)]
HORIZ = [(2.65, -2.0), (-2.4, -2.0), (-2.4, 1.0), (2.65, 1.0)]


def base(ax, title):
    shown = img.copy()
    ax.imshow(shown, cmap='gray', extent=ext, vmin=0, vmax=255, interpolation='nearest')
    for c, w in WP.items():
        sw, sh = w.get('square_size_m', [0.9, 0.9])
        ax.add_patch(plt.Rectangle((w['x'] - sw / 2, w['y'] - sh / 2), sw, sh, color=SQ[c], alpha=0.45, lw=0))
        ax.text(w['x'], w['y'], c, ha='center', va='center', fontsize=9, color='black', weight='bold')
    for o in OBS:
        ax.text(o['x'], o['y'], 'O%d' % o['id'], ha='center', va='center', fontsize=7, color='white', weight='bold',
                bbox=dict(boxstyle='round,pad=0.15', fc='#333333', ec='none', alpha=0.8))
    ax.set_xlim(-3.6, 3.6)
    ax.set_ylim(-5.2, 4.9)
    ax.set_aspect('equal')
    ax.set_title(title, fontsize=11)
    ax.set_xlabel('x (m)')
    ax.set_ylabel('y (m)')
    ax.grid(alpha=0.25)


fig, (a1, a2) = plt.subplots(1, 2, figsize=(14, 10))
base(a1, 'Current: %d viewpoints (viewpoints_fast.yaml)\narrow = camera direction, circle = "done" radius %.2f m'
     % (len(VPS), R_DONE))
for v in VPS:
    if R_DONE > 0:
        a1.add_patch(plt.Circle((v['x'], v['y']), R_DONE, fill=False, ec='#7c3aed', lw=0.8, alpha=0.35))
    a1.plot(v['x'], v['y'], 'o', color='#7c3aed', ms=6)
    a1.annotate('', xy=(v['x'] + 0.45 * math.cos(v['yaw']), v['y'] + 0.45 * math.sin(v['yaw'])),
                xytext=(v['x'], v['y']), arrowprops=dict(arrowstyle='->', color='#7c3aed', lw=1.5))
    a1.text(v['x'] + 0.12, v['y'] + 0.12, str(v['id']), fontsize=9, color='#4c1d95', weight='bold')

base(a2, 'Proposed: lawnmower lane route (4 lanes + 2 crossings)\nnumbers = driving order (from blue start)')
pts = VERT + HORIZ
xs, ys = [p[0] for p in pts], [p[1] for p in pts]
a2.plot(xs[:len(VERT)], ys[:len(VERT)], '-', color='#0ea5e9', lw=2.5, label='vertical lanes')
a2.plot(xs[len(VERT) - 1:], ys[len(VERT) - 1:], '--', color='#f97316', lw=2.5, label='crossings')
for i, (x, y) in enumerate(pts):
    a2.plot(x, y, 'o', color='#0f172a', ms=5)
    a2.text(x + 0.1, y + 0.1, str(i + 1), fontsize=9, weight='bold')
for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
    a2.annotate('', xy=((x0 + x1) / 2 + 0.01 * (x1 - x0), (y0 + y1) / 2 + 0.01 * (y1 - y0)),
                xytext=((x0 + x1) / 2, (y0 + y1) / 2), arrowprops=dict(arrowstyle='-|>', color='#0f172a', lw=1.2))
a2.legend(loc='lower center', fontsize=9)
plt.tight_layout()
os.makedirs(os.path.dirname(OUT), exist_ok=True)
plt.savefig(OUT, dpi=110)
print(OUT)
