import time, math, rclpy, numpy as np, yaml
from PIL import Image
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import LaserScan
import tf2_ros
from rclpy.time import Time
M = '/home/nvidia/ros2_ws/src/sar_nav/maps/'
meta = yaml.safe_load(open(M + 'map.yaml')); res = meta['resolution']; ox, oy = meta['origin'][:2]
g = np.array(Image.open(M + 'map.pgm'))[::-1]; occ = g == 0
from scipy import ndimage as nd
dist = nd.distance_transform_edt(~occ) * res   # m to nearest occupied cell
rclpy.init(); n = rclpy.create_node('align'); buf = tf2_ros.Buffer(); tf2_ros.TransformListener(buf, n)
scans = []; n.create_subscription(LaserScan, '/scan', lambda m: scans.append(m), qos_profile_sensor_data)
t0 = time.time()
while time.time() - t0 < 6: rclpy.spin_once(n, timeout_sec=0.1)
s = scans[-1]
tf = buf.lookup_transform('map', s.header.frame_id, Time())
q = tf.transform.rotation; yaw = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))
tx, ty = tf.transform.translation.x, tf.transform.translation.y
a = s.angle_min + np.arange(len(s.ranges)) * s.angle_increment; r = np.array(s.ranges)
ok = np.isfinite(r) & (r > s.range_min) & (r < s.range_max)
def score(dx=0.0, dy=0.0, dyaw=0.0):
    X = tx + dx + r[ok] * np.cos(a[ok] + yaw + dyaw); Y = ty + dy + r[ok] * np.sin(a[ok] + yaw + dyaw)
    ix = ((X - ox) / res).astype(int); iy = ((Y - oy) / res).astype(int)
    inside = (ix >= 0) & (iy >= 0) & (ix < g.shape[1]) & (iy < g.shape[0])
    d = np.full(len(X), 9.0); d[inside] = dist[iy[inside], ix[inside]]
    return d
d = score()
print('camera in map: (%.2f, %.2f) heading %.0f deg' % (tx, ty, math.degrees(yaw)))
print('scan points within 10 cm of a map obstacle: %.0f%%, within 20 cm: %.0f%%, median miss %.2f m' % (
      100 * (d < 0.10).mean(), 100 * (d < 0.20).mean(), np.median(d)))
best = None
for dyaw in np.radians(np.arange(-30, 31, 2)):
    for dx in np.arange(-0.5, 0.51, 0.05):
        for dy in np.arange(-0.5, 0.51, 0.05):
            v = (score(dx, dy, dyaw) < 0.10).mean()
            if best is None or v > best[0]: best = (v, dx, dy, dyaw)
print('best fit: %.0f%% within 10 cm if shifted by dx %.2f dy %.2f dyaw %.0f deg' % (100 * best[0], best[1], best[2], math.degrees(best[3])))
# save a picture: map + scan (red) at current pose
img = np.stack([g] * 3, -1).copy()
X = tx + r[ok] * np.cos(a[ok] + yaw); Y = ty + r[ok] * np.sin(a[ok] + yaw)
ix = ((X - ox) / res).astype(int); iy = ((Y - oy) / res).astype(int); k = (ix >= 0) & (iy >= 0) & (ix < g.shape[1]) & (iy < g.shape[0])
img[iy[k], ix[k]] = [255, 0, 0]
cx, cy = int((tx - ox) / res), int((ty - oy) / res); img[max(cy-2,0):cy+3, max(cx-2,0):cx+3] = [0, 160, 255]
Image.fromarray(img[::-1]).resize((g.shape[1] * 3, g.shape[0] * 3), Image.NEAREST).save('/tmp/claude-1000/-home-nvidia/49ed5749-f7de-46ff-b00f-d295a10f90c4/scratchpad/align.png')
