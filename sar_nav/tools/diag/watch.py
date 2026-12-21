import time, math, rclpy, numpy as np, yaml
from PIL import Image
from scipy import ndimage as nd
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import LaserScan
from geometry_msgs.msg import PoseArray, PoseWithCovarianceStamped
import tf2_ros
from rclpy.time import Time
M = '/home/nvidia/ros2_ws/src/sar_nav/maps/'
meta = yaml.safe_load(open(M + 'map.yaml')); res = meta['resolution']; ox, oy = meta['origin'][:2]
g = np.array(Image.open(M + 'map.pgm'))[::-1]; dist = nd.distance_transform_edt(~(g == 0)) * res
rclpy.init(); n = rclpy.create_node('locwatch'); buf = tf2_ros.Buffer(); tf2_ros.TransformListener(buf, n)
st = {}
n.create_subscription(LaserScan, '/scan', lambda m: st.__setitem__('scan', m), qos_profile_sensor_data)
n.create_subscription(PoseArray, '/particlecloud', lambda m: st.__setitem__('pc', m), qos_profile_sensor_data)
n.create_subscription(PoseWithCovarianceStamped, '/amcl_pose', lambda m: st.__setitem__('pose', m), 10)
last = 0; lastp = None; lastprint = 0; hist = []
while rclpy.ok():
    rclpy.spin_once(n, timeout_sec=0.1)
    if time.time() - last < 2 or 'scan' not in st: continue
    last = time.time(); s = st['scan']
    try:
        tf = buf.lookup_transform('map', s.header.frame_id, Time())
    except Exception as e:
        print('no map->camera TF yet', flush=True); continue
    q = tf.transform.rotation; yaw = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))
    tx, ty = tf.transform.translation.x, tf.transform.translation.y
    a = s.angle_min + np.arange(len(s.ranges)) * s.angle_increment; r = np.array(s.ranges)
    ok = np.isfinite(r) & (r > s.range_min) & (r < s.range_max)
    X = tx + r[ok] * np.cos(a[ok] + yaw); Y = ty + r[ok] * np.sin(a[ok] + yaw)
    ix = ((X - ox) / res).astype(int); iy = ((Y - oy) / res).astype(int)
    k = (ix >= 0) & (iy >= 0) & (ix < g.shape[1]) & (iy < g.shape[0]); d = np.full(len(X), 9.0); d[k] = dist[iy[k], ix[k]]
    spread = ''
    if 'pc' in st:
        P = np.array([[p.position.x, p.position.y] for p in st['pc'].poses]); spread = 'particles spread %.2f m' % P.std(0).max()
    hist.append(((d < 0.10).mean() if len(d) else 0, np.median(d) if len(d) else 9))
    moved = lastp is None or math.hypot(tx - lastp[0], ty - lastp[1]) > 0.5 or abs(math.degrees(yaw - lastp[2])) > 30
    if not moved and time.time() - lastprint < 60: continue
    lastp = (tx, ty, yaw); lastprint = time.time()
    avg = np.mean([h[0] for h in hist]) * 100; hist.clear()
    print('[avg since last %.0f%%] ' % avg + 'pose (%.2f, %.2f) %4.0f deg | scan on map: %2.0f%% within 10cm, median miss %.2f m | %s' % (
        tx, ty, math.degrees(yaw), 100 * (d < 0.10).mean(), np.median(d) if len(d) else -1, spread), flush=True)
