import time, math, rclpy
from rclpy.qos import qos_profile_sensor_data, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import LaserScan, Image
from nav_msgs.msg import Odometry
from geometry_msgs.msg import PoseArray
rclpy.init(); n = rclpy.create_node('probe')
cnt = {}; last = {}
def cb(name):
    def f(m):
        cnt[name] = cnt.get(name, 0) + 1; last[name] = m
    return f
be = qos_profile_sensor_data
n.create_subscription(LaserScan, '/scan', cb('scan'), be)
n.create_subscription(Image, '/zed/zed_node/depth/depth_registered', cb('depth'), be)
n.create_subscription(Odometry, '/zed/zed_node/odom', cb('odom'), be)
n.create_subscription(PoseArray, '/particlecloud', cb('particles'), be)
t0 = time.time()
while time.time() - t0 < 12: rclpy.spin_once(n, timeout_sec=0.1)
dt = time.time() - t0
for k in ('scan', 'depth', 'odom', 'particles'):
    print('%-9s %5.1f Hz' % (k, cnt.get(k, 0) / dt))
s = last.get('scan')
if s:
    r = [x for x in s.ranges if math.isfinite(x) and s.range_min < x < s.range_max]
    print('scan frame %s, %d beams, %d valid, angle %.0f..%.0f deg, valid ranges %.2f..%.2f m' % (
        s.header.frame_id, len(s.ranges), len(r), math.degrees(s.angle_min), math.degrees(s.angle_max),
        min(r) if r else 0, max(r) if r else 0))
p = last.get('particles')
if p:
    xs = [q.position.x for q in p.poses]; ys = [q.position.y for q in p.poses]
    mx, my = sum(xs) / len(xs), sum(ys) / len(ys)
    print('particles %d, mean (%.2f, %.2f), spread x %.2f y %.2f m' % (len(xs), mx, my,
          (sum((x - mx) ** 2 for x in xs) / len(xs)) ** .5, (sum((y - my) ** 2 for y in ys) / len(ys)) ** .5))
