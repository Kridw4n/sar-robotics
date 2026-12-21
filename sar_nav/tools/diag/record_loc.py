#!/usr/bin/env python3
"""Record localisation during a mission run, to find out WHY the position jumps.

Logs at 15 Hz: TF map->odom (the AMCL correction), /odom_filtered, raw ZED odom, /amcl_pose, the scan (valid beams,
nearest range) and the throttle sent to the Arduino. At the end it lists every jump (pose step > 0.25 m in one
sample) and says whether it came from AMCL (map->odom changed) or from the odometry.

  python3 ~/ros2_ws/src/sar_nav/tools/diag/record_loc.py ~/loc_rec.txt
  (Ctrl+C to stop; run it next to robot.launch.py mission:=true)
"""
import math
import sys
import time

import rclpy
import tf2_ros
from geometry_msgs.msg import PoseWithCovarianceStamped
from nav_msgs.msg import Odometry
from rclpy.qos import qos_profile_sensor_data
from rclpy.time import Time
from sensor_msgs.msg import LaserScan
from std_msgs.msg import Int32
from geometry_msgs.msg import Twist


def yaw(q):
    return math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))


def compose(a, b):
    """pose a (x, y, th) then b in a's frame"""
    c, s = math.cos(a[2]), math.sin(a[2])
    return (a[0] + c * b[0] - s * b[1], a[1] + s * b[0] + c * b[1], a[2] + b[2])


def main():
    out = sys.argv[1] if len(sys.argv) > 1 else 'loc_rec.txt'
    rclpy.init()
    n = rclpy.create_node('record_loc')
    buf = tf2_ros.Buffer()
    tf2_ros.TransformListener(buf, n)
    st = {'odom': None, 'raw': None, 'amcl': None, 'amcl_n': 0, 'scan': (0, float('nan')), 'thr': None}

    def on_odom(m):
        st['odom'] = (m.pose.pose.position.x, m.pose.pose.position.y, yaw(m.pose.pose.orientation))

    def on_raw(m):
        st['raw'] = (m.pose.pose.position.x, m.pose.pose.position.y, yaw(m.pose.pose.orientation))

    def on_amcl(m):
        p = m.pose.pose
        st['amcl'] = (p.position.x, p.position.y, yaw(p.orientation),
                      math.sqrt(max(m.pose.covariance[0], 0) + max(m.pose.covariance[7], 0)))
        st['amcl_n'] += 1

    def on_scan(m):
        v = [r for r in m.ranges if m.range_min < r < m.range_max and math.isfinite(r)]
        st['scan'] = (len(v), min(v) if v else float('nan'))

    def on_ard(m):
        st['thr'] = m.data % 1000
        st['steer'] = m.data // 1000

    def on_cmd(m):
        st['cmd'] = (m.linear.x, m.angular.z)

    n.create_subscription(Odometry, '/odom_filtered', on_odom, 20)
    n.create_subscription(Odometry, '/zed/zed_node/odom', on_raw, qos_profile_sensor_data)
    n.create_subscription(PoseWithCovarianceStamped, '/amcl_pose', on_amcl, 20)
    n.create_subscription(LaserScan, '/scan', on_scan, qos_profile_sensor_data)
    n.create_subscription(Int32, 'micro_ros_arduino_subscriber', on_ard, 50)
    n.create_subscription(Twist, '/cmd_vel', on_cmd, 50)
    rows = []
    f = open(out, 'w')
    f.write('t mo_x mo_y mo_th odom_x odom_y raw_x raw_y pose_x pose_y amcl_n amcl_std scan_n scan_min throttle steer cmd_lin cmd_ang\n')
    t0 = time.time()
    print('recording to %s, Ctrl+C to stop' % out)
    nxt = t0
    try:
        while rclpy.ok():
            rclpy.spin_once(n, timeout_sec=0.01)
            if time.time() < nxt:
                continue
            nxt += 1.0 / 15
            try:
                tf = buf.lookup_transform('map', 'odom', Time())
                mo = (tf.transform.translation.x, tf.transform.translation.y, yaw(tf.transform.rotation))
            except Exception:  # noqa: BLE001
                continue
            o, r = st['odom'], st['raw']
            if o is None:
                continue
            p = compose(mo, o)
            a = st['amcl']
            row = (time.time() - t0, mo[0], mo[1], mo[2], o[0], o[1], r[0] if r else float('nan'),
                   r[1] if r else float('nan'), p[0], p[1], st['amcl_n'], a[3] if a else float('nan'),
                   st['scan'][0], st['scan'][1], st['thr'] if st['thr'] is not None else -1,
                   st.get('steer', -1), st.get('cmd', (0.0, 0.0))[0], st.get('cmd', (0.0, 0.0))[1])
            rows.append(row)
            f.write(' '.join('%.3f' % v if isinstance(v, float) else str(v) for v in row) + '\n')
    except KeyboardInterrupt:
        pass
    f.close()
    print('\n%d samples, %.0f s' % (len(rows), rows[-1][0] if rows else 0))
    print('jumps (pose moved > 0.25 m between two samples):')
    for a, b in zip(rows, rows[1:]):
        dp = math.hypot(b[8] - a[8], b[9] - a[9])
        if dp > 0.25:
            dmo = math.hypot(b[1] - a[1], b[2] - a[2])
            dod = math.hypot(b[4] - a[4], b[5] - a[5])
            draw = math.hypot(b[6] - a[6], b[7] - a[7])
            print('  %6.1f s  pose %.2f m | AMCL correction %.2f m, odom %.2f m, raw ZED %.2f m | '
                  'amcl std %.2f, scan beams %d nearest %.2f m, throttle %d -> %s' % (
                      b[0], dp, dmo, dod, draw, b[11], b[12], b[13], b[14],
                      'AMCL' if dmo > dod else 'ODOMETRY'))


if __name__ == '__main__':
    main()
