#!/usr/bin/env python3
"""Record what the Arduino receives (steering/throttle) together with the car's motion, to find out which
throttle sequence really reverses the car ON THE FLOOR (e.g. while driving with the controller).

Needs robot.launch.py running (for /odom_filtered). Writes a text file and, at the end, a summary of every
stretch where the car moved backward and the throttle values that led to it.

  python3 ~/ros2_ws/src/sar_nav/tools/diag/record_drive.py ~/drive_rec.txt 120
"""
import math
import sys
import time

import rclpy
from nav_msgs.msg import Odometry
from rclpy.qos import qos_profile_sensor_data
from std_msgs.msg import Int32


def main():
    out, dur = sys.argv[1], float(sys.argv[2]) if len(sys.argv) > 2 else 120.0
    rclpy.init()
    n = rclpy.create_node('record_drive')
    t0 = time.time()
    ard, odo, raw = [], [], []
    f = open(out, 'w')

    def on_ard(m):
        ard.append((time.time() - t0, m.data % 1000, m.data // 1000))
        f.write('%.3f ARD throttle %d steer %d\n' % (ard[-1][0], ard[-1][1], ard[-1][2]))

    def on_odom(m):
        q = m.pose.pose.orientation
        yaw = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))
        odo.append((time.time() - t0, m.pose.pose.position.x, m.pose.pose.position.y, yaw))
        f.write('%.3f ODOM %.3f %.3f %.3f\n' % odo[-1])

    def on_raw(m):
        q = m.pose.pose.orientation
        yaw = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))
        raw.append((time.time() - t0, m.pose.pose.position.x, m.pose.pose.position.y, yaw))
        f.write('%.3f RAW %.3f %.3f %.3f\n' % raw[-1])

    n.create_subscription(Odometry, '/zed/zed_node/odom', on_raw, qos_profile_sensor_data)
    n.create_subscription(Int32, 'micro_ros_arduino_subscriber', on_ard, 50)
    n.create_subscription(Odometry, '/odom_filtered', on_odom, 20)
    print('recording %.0f s to %s ... drive now (Ctrl+C to stop early)' % (dur, out))
    try:
        while time.time() - t0 < dur:
            rclpy.spin_once(n, timeout_sec=0.1)
    except KeyboardInterrupt:
        pass
    f.close()
    n.destroy_node()
    rclpy.shutdown()

    # motion along the heading in 0.2 s windows; report backward stretches and the throttle before/during them
    if len(odo) < 3 or not ard:
        print('not enough data (odom %d, arduino %d)' % (len(odo), len(ard)))
        return
    def along(series, t):
        """distance along the first heading of the series since its start, at time t"""
        if not series:
            return float('nan')
        a = series[0]
        b = [s for s in series if s[0] <= t]
        b = b[-1] if b else a
        return (b[1] - a[1]) * math.cos(a[3]) + (b[2] - a[2]) * math.sin(a[3])
    print('\n  time   throttle   raw ZED odom   filtered odom   (m along the starting heading)')
    tt = 0.0
    while tt <= min(dur, ard[-1][0]):
        thr = [a[1] for a in ard if a[0] <= tt]
        print('  %5.1f s   %3s      %+7.3f        %+7.3f' % (tt, thr[-1] if thr else '-', along(raw, tt), along(odo, tt)))
        tt += 0.5
    print('\nthrottle changes:')
    prev = None
    for t, thr, st in ard:
        if thr != prev:
            print('  %7.2f s  throttle %d (steer %d)' % (t, thr, st))
            prev = thr
    print('\nbackward motion (car moving backward faster than 3 cm/s):')
    j0 = 0
    back = []
    for i in range(1, len(odo)):
        while odo[i][0] - odo[j0][0] > 0.2:
            j0 += 1
        a, b = odo[j0], odo[i]
        dt = b[0] - a[0]
        if dt <= 0.05:
            continue
        v = ((b[1] - a[1]) * math.cos(a[3]) + (b[2] - a[2]) * math.sin(a[3])) / dt
        back.append((b[0], v))
    run = None
    for t, v in back + [(1e9, 0.0)]:
        if v < -0.03 and run is None:
            run = [t, t, v]
        elif v < -0.03:
            run[1], run[2] = t, min(run[2], v)
        elif run is not None:
            thr = [a for a in ard if run[0] - 1.5 <= a[0] <= run[1]]
            seq = []
            for a in thr:
                if not seq or seq[-1][1] != a[1]:
                    seq.append((a[0], a[1]))
            print('  %7.2f-%.2f s  up to %.2f m/s backward; throttle before/during: %s' % (
                run[0], run[1], -run[2], ', '.join('%d@%.1f' % (th, tt) for tt, th in seq)))
            run = None


if __name__ == '__main__':
    main()
