#!/usr/bin/env python3
"""Reverse test ON THE FLOOR, measured with odometry (bench tests with the wheels up mislead: free wheels keep
coasting for seconds, and the ESC brakes instead of reversing while the motor still turns).

Each trial does what the mission does: drive forward 0.6 s at 104, stop (100), wait until the car is at rest,
then one reverse sequence; it prints how far the car really moved backward.

Needs: robot.launch.py with mission:=false perception:=false (for /odom_filtered), car_control on /cmd_vel
(press O), ~1.5 m clear in front of AND behind the car. Ctrl+C stops the car.

  python3 ~/ros2_ws/src/sar_nav/tools/diag/reverse_ground.py            # all sequences, Enter between trials
  python3 ~/ros2_ws/src/sar_nav/tools/diag/reverse_ground.py 1 1 3     # chosen sequences, in this order
"""
import math
import sys
import threading
import time

import rclpy
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry

N, F = 0.0, 0.3
SEQS = [
    ('plain: neutral 0.5 s, reverse 90', [(0.5, N), (1.2, -2.0)]),
    ('tap: neutral 0.5, 90 tap 0.3 s, neutral 0.25, reverse 90', [(0.5, N), (0.3, -2.0), (0.25, N), (1.2, -2.0)]),
    ('blip (bench test 3): fwd 0.15, neutral 0.5, 90 tap 0.3, neutral 0.25, reverse 90',
     [(0.15, F), (0.5, N), (0.3, -2.0), (0.25, N), (1.2, -2.0)]),
    ('plain 85: neutral 0.5 s, reverse 85', [(0.5, N), (1.2, -3.0)]),
    ('long wait: neutral 1.5 s, reverse 90', [(1.5, N), (1.2, -2.0)]),
    ('double-tap 85: neutral 0.5, 85 tap 0.3 s, neutral 0.3, reverse 85 for 1.2 s',
     [(0.5, N), (0.3, -3.0), (0.3, N), (1.2, -3.0)]),
    ('double-tap 85, longer: neutral 0.5, 85 tap 0.5 s, neutral 0.5, reverse 85 for 2.0 s',
     [(0.5, N), (0.5, -3.0), (0.5, N), (2.0, -3.0)]),
    ('MISSION now (= the controller): neutral 0.5, 85 for 0.8 s, neutral 0.8 s, 85 for 1.5 s',
     [(0.5, N), (0.8, -3.0), (0.8, N), (1.5, -3.0)]),
    ('like the controller: forward 105 for 1.0 s (car rolling), 85 for 0.8 s, neutral 0.8 s, 85 for 1.5 s',
     [(1.0, 1.0), (0.8, -3.0), (0.8, N), (1.5, -3.0)]),
    ('shorter roll: forward 105 for 0.5 s, 85 for 0.8 s, neutral 0.8 s, 85 for 1.5 s',
     [(0.5, 1.0), (0.8, -3.0), (0.8, N), (1.5, -3.0)]),
]


class Bench(object):
    def __init__(self, node):
        self.node = node
        self.pub = node.create_publisher(Twist, '/cmd_vel', 10)
        self.pose = None
        node.create_subscription(Odometry, '/odom_filtered', self._odom, 20)

    def _odom(self, m):
        q = m.pose.pose.orientation
        yaw = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))
        self.pose = (m.pose.pose.position.x, m.pose.pose.position.y, yaw, time.time())

    def send(self, lin, dur, rate=15.0):
        end = time.time() + dur
        while time.time() < end:
            m = Twist()
            m.linear.x = lin
            self.pub.publish(m)
            time.sleep(1.0 / rate)

    def wait_still(self, timeout=4.0):
        """Send stop until the car moved < 1 cm in 0.5 s. Returns seconds waited."""
        t0 = time.time()
        while time.time() - t0 < timeout:
            a = self.pose
            self.send(N, 0.5)
            b = self.pose
            if a and b and math.hypot(b[0] - a[0], b[1] - a[1]) < 0.01:
                break
        return time.time() - t0

    def trial(self, steps):
        self.send(F, 0.6)
        waited = self.wait_still()
        p0 = self.pose
        for d, lin in steps:
            self.send(lin, d)
        self.send(N, 0.3)
        self.wait_still(2.0)
        p1 = self.pose
        dx, dy = p1[0] - p0[0], p1[1] - p0[1]
        along = dx * math.cos(p0[2]) + dy * math.sin(p0[2])     # + forward, - backward
        return waited, along


def main():
    pick = [int(a) for a in sys.argv[1:]] or list(range(1, len(SEQS) + 1))
    rclpy.init()
    node = rclpy.create_node('reverse_ground')
    b = Bench(node)
    th = threading.Thread(target=rclpy.spin, args=(node,), daemon=True)
    th.start()
    time.sleep(1.5)
    if b.pose is None:
        print('no /odom_filtered: start robot.launch.py mission:=false perception:=false first')
        rclpy.shutdown()
        return
    results = []
    try:
        for i in pick:
            name, steps = SEQS[i - 1]
            input('\nSequence %d: %s\n  car drives ~0.3 m forward, stops, then reverses. Enter to run ' % (i, name))
            waited, along = b.trial(steps)
            verdict = 'REVERSED %.2f m' % -along if along < -0.05 else 'did NOT reverse (net %+.2f m)' % along
            print('  stopped after %.1f s; %s' % (waited, verdict))
            results.append((i, verdict))
    except (KeyboardInterrupt, EOFError):
        pass
    finally:
        b.send(N, 0.5)
        print('\nsummary:')
        for i, v in results:
            print('  sequence %d: %s' % (i, v))
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
