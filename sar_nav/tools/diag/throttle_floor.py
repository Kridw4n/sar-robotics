#!/usr/bin/env python3
"""Slow-speed test ON THE FLOOR: which throttle values below 104 still move the car, and how fast.

car_control can only send 104 as its slowest forward step, so this publishes straight to the Arduino
(micro_ros_arduino_subscriber, steering*1000 + throttle). car_control publishes there too, so STOP the
car_control launch (Ctrl+C) during this test and start it again afterwards:
    ros2 launch car_control car_control.launch.py

Needs: robot.launch.py start_color:=<c> mission:=false perception:=false (for /odom_filtered),
~2 m clear in front of the car. Ctrl+C stops the car.

  python3 throttle_floor.py               # the default trials, Enter between them
  python3 throttle_floor.py 103 102       # from standstill, these throttles
Trials named like 'r103' first roll at 104 for 0.6 s, then hold 103 (does it keep going once rolling?).
"""
import math
import sys
import threading
import time

import rclpy
from nav_msgs.msg import Odometry
from std_msgs.msg import Int32

STEER = 97
STOP = 100


class T(object):
    def __init__(self, node):
        self.pub = node.create_publisher(Int32, 'micro_ros_arduino_subscriber', 10)
        self.pose = None
        node.create_subscription(Odometry, '/odom_filtered', self._odom, 20)

    def _odom(self, m):
        self.pose = (m.pose.pose.position.x, m.pose.pose.position.y)

    def send(self, thr, dur, rate=20.0):
        end = time.time() + dur
        while time.time() < end:
            self.pub.publish(Int32(data=STEER * 1000 + int(thr)))
            time.sleep(1.0 / rate)

    def dist(self, a):
        b = self.pose
        return math.hypot(b[0] - a[0], b[1] - a[1]) if a and b else float('nan')

    def trial(self, name):
        roll = name.startswith('r')
        thr = int(name.lstrip('r'))
        self.send(STOP, 1.5)                      # at rest
        a = self.pose
        if a is None:
            print('  no /odom_filtered: is robot.launch running?')
            return
        if roll:
            self.send(104, 0.6)
        b = self.pose
        marks = []
        t0 = time.time()
        for k in range(6):                        # 3 s at thr, distance every 0.5 s
            self.send(thr, 0.5)
            marks.append(self.dist(b))
        held = time.time() - t0
        c = self.pose
        self.send(STOP, 2.0)
        coast = self.dist(c)
        v = (marks[-1] - marks[1]) / 2.5 if len(marks) > 1 else float('nan')
        print('  %s: moved %s m during the %.1f s at %d (%.2f m/s average over the last 2.5 s), coasted %.2f m'
              % (name, ' '.join('%.2f' % m for m in marks), held, thr, v, coast))


def main():
    trials = sys.argv[1:] or ['104', '103', '102', 'r103', 'r102']
    rclpy.init()
    n = rclpy.create_node('throttle_floor')
    threading.Thread(target=rclpy.spin, args=(n,), daemon=True).start()
    t = T(n)
    time.sleep(1.0)
    print('Car_control must be STOPPED for this test. Trials: %s' % trials)
    try:
        for name in trials:
            input('\nPut the car back with ~2 m clear in front, Enter for trial %s ... ' % name)
            t.trial(name)
    except (KeyboardInterrupt, EOFError):
        pass
    finally:
        t.send(STOP, 0.5)
        print('\nstopped. Start car_control again:  ros2 launch car_control car_control.launch.py')
        n.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
