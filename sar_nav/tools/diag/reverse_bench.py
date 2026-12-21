#!/usr/bin/env python3
"""Bench test of reverse sequences through car_control. WHEELS OFF THE GROUND.

Needs: car_control restarted after the 2026-12-04 rebuild (strong-reverse band, linear.x -1..-3 -> throttle
95..85), handed over to /cmd_vel (press O), and NO robot.launch.py running (the mission also publishes /cmd_vel).

  python3 ~/ros2_ws/src/sar_nav/tools/diag/reverse_bench.py          # all tests, Enter between them
  python3 ~/ros2_ws/src/sar_nav/tools/diag/reverse_bench.py 2 3 2    # tests 2, 3, 2 in that order

Watch the rear wheels: note for each test whether they spin BACKWARD, and how soon. Ctrl+C stops the car.
"""
import sys
import time

import rclpy
from geometry_msgs.msg import Twist

N, F = 0.0, 0.3         # neutral (100), slow forward (104)

# (name, [(seconds, linear.x), ...]); the steering stays straight
TESTS = [
    ('old mission sequence, throttle 95',
     [(0.25, N), (0.15, -0.7), (0.25, N), (2.0, -0.7)]),
    ('new default: neutral, 0.3 s tap, neutral, reverse at throttle 90',
     [(0.25, N), (0.3, -2.0), (0.25, N), (2.0, -2.0)]),
    ('forward blip first (like the driver), then the new default at 90',
     [(0.15, F), (0.25, N), (0.25, N), (0.3, -2.0), (0.25, N), (2.0, -2.0)]),
    ('straight reverse at 90, no sequence',
     [(2.0, -2.0)]),
    ('longer neutrals (0.5 s) and taps, at 90',
     [(0.5, N), (0.3, -2.0), (0.5, N), (2.0, -2.0)]),
    ('new default sequence at throttle 85 (full stick)',
     [(0.25, N), (0.3, -3.0), (0.25, N), (2.0, -3.0)]),
    ('copy of the joystick reverse that worked: neutral, straight 85 for 0.7 s',
     [(1.0, N), (0.7, -3.0)]),
    ('straight 85 for 1.5 s',
     [(1.0, N), (1.5, -3.0)]),
    ('after forward: brake 85 for 0.5 s, neutral 1.0 s, reverse 85',
     [(0.3, F), (0.5, N), (0.5, -3.0), (1.0, N), (1.5, -3.0)]),
    ('the MISSION sequence now (= test 3): blip 104 0.15 s, neutral 0.5, 90 0.3 s, neutral 0.25, reverse 90',
     [(0.15, F), (0.5, N), (0.3, -2.0), (0.25, N), (2.0, -2.0)]),
]


def run(pub, steps, rate=15.0):
    for dur, lin in steps:
        t_end = time.time() + dur
        while time.time() < t_end:
            m = Twist()
            m.linear.x = lin
            pub.publish(m)
            time.sleep(1.0 / rate)
    for _ in range(10):
        pub.publish(Twist())
        time.sleep(0.05)


def main():
    pick = [int(a) for a in sys.argv[1:]]
    rclpy.init()
    node = rclpy.create_node('reverse_bench')
    pub = node.create_publisher(Twist, '/cmd_vel', 10)
    time.sleep(1.0)  # let discovery connect car_control
    try:
        # tests run in the order given on the command line (repeats allowed), else all in order
        for i in (pick or range(1, len(TESTS) + 1)):
            name, steps = TESTS[i - 1]
            seq = ', '.join('%s %.2fs' % ('neutral' if l == 0 else ('fwd 104' if l > 0 else
                            'rev %d' % int(100 + 5 * l + 0.5) if l < -1 else 'rev 95'), d) for d, l in steps)
            input('\nTest %d: %s\n  %s\n  Enter to run (Ctrl+C to quit) ' % (i, name, seq))
            run(pub, steps)
            print('  done: did the wheels spin backward? (write it down)')
    except (KeyboardInterrupt, EOFError):
        pass
    finally:
        for _ in range(10):
            pub.publish(Twist())
            time.sleep(0.05)
        node.destroy_node()
        rclpy.shutdown()
        print('\nstopped')


if __name__ == '__main__':
    main()
