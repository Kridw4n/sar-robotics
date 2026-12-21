import time, math, rclpy, sys
from rclpy.qos import qos_profile_sensor_data
from nav_msgs.msg import Odometry
from geometry_msgs.msg import PoseWithCovarianceStamped
rclpy.init(); n = rclpy.create_node('locrec'); f = open(sys.argv[1], 'w'); f.write('t,src,x,y,yaw\n')
def yaw(q): return math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))
def w(src):
    def cb(m):
        p = m.pose.pose; f.write('%.3f,%s,%.3f,%.3f,%.3f\n' % (time.time(), src, p.position.x, p.position.y, yaw(p.orientation))); f.flush()
    return cb
n.create_subscription(Odometry, '/odom_filtered', w('odom'), qos_profile_sensor_data)
n.create_subscription(PoseWithCovarianceStamped, '/amcl_pose', w('amcl'), 10)
rclpy.spin(n)
