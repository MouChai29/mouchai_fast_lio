"""Synthetic GPS + SLAM + FAST-LIO quality source for simulation verification."""
import json
import math

import rclpy
from rclpy.node import Node
from nav_msgs.msg import Odometry
from sensor_msgs.msg import NavSatFix, NavSatStatus
from std_msgs.msg import String

from .geo import enu_to_lla

# scenario name -> list of (start_time, end_time, gps_on, slam_on, gps_quality)
# gps_quality: "good" (EXCELLENT), "degraded" (GOOD, not enough to be primary), "lost"
SCENARIOS = {
    'gps_good': [(0.0, 1e9, True, True, 'good')],
    'gps_lost': [(0.0, 4.0, True, True, 'good'),
                 (4.0, 1e9, False, True, 'lost')],
    'slam_fail': [(0.0, 4.0, True, True, 'degraded'),
                  (4.0, 1e9, True, False, 'degraded')],
    'both_fail': [(0.0, 4.0, True, True, 'good'),
                  (4.0, 1e9, False, False, 'lost')],
    'sequence': [
        (0.0, 4.0, True, True, 'good'),
        (4.0, 8.0, False, True, 'lost'),
        (8.0, 12.0, True, True, 'good'),
        (12.0, 16.0, True, False, 'degraded'),
        (16.0, 20.0, False, False, 'lost'),
        (20.0, 1e9, True, True, 'good'),
    ],
}


class GpsSlamSimSource(Node):
    def __init__(self):
        super().__init__('gps_slam_sim_source')
        self.declare_parameter('scenario', 'sequence')
        self.declare_parameter('publish_rate', 12.0)
        self.declare_parameter('origin_lat', 30.0)
        self.declare_parameter('origin_lon', 120.0)
        self.declare_parameter('origin_alt', 10.0)
        self.scenario = self.get_parameter('scenario').value
        if self.scenario not in SCENARIOS:
            self.scenario = 'sequence'
        self.origin = (
            self.get_parameter('origin_lat').value,
            self.get_parameter('origin_lon').value,
            self.get_parameter('origin_alt').value,
        )
        rate = max(self.get_parameter('publish_rate').value, 1.0)
        self.pub_fix = self.create_publisher(NavSatFix, '/gps/fix', 10)
        self.pub_gps_q = self.create_publisher(String, '/gps/quality', 10)
        self.pub_odom = self.create_publisher(Odometry, '/Odometry', 10)
        self.pub_truth = self.create_publisher(Odometry, '/sim/ground_truth', 10)
        self.pub_slam_q = self.create_publisher(String, '/slam/quality', 10)
        self.start = self.get_clock().now().nanoseconds * 1e-9
        self.create_timer(1.0 / rate, self._tick)
        self.get_logger().info(
            f'gps_slam_sim_source started: scenario={self.scenario}, rate={rate}Hz')

    def _phase(self, t):
        for t0, t1, gps_on, slam_on, gps_quality in SCENARIOS[self.scenario]:
            if t0 <= t < t1:
                return gps_on, slam_on, gps_quality
        return False, False, 'lost'

    def _truth(self, t):
        # Circle of radius 8 m, 1.2 m/s, smooth heading
        omega = 0.15
        radius = 8.0
        theta = omega * t
        x = radius * math.sin(theta)
        y = radius * (1.0 - math.cos(theta))
        z = 1.5 + 0.1 * math.sin(0.5 * t)
        vx = radius * omega * math.cos(theta)
        vy = radius * omega * math.sin(theta)
        vz = 0.05 * math.cos(0.5 * t)
        yaw = theta
        quat = (0.0, 0.0, math.sin(yaw * 0.5), math.cos(yaw * 0.5))
        return (x, y, z), (vx, vy, vz), quat

    def _tick(self):
        now_msg = self.get_clock().now()
        t = now_msg.nanoseconds * 1e-9 - self.start
        gps_on, slam_on, gps_quality = self._phase(t)
        pos, vel, quat = self._truth(t)
        stamp = now_msg.to_msg()

        truth = Odometry()
        truth.header.stamp = stamp
        truth.header.frame_id = 'camera_init'
        truth.child_frame_id = 'body'
        truth.pose.pose.position.x = pos[0]
        truth.pose.pose.position.y = pos[1]
        truth.pose.pose.position.z = pos[2]
        truth.pose.pose.orientation.x = quat[0]
        truth.pose.pose.orientation.y = quat[1]
        truth.pose.pose.orientation.z = quat[2]
        truth.pose.pose.orientation.w = quat[3]
        truth.twist.twist.linear.x = vel[0]
        truth.twist.twist.linear.y = vel[1]
        truth.twist.twist.linear.z = vel[2]
        self.pub_truth.publish(truth)

        if gps_on:
            gpos = (
                pos[0] + 0.03 * math.sin(7.0 * t),
                pos[1] + 0.03 * math.cos(5.0 * t),
                pos[2] + 0.02 * math.sin(3.0 * t),
            )
            lat, lon, alt = enu_to_lla(
                gpos[0], gpos[1], gpos[2], *self.origin)
            fix = NavSatFix()
            fix.header.stamp = stamp
            fix.header.frame_id = 'gps'
            fix.status.status = NavSatStatus.STATUS_FIX
            fix.status.service = NavSatStatus.SERVICE_GPS
            fix.latitude = lat
            fix.longitude = lon
            fix.altitude = alt
            fix.position_covariance_type = NavSatFix.COVARIANCE_TYPE_APPROXIMATED
            fix.position_covariance[0] = 0.25
            fix.position_covariance[4] = 0.25
            fix.position_covariance[8] = 0.64
            self.pub_fix.publish(fix)
            q = String()
            if gps_quality == 'degraded':
                q.data = json.dumps(
                    {'satellites': 8, 'hdop': 1.8, 'snr': 28.0})
            else:
                q.data = json.dumps(
                    {'satellites': 14, 'hdop': 0.8, 'snr': 42.0})
            self.pub_gps_q.publish(q)
        else:
            q = String()
            q.data = json.dumps(
                {'satellites': 0, 'hdop': 99.0, 'snr': 0.0, 'state': 'lost'})
            self.pub_gps_q.publish(q)

        if slam_on:
            odom = Odometry()
            odom.header.stamp = stamp
            odom.header.frame_id = 'camera_init'
            odom.child_frame_id = 'body'
            odom.pose.pose.position.x = pos[0] + 0.02 * math.sin(5.0 * t)
            odom.pose.pose.position.y = pos[1] + 0.02 * math.cos(4.0 * t)
            odom.pose.pose.position.z = pos[2] + 0.01 * math.sin(2.0 * t)
            odom.pose.pose.orientation.x = quat[0]
            odom.pose.pose.orientation.y = quat[1]
            odom.pose.pose.orientation.z = quat[2]
            odom.pose.pose.orientation.w = quat[3]
            odom.twist.twist.linear.x = vel[0]
            odom.twist.twist.linear.y = vel[1]
            odom.twist.twist.linear.z = vel[2]
            self.pub_odom.publish(odom)
            q = String()
            q.data = json.dumps({
                'features_matched': 80,
                'tracking_success_rate': 0.98,
                'relocalization_state': 'tracking',
            })
            self.pub_slam_q.publish(q)
        else:
            q = String()
            q.data = json.dumps({
                'features_matched': 0,
                'tracking_success_rate': 0.0,
                'relocalization_state': 'lost',
            })
            self.pub_slam_q.publish(q)


def main(args=None):
    rclpy.init(args=args)
    node = GpsSlamSimSource()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
