#!/usr/bin/env python3
"""
订阅 FAST-LIO2 /Odometry，转换为 px4_msgs/VehicleOdometry，
发布到 /fmu/in/vehicle_visual_odometry
"""
import rclpy
from rclpy.node import Node
from nav_msgs.msg import Odometry
from px4_msgs.msg import VehicleOdometry
import math
import numpy as np


def quat_multiply(q1, q2):
    """四元数乘法 q1 ⊗ q2，q = [x, y, z, w]（ROS 约定）"""
    x1, y1, z1, w1 = q1
    x2, y2, z2, w2 = q2
    return [
        w1*x2 + x1*w2 + y1*z2 - z1*y2,
        w1*y2 - x1*z2 + y1*w2 + z1*x2,
        w1*z2 + x1*y2 - y1*x2 + z1*w2,
        w1*w2 - x1*x2 - y1*y2 - z1*z2,
    ]


# ENU → NED 旋转四元数: 180° about [1, 1, 0]/√2（ROS [x,y,z,w] 约定）
Q_ENU_TO_NED = [1.0/math.sqrt(2), 1.0/math.sqrt(2), 0.0, 0.0]


class OdomToVisualOdom(Node):
    def __init__(self):
        super().__init__('odom_to_visual_odom')
        self.sub = self.create_subscription(
            Odometry, '/Odometry', self.callback, 10)
        self.pub = self.create_publisher(
            VehicleOdometry, '/fmu/in/vehicle_visual_odometry', 10)
        self.get_logger().info("Odom → VehicleOdometry bridge ready")

    def callback(self, msg: Odometry):
        vo = VehicleOdometry()

        # --- 时间戳 ---
        now_ns = self.get_clock().now().nanoseconds
        vo.timestamp = int(now_ns // 1000)          # 微秒
        vo.timestamp_sample = vo.timestamp

        # --- 参考系 ---
        vo.pose_frame = VehicleOdometry.POSE_FRAME_NED

        # --- 位置: ENU → NED ---
        pos = msg.pose.pose.position
        # ENU: x=E y=N z=U  →  NED: x=N y=E z=D
        vo.position = [float(pos.y), float(pos.x), float(-pos.z)]

        # --- 姿态: ENU → NED ---
        ori = msg.pose.pose.orientation
        q_enu = [ori.x, ori.y, ori.z, ori.w]       # ROS: [x, y, z, w]
        q_ned = quat_multiply(Q_ENU_TO_NED, q_enu)  # [x, y, z, w]
        # VehicleOdometry.q 期望 [w, x, y, z]（PX4 Hamiltonian 约定）
        vo.q = [float(q_ned[3]), float(q_ned[0]),
                float(q_ned[1]), float(q_ned[2])]

        # --- 速度: ENU → NED ---
        vo.velocity_frame = VehicleOdometry.VELOCITY_FRAME_NED
        lin = msg.twist.twist.linear
        vo.velocity = [float(lin.y), float(lin.x), float(-lin.z)]
        ang = msg.twist.twist.angular
        vo.angular_velocity = [float(ang.y), float(ang.x), float(-ang.z)]

        # --- 方差 ---
        # FAST-LIO2 pose.covariance 是 36 元素 (6×6 矩阵)
        # 取对角线: 位置方差 (0-2) + 姿态方差 (3-5)
        # EKF2 拒收 0/负方差，用合理默认值保护
        cov_in = list(msg.pose.covariance)
        cov_6x6 = np.array(cov_in).reshape(6, 6)
        pos_var = np.array([cov_6x6[0, 0], cov_6x6[1, 1], cov_6x6[2, 2]])
        vo.position_variance = np.maximum(pos_var, np.array([0.01, 0.01, 0.01])).tolist()
        ori_var = np.array([cov_6x6[3, 3], cov_6x6[4, 4], cov_6x6[5, 5]])
        vo.orientation_variance = np.maximum(ori_var, np.array([0.01, 0.01, 0.01])).tolist()

        # twist.covariance → velocity_variance
        # FAST-LIO 不填充 twist.covariance（恒为 0），EKF2 会拒收 0 方差，
        # 因此取对角线，若为 0 则用合理默认值
        vcov_in = list(msg.twist.covariance)
        vcov_6x6 = np.array(vcov_in).reshape(6, 6)
        vel_var = np.array([vcov_6x6[0, 0], vcov_6x6[1, 1], vcov_6x6[2, 2]])
        default_var = np.array([0.01, 0.01, 0.01])
        vo.velocity_variance = np.where(vel_var > 0, vel_var, default_var).tolist()

        # --- 质量 & 复位 ---
        vo.quality = 100
        vo.reset_counter = 0

        self.pub.publish(vo)
        self.get_logger().info(
            f"→ VO pos=({vo.position[0]:.2f}, "
            f"{vo.position[1]:.2f}, {vo.position[2]:.2f})",
            throttle_duration_sec=1.0)


def main():
    rclpy.init()
    node = OdomToVisualOdom()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
