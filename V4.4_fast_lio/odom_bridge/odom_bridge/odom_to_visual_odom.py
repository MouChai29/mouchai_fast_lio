#!/usr/bin/env python3
"""
订阅 GPS/SLAM 融合里程计，转换为 px4_msgs/VehicleOdometry，
发布到 /fmu/in/vehicle_visual_odometry。
"""
import json
import math
import time

import numpy as np
import rclpy
from nav_msgs.msg import Odometry
from px4_msgs.msg import VehicleOdometry
from rclpy.node import Node
from std_msgs.msg import String


def track_position_reset(counter, previous_seq, status_seq):
    """把融合重锚定序号转换为 PX4 uint8 reset_counter，重复状态不递增。"""
    if status_seq is None:
        return counter, previous_seq
    status_seq = int(status_seq)
    if previous_seq is not None and status_seq != previous_seq:
        counter = (counter + 1) % 256
    return counter, status_seq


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
# FLU(x=前,y=左,z=上) → FRD(x=前,y=右,z=下)：绕 x 轴 180°，自逆
Q_FLU_TO_FRD = [1.0, 0.0, 0.0, 0.0]


class OdomToVisualOdom(Node):
    def __init__(self):
        super().__init__('odom_to_visual_odom')
        self.declare_parameter('odom_topic', '/localization/fused_odom')
        self.declare_parameter('status_topic', '/localization/status')
        self.declare_parameter('status_timeout', 1.0)
        odom_topic = self.get_parameter('odom_topic').value
        status_topic = self.get_parameter('status_topic').value
        self.status_timeout = float(self.get_parameter('status_timeout').value)
        self._status = None
        self._status_received_at = 0.0
        self._position_reset_seq = None
        self._reset_counter = 0
        self.sub = self.create_subscription(Odometry, odom_topic, self.callback, 10)
        self.status_sub = self.create_subscription(String, status_topic, self.on_status, 10)
        self.pub = self.create_publisher(
            VehicleOdometry, '/fmu/in/vehicle_visual_odometry', 10)
        self.get_logger().info(
            f"Fused odom → VehicleOdometry bridge ready: {odom_topic}, status={status_topic}")

    def on_status(self, msg: String):
        try:
            self._status = json.loads(msg.data)
            self._reset_counter, self._position_reset_seq = track_position_reset(
                self._reset_counter, self._position_reset_seq,
                self._status.get('position_reset_seq'))
            self._status_received_at = time.monotonic()
        except (json.JSONDecodeError, TypeError):
            self.get_logger().warning(
                "忽略无法解析的融合状态", throttle_duration_sec=2.0)

    def callback(self, msg: Odometry):
        status = self._status
        if (status is None or
                time.monotonic() - self._status_received_at > self.status_timeout):
            self.get_logger().warning(
                "融合状态缺失或过期，停止向 PX4 转发里程计", throttle_duration_sec=2.0)
            return
        source = str(status.get('source', 'NONE'))
        if status.get('hold', False) or source not in ('GPS', 'SLAM', 'FUSED'):
            self.get_logger().warning(
                f"融合无有效定位源({source})，停止向 PX4 转发里程计",
                throttle_duration_sec=2.0)
            return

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

        # GPS/PX4 回退姿态不应作为视觉姿态再反馈给 PX4（会形成自反馈并过度约束
        # EKF 姿态）；只有融合侧明确标记 SLAM 姿态可信（未被门控/退化/holding/
        # 大残差且质量有效）时才转发姿态测量。
        slam_status = status.get('slam', {})
        attitude_status = status.get('attitude', {}) or {}
        if 'slam_trusted' in attitude_status:
            orientation_valid = bool(attitude_status.get('slam_trusted', False))
        else:
            orientation_valid = (slam_status.get('valid', False) and
                                 slam_status.get('level') == 'TRACKING')
        ori = msg.pose.pose.orientation
        q_enu = [ori.x, ori.y, ori.z, ori.w]       # ROS: [x, y, z, w]
        if orientation_valid and np.all(np.isfinite(q_enu)):
            # q_ned_frd = q_ned_enu * q_enu_flu * q_flu_frd
            q_ned = quat_multiply(
                quat_multiply(Q_ENU_TO_NED, q_enu), Q_FLU_TO_FRD)  # [x, y, z, w]
            if q_ned[3] < 0.0:
                q_ned = [-v for v in q_ned]
            # VehicleOdometry.q 期望 [w, x, y, z]（PX4 Hamiltonian 约定）
            vo.q = [float(q_ned[3]), float(q_ned[0]),
                    float(q_ned[1]), float(q_ned[2])]
        else:
            vo.q = [float('nan'), 0.0, 0.0, 0.0]

        # 当前 GPS 接口只提供位置。GPS 主用时速度未知，不能向 PX4 发送高置信零速度。
        lin = msg.twist.twist.linear
        velocity_enu = [lin.x, lin.y, lin.z]
        velocity_valid = (source in ('SLAM', 'FUSED') and
                          np.all(np.isfinite(velocity_enu)))
        if velocity_valid:
            vo.velocity_frame = VehicleOdometry.VELOCITY_FRAME_NED
            vo.velocity = [float(lin.y), float(lin.x), float(-lin.z)]
        else:
            vo.velocity_frame = VehicleOdometry.VELOCITY_FRAME_UNKNOWN
            vo.velocity = [float('nan')] * 3
        # FAST-LIO 与当前 GPS 接口均未提供可信机体角速度。
        vo.angular_velocity = [float('nan')] * 3

        # --- 方差 ---
        # FAST-LIO2 pose.covariance 是 36 元素 (6×6 矩阵)
        # 取对角线: 位置方差 (0-2) + 姿态方差 (3-5)
        # EKF2 拒收 0/负方差，用合理默认值保护
        cov_in = list(msg.pose.covariance)
        cov_6x6 = np.array(cov_in).reshape(6, 6)
        pos_var = np.array([cov_6x6[0, 0], cov_6x6[1, 1], cov_6x6[2, 2]])
        vo.position_variance = np.maximum(pos_var, np.array([0.01, 0.01, 0.01])).tolist()
        ori_var = np.array([cov_6x6[3, 3], cov_6x6[4, 4], cov_6x6[5, 5]])
        if orientation_valid:
            vo.orientation_variance = np.maximum(ori_var, np.array([0.01, 0.01, 0.01])).tolist()
        else:
            vo.orientation_variance = [float('nan')] * 3

        # SLAM 或 FUSED 时转发速度；GPS 单独定位时明确标记为未知。
        if velocity_valid:
            vcov_in = list(msg.twist.covariance)
            vcov_6x6 = np.array(vcov_in).reshape(6, 6)
            vel_var = np.array([vcov_6x6[0, 0], vcov_6x6[1, 1], vcov_6x6[2, 2]])
            default_var = np.array([0.01, 0.01, 0.01])
            vo.velocity_variance = np.where(vel_var > 0, vel_var, default_var).tolist()
        else:
            vo.velocity_variance = [float('nan')] * 3

        # --- 质量 & 复位 ---
        quality_status = status.get('gps' if source == 'GPS' else 'slam', {})
        quality_score = float(quality_status.get('score', 0.0))
        vo.quality = int(round(100.0 * np.clip(quality_score, 0.0, 1.0)))
        vo.reset_counter = self._reset_counter

        self.pub.publish(vo)
        self.get_logger().info(
            f"→ VO src={source} pos=({vo.position[0]:.2f}, "
            f"{vo.position[1]:.2f}, {vo.position[2]:.2f}) "
            f"att={'valid' if orientation_valid else 'unknown'} "
            f"vel={'valid' if velocity_valid else 'unknown'}",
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
