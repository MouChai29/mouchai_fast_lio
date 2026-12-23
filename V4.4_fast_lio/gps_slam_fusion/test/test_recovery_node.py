import json
import math
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import rclpy
from sensor_msgs.msg import NavSatFix
from std_msgs.msg import String

from gps_slam_fusion.geo import enu_to_lla
from gps_slam_fusion.node import (
    LocalizationFusionNode,
    _quat_mul,
    _quat_rotate,
)


class RecoveryPriorNodeTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rclpy.init()

    @classmethod
    def tearDownClass(cls):
        rclpy.shutdown()

    def setUp(self):
        self.node = LocalizationFusionNode()
        self.published = []
        self.publisher_patch = patch.object(
            self.node.pub_recovery, 'publish', side_effect=self.published.append)
        self.publisher_patch.start()

    def tearDown(self):
        self.publisher_patch.stop()
        self.node.destroy_node()

    def _gps_fallback(self, now, position=(10.0, 20.0, 30.0), velocity=(0.0, 0.0, 0.0),
                      slam_orientation=(0.0, 0.0, 0.0, 1.0)):
        core = self.node.core
        core.update_gps_fix(now, position, velocity, 0,
                            satellites=14, hdop=0.8, snr=42.0)
        core.update_slam_sample(now, (100.0, -50.0, 5.0), slam_orientation)
        core.update_slam_quality(now, 0, 0.0, 'lost')
        self.assertEqual(core.update(now).source, 'GPS')

    def test_inverse_transform_with_yaw_offset_and_nonidentity_attitude(self):
        yaw = 0.7
        yaw_q = (0.0, 0.0, math.sin(yaw / 2.0), math.cos(yaw / 2.0))
        yaw_inv = (0.0, 0.0, -math.sin(yaw / 2.0), math.cos(yaw / 2.0))
        self.node.slam_yaw_quat = yaw_q
        self.node.slam_yaw_inv_quat = yaw_inv
        self.node.slam_offset = (10.0, -4.0, 2.0)

        expected_pos = (1.0, 2.0, 3.0)
        expected_vel = (0.4, -0.5, 0.6)
        raw_q = (0.1, -0.2, 0.3, 0.92736184955)
        rotated_pos = _quat_rotate(yaw_q, expected_pos)
        gps_pos = tuple(rotated_pos[i] + self.node.slam_offset[i] for i in range(3))
        gps_vel = _quat_rotate(yaw_q, expected_vel)
        local_q = _quat_mul(yaw_q, raw_q)
        self._gps_fallback(100.0, gps_pos, gps_vel, local_q)

        self.node._publish_recovery_prior(100.0)
        self.assertEqual(len(self.published), 1)
        msg = self.published[0]
        self.assertEqual(msg.header.frame_id, 'camera_init')
        actual_pos = (msg.pose.pose.position.x, msg.pose.pose.position.y,
                      msg.pose.pose.position.z)
        actual_vel = (msg.twist.twist.linear.x, msg.twist.twist.linear.y,
                      msg.twist.twist.linear.z)
        actual_q = (msg.pose.pose.orientation.x, msg.pose.pose.orientation.y,
                    msg.pose.pose.orientation.z, msg.pose.pose.orientation.w)
        for actual, expected in zip(actual_pos, expected_pos):
            self.assertAlmostEqual(actual, expected, places=6)
        for actual, expected in zip(actual_vel, expected_vel):
            self.assertAlmostEqual(actual, expected, places=6)
        for actual, expected in zip(actual_q, raw_q):
            self.assertAlmostEqual(actual, expected, places=6)
        self.assertEqual(msg.pose.covariance[21], 999.0)
        self.assertEqual(msg.pose.covariance[28], 999.0)
        self.assertEqual(msg.pose.covariance[35], 999.0)

    def test_reliable_slam_and_mapping_mode_suppress_prior(self):
        self._gps_fallback(100.0)
        self.node._publish_recovery_prior(100.0)
        self.assertEqual(len(self.published), 1)

        core = self.node.core
        core.update_slam_sample(100.1, (10.0, 20.0, 30.0))
        core.update_slam_quality(100.1, 100, 0.98, 'tracking')
        # weighted 定位模式下双源可信为 FUSED；此处只验证恢复先验被抑制
        self.assertIn(core.update(100.1).source, ('GPS', 'FUSED'))
        self.node._publish_recovery_prior(100.3)
        self.assertEqual(len(self.published), 1)

        core.update_slam_quality(100.4, 0, 0.0, 'lost')
        core.config.mapping_mode = True
        self.assertEqual(core.update(100.4).source, 'GPS')
        self.node._publish_recovery_prior(100.6)
        self.assertEqual(len(self.published), 1)

    def test_alignment_health_gating_quality_states(self):
        node = self.node
        now = 100.0
        # 无质量数据：不允许标定采样
        self.assertFalse(node._slam_alignment_health(now)[0])
        core = node.core
        core.update_slam_quality(now, 100, 0.98, 'tracking', holding=True)
        self.assertFalse(node._slam_alignment_health(now)[0])
        core.update_slam_quality(now, 100, 0.98, 'relocalizing')
        self.assertFalse(node._slam_alignment_health(now)[0])
        core.update_slam_quality(now, 100, 0.98, 'tracking')
        self.assertTrue(node._slam_alignment_health(now)[0])
        core.update_slam_quality(now, 100, 0.98, 'tracking', degenerate=True)
        self.assertFalse(node._slam_alignment_health(now)[0])
        core.update_slam_quality(now, 100, 0.98, 'tracking', verdict='REJECT')
        self.assertFalse(node._slam_alignment_health(now)[0])
        core.update_slam_quality(now, 100, 0.98, 'tracking', verdict='OK')
        self.assertTrue(node._slam_alignment_health(now)[0])
        # 大修正/无点/大残差均不允许参与在线标定
        core.update_slam_quality(now, 100, 0.98, 'tracking', verdict='LARGE')
        self.assertFalse(node._slam_alignment_health(now)[0])
        core.update_slam_quality(now, 100, 0.98, 'tracking', verdict='NO_POINTS')
        self.assertFalse(node._slam_alignment_health(now)[0])
        core.update_slam_quality(now, 100, 0.98, 'tracking', verdict='OK',
                                 mean_residual=2.6)
        self.assertFalse(node._slam_alignment_health(now)[0])
        core.update_slam_quality(now, 100, 0.98, 'tracking', verdict='OK',
                                 mean_residual=0.4)
        self.assertTrue(node._slam_alignment_health(now)[0])
        # 质量过期（断流）后同样暂停
        self.assertFalse(node._slam_alignment_health(now + 2.0)[0])

    def test_holding_relocalizing_and_uncalibrated_suppress_prior(self):
        self._gps_fallback(100.0)
        core = self.node.core
        core.update_slam_sample(100.05, (10.0, 20.0, 30.0))
        # 保护窗 holding 期间不得注入先验
        core.update_slam_quality(100.05, 30, 0.5, 'relocalizing', holding=True)
        self.assertEqual(core.update(100.05).source, 'GPS')
        self.node._publish_recovery_prior(100.0)
        self.assertEqual(len(self.published), 0)
        # relocalizing 非 LOST 阶段不主动覆盖
        core.update_slam_quality(100.1, 30, 0.5, 'relocalizing')
        self.assertEqual(core.update(100.1).source, 'GPS')
        self.node._publish_recovery_prior(100.1)
        self.assertEqual(len(self.published), 0)
        # 明确 LOST 后才发布
        core.update_slam_quality(100.2, 0, 0.0, 'lost')
        self.assertEqual(core.update(100.2).source, 'GPS')
        self.node._publish_recovery_prior(100.2)
        self.assertEqual(len(self.published), 1)
        # auto_align 未标定时即使 LOST 也不发布错误帧先验
        self.node.slam_auto_align = True
        self.node.slam_align.reset_calibration('test_uncalibrated')
        self.node._recovery_last_pub = -1e9
        core.update_slam_quality(100.3, 0, 0.0, 'lost')
        self.assertEqual(core.update(100.3).source, 'GPS')
        self.node._publish_recovery_prior(100.3)
        self.assertEqual(len(self.published), 1)

    def test_lost_with_holding_still_publishes_recovery_prior(self):
        # 回归：FAST-LIO 失锁(REJECT)后必然同时处在 holding 保护窗，
        # 不能因此把恢复先验永久拦截（日志中 RECOVERY active=False seq=0 的根因）。
        self._gps_fallback(100.0)
        core = self.node.core
        core.update_slam_sample(100.05, (100.0, -50.0, 5.0))
        core.update_slam_quality(100.05, 0, 0.0, 'lost', holding=True)
        self.assertEqual(core.update(100.05).source, 'GPS')
        self.node._recovery_last_pub = -1e9
        self.node._publish_recovery_prior(100.1)
        self.assertEqual(len(self.published), 1)

    def test_sustained_relocalizing_holding_publishes_after_grace(self):
        self._gps_fallback(100.0)
        core = self.node.core
        core.update_slam_sample(100.05, (10.0, 20.0, 30.0))
        core.update_slam_quality(100.05, 30, 0.5, 'relocalizing', holding=True)
        self.assertEqual(core.update(100.05).source, 'GPS')
        self.node._recovery_last_pub = -1e9
        self.node._publish_recovery_prior(100.0)
        self.assertEqual(len(self.published), 0)

        # 仍在 grace 内：继续由 FAST-LIO 自行恢复
        core.update_slam_sample(101.0, (10.0, 20.0, 30.0))
        core.update_slam_quality(101.0, 30, 0.5, 'relocalizing', holding=True)
        core.update_gps_fix(101.0, (10.0, 20.0, 30.0), (0.0, 0.0, 0.0), 0,
                            satellites=14, hdop=0.8, snr=42.0)
        self.assertEqual(core.update(101.0).source, 'GPS')
        self.node._publish_recovery_prior(101.0)
        self.assertEqual(len(self.published), 0)

        # 持续异常超过 grace：即使仍 relocalizing+holding 也注入 GPS 先验
        core.update_slam_sample(102.0, (10.0, 20.0, 30.0))
        core.update_slam_quality(102.0, 30, 0.5, 'relocalizing', holding=True)
        core.update_gps_fix(102.0, (10.0, 20.0, 30.0), (0.0, 0.0, 0.0), 0,
                            satellites=14, hdop=0.8, snr=42.0)
        self.assertEqual(core.update(102.0).source, 'GPS')
        self.node._publish_recovery_prior(102.0)
        self.assertEqual(len(self.published), 1)

    def test_auto_align_node_end_to_end_velocity_and_recovery_frame(self):
        node = self.node
        node.slam_auto_align = True
        node.slam_align.reset_calibration('test')
        node.slam_offset = (0.0, 0.0, 0.0)
        node.slam_yaw_quat = (0.0, 0.0, 0.0, 1.0)
        node.slam_yaw_inv_quat = (0.0, 0.0, 0.0, 1.0)

        yaw = 3.0
        offset = (5.0, -3.0, 2.0)
        speed = (1.5, 0.3, 0.1)
        clock = {'t': 0.0}

        def enu_rel(t):
            return (speed[0] * t, speed[1] * t, speed[2] * t)

        def raw_from_enu(enu):
            c, s = math.cos(-yaw), math.sin(-yaw)
            d = tuple(enu[i] - offset[i] for i in range(3))
            return (c * d[0] - s * d[1], s * d[0] + c * d[1], d[2])

        def slam_msg(raw_pos):
            pose = SimpleNamespace(
                position=SimpleNamespace(x=raw_pos[0], y=raw_pos[1], z=raw_pos[2]),
                orientation=SimpleNamespace(x=0.0, y=0.0, z=0.0, w=1.0))
            twist = SimpleNamespace(
                linear=SimpleNamespace(x=0.0, y=0.0, z=0.0))
            return SimpleNamespace(
                pose=SimpleNamespace(pose=pose),
                twist=SimpleNamespace(twist=twist))

        def gps_msg(enu):
            e, n, u = enu_to_lla(enu[0], enu[1], enu[2], 30.0, 120.0, 10.0)
            msg = NavSatFix()
            msg.status.status = 0
            msg.latitude, msg.longitude, msg.altitude = e, n, u
            return msg

        with patch.object(node, '_now', side_effect=lambda: clock['t']):
            t = 0.0
            while t <= 3.0 + 1e-9:
                clock['t'] = t
                if abs(round(t * 10) % 5) == 0:
                    node._gps_quality_cb(String(data=json.dumps(
                        {'satellites': 14, 'hdop': 0.8, 'snr': 42.0})))
                if t <= 2.9 + 1e-9:
                    node._gps_fix_cb(gps_msg(enu_rel(t)))
                node._slam_quality_cb(String(data=json.dumps(
                    {'features_matched': 100, 'tracking_success_rate': 0.98,
                     'relocalization_state': 'tracking', 'verdict': 'OK',
                     'effective_features': 100, 'holding': False,
                     'degenerate': False})))
                node._slam_odom_cb(slam_msg(raw_from_enu(enu_rel(t))))
                if t == 0.0:
                    # 尚未完成标定且 GPS 可用：SLAM 错误帧不应进入融合核心
                    self.assertIsNone(node.core._slam)
                node.core.update(t)
                t = round(t + 0.1, 3)

            self.assertTrue(node.slam_align.calibrated)
            self.assertAlmostEqual(
                math.atan2(math.sin(node.slam_align.yaw - yaw),
                           math.cos(node.slam_align.yaw - yaw)),
                0.0, places=2)
            self.assertIsNotNone(node.core._slam)
            for actual, expected in zip(node.core._slam.pose.velocity, speed):
                self.assertAlmostEqual(actual, expected, delta=0.15)

            # LOST 时发布的恢复先验必须回到 raw 坐标而非 ENU
            node.core.update_slam_quality(3.0, 0, 0.0, 'lost')
            self.assertEqual(node.core.update(3.0).source, 'GPS')
            node._publish_recovery_prior(3.0)
            self.assertEqual(len(self.published), 1)
            msg = self.published[0]
            expected_raw = raw_from_enu(enu_rel(3.0))
            actual = (msg.pose.pose.position.x, msg.pose.pose.position.y,
                      msg.pose.pose.position.z)
            for a, e in zip(actual, expected_raw):
                self.assertAlmostEqual(a, e, delta=0.25)

    def test_px4_attitude_conversion_and_prior_orientation(self):
        node = self.node
        clock = {'t': 100.0}
        with patch.object(node, '_now', side_effect=lambda: clock['t']):
            # PX4 单位四元数 (w,x,y,z)=(1,0,0,0) 对应 FRD/NED 水平北向，
            # 转换到 FLU/ENU 后机头朝北 = 偏航 +90°
            node._attitude_cb(SimpleNamespace(q=[1.0, 0.0, 0.0, 0.0]))
        expected_enu = (0.0, 0.0, 1.0 / math.sqrt(2.0), 1.0 / math.sqrt(2.0))
        for a, e in zip(node.core._independent_attitude, expected_enu):
            self.assertAlmostEqual(a, e, places=6)
        self.assertEqual(node._independent_attitude_stamp, 100.0)

        # 有独立姿态时：恢复先验使用独立姿态且低协方差
        self._gps_fallback(100.0, slam_orientation=(0.0, 0.0, 0.5, 0.8660254))
        node._recovery_last_pub = -1e9
        node._recovery_last_no_points_pub = -1e9
        node._publish_recovery_prior(100.0)
        self.assertEqual(len(self.published), 1)
        msg = self.published[0]
        actual_q = (msg.pose.pose.orientation.x, msg.pose.pose.orientation.y,
                    msg.pose.pose.orientation.z, msg.pose.pose.orientation.w)
        for a, e in zip(actual_q, expected_enu):
            self.assertAlmostEqual(a, e, places=6)
        self.assertEqual(node._recovery_attitude_source, 'independent')
        self.assertAlmostEqual(msg.pose.covariance[21], 0.05, places=6)
        self.assertAlmostEqual(msg.pose.covariance[28], 0.05, places=6)
        self.assertAlmostEqual(msg.pose.covariance[35], 0.05, places=6)

        # 无独立姿态（超时）时回退 SLAM 姿态并保持高协方差
        clock['t'] = 102.0
        self._gps_fallback(102.0, slam_orientation=(0.0, 0.0, 0.5, 0.8660254))
        node._recovery_last_pub = -1e9
        node._publish_recovery_prior(102.0)
        self.assertEqual(len(self.published), 2)
        msg = self.published[-1]
        self.assertEqual(node._recovery_attitude_source, 'slam')
        self.assertEqual(msg.pose.covariance[21], 999.0)
        self.assertEqual(msg.pose.covariance[28], 999.0)
        self.assertEqual(msg.pose.covariance[35], 999.0)

    def test_no_points_recovery_prior_rate_limited(self):
        node = self.node

        def prepare(now):
            self._gps_fallback(now)
            node.core.update_slam_quality(
                now, 0, 0.0, 'lost', holding=True, verdict='NO_POINTS')
            self.assertEqual(node.core.update(now).source, 'GPS')

        prepare(100.0)
        node._recovery_last_pub = -1e9
        node._recovery_last_no_points_pub = -1e9
        node._publish_recovery_prior(100.0)
        self.assertEqual(len(self.published), 1)

        # 正常重试周期(0.2s)已过，但无点降频周期(1s)未到，不重复发布
        prepare(100.5)
        node._recovery_last_pub = -1e9
        node._publish_recovery_prior(100.5)
        self.assertEqual(len(self.published), 1)

        prepare(101.2)
        node._publish_recovery_prior(101.2)
        self.assertEqual(len(self.published), 2)


if __name__ == '__main__':
    unittest.main()
