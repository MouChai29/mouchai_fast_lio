import math
import unittest
from unittest.mock import patch

import rclpy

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
        self.assertEqual(core.update(100.1).source, 'GPS')
        self.node._publish_recovery_prior(100.3)
        self.assertEqual(len(self.published), 1)

        core.update_slam_quality(100.4, 0, 0.0, 'lost')
        core.config.mapping_mode = True
        self.assertEqual(core.update(100.4).source, 'GPS')
        self.node._publish_recovery_prior(100.6)
        self.assertEqual(len(self.published), 1)


if __name__ == '__main__':
    unittest.main()
