import json
import unittest

import rclpy
from nav_msgs.msg import Odometry
from px4_msgs.msg import VehicleOdometry
from std_msgs.msg import String

from odom_bridge.odom_to_visual_odom import (
    OdomToVisualOdom,
    track_position_reset,
)


class ResetCounterTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rclpy.init()

    @classmethod
    def tearDownClass(cls):
        rclpy.shutdown()

    def setUp(self):
        self.node = OdomToVisualOdom()
        self.published = []
        self.node.pub = self

    def tearDown(self):
        self.node.destroy_node()

    def publish(self, msg):
        self.published.append(msg)

    def status(self, seq, source='GPS', hold=False):
        slam_valid = source in ('SLAM', 'FUSED')
        return String(data=json.dumps({
            'source': source,
            'hold': hold,
            'position_reset_seq': seq,
            'gps': {'score': 0.9},
            'slam': {
                'score': 0.9,
                'valid': slam_valid,
                'level': 'TRACKING' if slam_valid else 'LOST',
            },
        }))

    def test_sequence_tracking_is_idempotent_and_wraps(self):
        counter, previous = track_position_reset(0, None, 0)
        self.assertEqual((counter, previous), (0, 0))
        counter, previous = track_position_reset(counter, previous, 0)
        self.assertEqual((counter, previous), (0, 0))
        counter, previous = track_position_reset(counter, previous, 1)
        self.assertEqual((counter, previous), (1, 1))
        counter, previous = track_position_reset(counter, previous, 1)
        self.assertEqual((counter, previous), (1, 1))
        counter, previous = track_position_reset(255, previous, 2)
        self.assertEqual((counter, previous), (0, 2))
        counter, previous = track_position_reset(counter, previous, None)
        self.assertEqual((counter, previous), (0, 2))

    def test_bridge_emits_reset_only_for_discrete_reanchor(self):
        self.node.on_status(self.status(0, 'GPS'))
        self.node.callback(Odometry())
        self.assertEqual(self.published[-1].reset_counter, 0)

        self.node.on_status(self.status(0, 'SLAM'))
        self.node.callback(Odometry())
        self.assertEqual(self.published[-1].reset_counter, 0)

        self.node.on_status(self.status(0, 'FUSED'))
        self.node.callback(Odometry())
        self.assertEqual(self.published[-1].reset_counter, 0)
        self.assertEqual(self.published[-1].velocity_frame,
                         VehicleOdometry.VELOCITY_FRAME_NED)

        self.node.on_status(self.status(1, 'GPS'))
        self.node.callback(Odometry())
        self.assertEqual(self.published[-1].reset_counter, 1)

        self.node.on_status(self.status(1, 'GPS'))
        self.node.callback(Odometry())
        self.assertEqual(self.published[-1].reset_counter, 1)

        count = len(self.published)
        self.node.on_status(self.status(1, 'NONE', hold=True))
        self.node.callback(Odometry())
        self.assertEqual(len(self.published), count)


if __name__ == '__main__':
    unittest.main()
