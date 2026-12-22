"""PX4 GNSS 适配桥：/fmu/out/vehicle_gps_position -> /gps/fix + /gps/quality。

实机上由 GPS 驱动或 MAVROS 发布标准 /gps/fix 与 /gps/quality；
仿真中由本节点把 PX4 SensorGps 转成同样的接口，使融合逻辑与实机一致。
"""
import json
import math

import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, DurabilityPolicy, HistoryPolicy
from px4_msgs.msg import SensorGps
from sensor_msgs.msg import NavSatFix, NavSatStatus
from std_msgs.msg import String


class Px4GpsBridge(Node):
    def __init__(self):
        super().__init__('px4_gps_bridge')
        self.declare_parameter('gps_input_topic', '/fmu/out/vehicle_gps_position')
        self.declare_parameter('gps_fix_topic', '/gps/fix')
        self.declare_parameter('gps_quality_topic', '/gps/quality')
        self.declare_parameter('frame_id', 'gps')
        self.declare_parameter('min_fix_type', 2)

        input_topic = self.get_parameter('gps_input_topic').value
        fix_topic = self.get_parameter('gps_fix_topic').value
        quality_topic = self.get_parameter('gps_quality_topic').value
        self.frame_id = self.get_parameter('frame_id').value
        self.min_fix_type = int(self.get_parameter('min_fix_type').value)

        px4_qos = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
            history=HistoryPolicy.KEEP_LAST,
            depth=10,
        )
        self.create_subscription(SensorGps, input_topic, self.on_gps, px4_qos)
        self.fix_pub = self.create_publisher(NavSatFix, fix_topic, 10)
        self.quality_pub = self.create_publisher(String, quality_topic, 10)
        self.get_logger().info(
            f'px4_gps_bridge started: {input_topic} -> {fix_topic}, {quality_topic}')

    def on_gps(self, msg):
        stamp = self.get_clock().now().to_msg()
        lat = float(msg.latitude_deg)
        lon = float(msg.longitude_deg)
        alt = float(msg.altitude_msl_m)
        fix_type = int(msg.fix_type)
        valid = (
            fix_type >= self.min_fix_type
            and math.isfinite(lat) and abs(lat) <= 90.0
            and math.isfinite(lon) and abs(lon) <= 180.0
            and math.isfinite(alt)
        )

        fix = NavSatFix()
        fix.header.stamp = stamp
        fix.header.frame_id = self.frame_id
        fix.status.service = NavSatStatus.SERVICE_GPS
        fix.latitude = lat if valid else float('nan')
        fix.longitude = lon if valid else float('nan')
        fix.altitude = alt if valid else float('nan')
        if valid:
            fix.status.status = NavSatStatus.STATUS_FIX
            eph = float(msg.eph)
            epv = float(msg.epv)
            if math.isfinite(eph) and eph > 0.0 and math.isfinite(epv) and epv > 0.0:
                fix.position_covariance = [
                    eph * eph, 0.0, 0.0,
                    0.0, eph * eph, 0.0,
                    0.0, 0.0, epv * epv,
                ]
                fix.position_covariance_type = NavSatFix.COVARIANCE_TYPE_DIAGONAL_KNOWN
        else:
            fix.status.status = NavSatStatus.STATUS_NO_FIX
        self.fix_pub.publish(fix)

        satellites = int(msg.satellites_used) if valid else 0
        hdop = float(msg.hdop)
        quality = {
            'satellites': satellites,
            'fix_type': fix_type,
            'eph': float(msg.eph),
            'epv': float(msg.epv),
            'source': 'px4_sensor_gps',
        }
        # PX4 SITL 的 hdop 为 0，表示未提供该指标；缺省时不写入，避免伪造稀释度
        if valid and math.isfinite(hdop) and hdop > 0.0:
            quality['hdop'] = hdop
        self.quality_pub.publish(String(data=json.dumps(quality)))


def main(args=None):
    rclpy.init(args=args)
    node = Px4GpsBridge()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
