"""ROS2 node: adaptive GPS + SLAM localization fusion."""
import json
import math

import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from nav_msgs.msg import Odometry
from sensor_msgs.msg import NavSatFix
from std_msgs.msg import Bool, String

from .fusion import FusionConfig, FusionCore
from .geo import lla_to_enu


def _quat_mul(a, b):
    ax, ay, az, aw = a
    bx, by, bz, bw = b
    return (
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
        aw * bw - ax * bx - ay * by - az * bz,
    )


def _quat_rotate(q, v):
    x, y, z, w = q
    vx, vy, vz = v
    # t = 2 * cross(q_vec, v)
    tx = 2.0 * (y * vz - z * vy)
    ty = 2.0 * (z * vx - x * vz)
    tz = 2.0 * (x * vy - y * vx)
    return (
        vx + w * tx + (y * tz - z * ty),
        vy + w * ty + (z * tx - x * tz),
        vz + w * tz + (x * ty - y * tx),
    )


class LocalizationFusionNode(Node):
    def __init__(self):
        super().__init__('localization_fusion')
        self._declare_params()
        p = self.get_parameter

        self.frame_id = p('frame_id').value
        self.origin_latched = False
        self.origin = (p('origin_lat').value, p('origin_lon').value,
                       p('origin_alt').value)
        if all(math.isfinite(v) for v in self.origin):
            self.origin_latched = True
            self.get_logger().info(
                f'ENU origin from params: lat={self.origin[0]:.7f} '
                f'lon={self.origin[1]:.7f} alt={self.origin[2]:.2f}')
        else:
            self.origin = (0.0, 0.0, 0.0)

        self.slam_offset = (p('slam_offset_x').value, p('slam_offset_y').value,
                            p('slam_offset_z').value)
        yaw = p('slam_yaw_offset_rad').value
        self.slam_yaw_quat = (0.0, 0.0, math.sin(yaw * 0.5), math.cos(yaw * 0.5))
        self.slam_yaw_inv_quat = (0.0, 0.0, -math.sin(yaw * 0.5), math.cos(yaw * 0.5))

        cfg = FusionConfig(
            gps_timeout=p('gps_timeout').value,
            slam_timeout=p('slam_timeout').value,
            gps_excellent_score=p('gps_excellent_score').value,
            gps_good_score=p('gps_good_score').value,
            gps_fair_score=p('gps_fair_score').value,
            gps_poor_score=p('gps_poor_score').value,
            slam_tracking_score=p('slam_tracking_score').value,
            gps_excellent_threshold=p('gps_excellent_threshold').value,
            gps_degrade_threshold=p('gps_degrade_threshold').value,
            gps_min_usable_score=p('gps_min_usable_score').value,
            slam_reliable_threshold=p('slam_reliable_threshold').value,
            slam_recovery_confirm_time=p('slam_recovery_confirm_time').value,
            slam_min_usable_score=p('slam_min_usable_score').value,
            confirm_time=p('confirm_time').value,
            transition_duration=p('transition_duration').value,
            fusion_mode=p('fusion_mode').value,
            weighted_power=p('weighted_power').value,
            weighted_smoothing_tau=p('weighted_smoothing_tau').value,
            mapping_mode=p('mapping_mode').value,
            mapping_slam_write_threshold=p('mapping_slam_write_threshold').value,
            mapping_slam_lost_threshold=p('mapping_slam_lost_threshold').value,
            mapping_switch_confirm_time=p('mapping_switch_confirm_time').value,
            mapping_recovery_confirm_time=p('mapping_recovery_confirm_time').value,
            mapping_gps_min_score=p('mapping_gps_min_score').value,
        )
        self.core = FusionCore(cfg)
        self.gps_timeout = cfg.gps_timeout

        self._last_fix_enu = None
        self._last_fix_time = None
        self._gps_quality = {}
        self._gps_quality_time = None

        qos = 10
        self.create_subscription(
            NavSatFix, p('gps_fix_topic').value, self._gps_fix_cb, qos)
        self.create_subscription(
            String, p('gps_quality_topic').value, self._gps_quality_cb, qos)
        self.create_subscription(
            Odometry, p('slam_odom_topic').value, self._slam_odom_cb, qos)
        self.create_subscription(
            String, p('slam_quality_topic').value, self._slam_quality_cb, qos)

        self.pub_odom = self.create_publisher(Odometry, '/localization/fused_odom', qos)
        self.pub_status = self.create_publisher(String, '/localization/status', qos)
        self.pub_scan_usable = self.create_publisher(
            Bool, '/localization/mapping_scan_usable', qos)
        self.pub_recovery = self.create_publisher(
            Odometry, p('recovery_prior_topic').value, qos)
        self._recovery_enabled = bool(p('recovery_enabled').value)
        self._recovery_period = 1.0 / max(float(p('recovery_rate_hz').value), 0.1)
        self._recovery_min_gps_score = float(p('recovery_min_gps_score').value)
        self._recovery_last_pub = -1e9
        self._recovery_seq = 0
        self._mapping_suspended_prev = False

        status_period = 1.0 / max(p('status_rate').value, 0.1)
        self._last_status_time = -1e9
        self._status_period = status_period

        rate = max(p('publish_rate').value, 1.0)
        self.create_timer(1.0 / rate, self._publish_cb)
        self.get_logger().info(
            f'localization_fusion started: mode={cfg.fusion_mode}, '
            f'gps_excellent={cfg.gps_excellent_threshold}, '
            f'gps_degrade={cfg.gps_degrade_threshold}, '
            f'slam_reliable={cfg.slam_reliable_threshold}, '
            f'confirm={cfg.confirm_time}s, transition={cfg.transition_duration}s, '
            f'mapping_mode={cfg.mapping_mode}')

    def _declare_params(self):
        nan = float('nan')
        defaults = {
            'frame_id': 'local_enu',
            'gps_fix_topic': '/gps/fix',
            'gps_quality_topic': '/gps/quality',
            'slam_odom_topic': '/Odometry',
            'slam_quality_topic': '/slam/quality',
            'publish_rate': 20.0,
            'status_rate': 5.0,
            'gps_timeout': 2.0,
            'slam_timeout': 1.0,
            'gps_excellent_score': 0.80,
            'gps_good_score': 0.60,
            'gps_fair_score': 0.40,
            'gps_poor_score': 0.20,
            'slam_tracking_score': 0.50,
            'gps_excellent_threshold': 0.80,
            'gps_degrade_threshold': 0.50,
            'gps_min_usable_score': 0.20,
            'slam_reliable_threshold': 0.75,
            'slam_recovery_confirm_time': 0.5,
            'slam_min_usable_score': 0.25,
            'confirm_time': 0.15,
            'transition_duration': 1.0,
            'fusion_mode': 'switch',
            'weighted_power': 2.0,
            'weighted_smoothing_tau': 0.35,
            'mapping_mode': False,
            'mapping_slam_write_threshold': 0.75,
            'mapping_slam_lost_threshold': 0.35,
            'mapping_switch_confirm_time': 1.5,
            'mapping_recovery_confirm_time': 0.5,
            'mapping_gps_min_score': 0.60,
            'origin_lat': nan,
            'origin_lon': nan,
            'origin_alt': nan,
            'slam_offset_x': 0.0,
            'slam_offset_y': 0.0,
            'slam_offset_z': 0.0,
            'slam_yaw_offset_rad': 0.0,
            'recovery_enabled': True,
            'recovery_prior_topic': '/slam/recovery_odometry',
            'recovery_rate_hz': 5.0,
            'recovery_min_gps_score': 0.60,
        }
        for name, value in defaults.items():
            self.declare_parameter(name, value)

    def _now(self):
        return self.get_clock().now().nanoseconds * 1e-9

    def _gps_fix_cb(self, msg):
        if not all(math.isfinite(v) for v in (msg.latitude, msg.longitude, msg.altitude)):
            return
        fix_status = msg.status.status if msg.status is not None else 0
        if fix_status < 0:
            return
        now = self._now()
        if not self.origin_latched:
            self.origin = (msg.latitude, msg.longitude, msg.altitude)
            self.origin_latched = True
            self.get_logger().info(
                f'ENU origin latched from first fix: lat={msg.latitude:.7f} '
                f'lon={msg.longitude:.7f} alt={msg.altitude:.2f}')
        enu = lla_to_enu(msg.latitude, msg.longitude, msg.altitude,
                         self.origin[0], self.origin[1], self.origin[2])
        vel = (0.0, 0.0, 0.0)
        if self._last_fix_enu is not None and self._last_fix_time is not None:
            dt = now - self._last_fix_time
            if 1e-3 < dt < 2.0:
                vel = tuple((enu[i] - self._last_fix_enu[i]) / dt for i in range(3))
        self._last_fix_enu = enu
        self._last_fix_time = now

        metrics = {}
        if (self._gps_quality_time is not None and
                now - self._gps_quality_time <= self.gps_timeout):
            metrics = self._gps_quality
        self.core.update_gps_fix(
            now, enu, vel, fix_status,
            satellites=metrics.get('satellites'),
            hdop=metrics.get('hdop'),
            snr=metrics.get('snr'),
        )

    def _gps_quality_cb(self, msg):
        try:
            data = json.loads(msg.data)
        except Exception:
            return
        sats = data.get('satellites', data.get('num_satellites'))
        hdop = data.get('hdop')
        snr = data.get('snr', data.get('snr_db_hz'))
        if snr is None:
            # Optional normalized signal_strength (0..1) -> dB-Hz scale
            raw = data.get('signal_strength')
            if raw is not None:
                snr = float(raw) * 50.0 if float(raw) <= 1.0 else float(raw)
        self._gps_quality = {
            'satellites': int(sats) if sats is not None else None,
            'hdop': float(hdop) if hdop is not None else None,
            'snr': float(snr) if snr is not None else None,
        }
        self._gps_quality_time = self._now()
        self.core.update_gps_quality(
            self._gps_quality_time,
            self._gps_quality['satellites'],
            self._gps_quality['hdop'],
            self._gps_quality['snr'],
        )

    def _slam_odom_cb(self, msg):
        now = self._now()
        pos = msg.pose.pose.position
        rpos = _quat_rotate(self.slam_yaw_quat, (pos.x, pos.y, pos.z))
        position = (rpos[0] + self.slam_offset[0],
                    rpos[1] + self.slam_offset[1],
                    rpos[2] + self.slam_offset[2])
        o = msg.pose.pose.orientation
        sq = (o.x, o.y, o.z, o.w)
        if all(math.isfinite(v) for v in sq) and (abs(o.w) + abs(o.x) + abs(o.y) + abs(o.z)) > 1e-6:
            orientation = _quat_mul(self.slam_yaw_quat, sq)
        else:
            orientation = (0.0, 0.0, 0.0, 1.0)
        tw = msg.twist.twist.linear
        velocity = _quat_rotate(self.slam_yaw_quat, (tw.x, tw.y, tw.z))
        self.core.update_slam_sample(now, position, orientation, velocity)

    def _slam_quality_cb(self, msg):
        try:
            data = json.loads(msg.data)
        except Exception:
            return
        eff = data.get('effective_features', data.get('features_matched',
                                                      data.get('effct_feat_num', 0)))
        self.core.update_slam_quality(
            self._now(),
            data.get('features_matched', eff),
            data.get('tracking_success_rate', 0.0),
            data.get('relocalization_state', 'lost'),
            degenerate=bool(data.get('degenerate', False)),
            holding=bool(data.get('holding', False)),
            effective_features=eff,
            verdict=str(data.get('verdict', '')),
            mean_residual=float(data.get('mean_residual', 0.0) or 0.0),
        )

    def _publish_recovery_prior(self, now):
        if not self._recovery_enabled or self.core.config.mapping_mode:
            return
        if now - self._recovery_last_pub < self._recovery_period:
            return
        fix = self.core._gps
        gps_q, slam_q = self.core._evaluate(now)
        if fix is None:
            return
        if now - fix.stamp > self.core.config.gps_timeout:
            return
        if self.core.active_source != 'GPS' or gps_q.score < self._recovery_min_gps_score:
            return
        slam_ready = (
            self.core._slam_usable(slam_q) and slam_q.valid and
            slam_q.level == 'TRACKING' and
            slam_q.score >= self.core.config.slam_reliable_threshold and
            not self.core._slam_metrics.get('degenerate', False) and
            not self.core._slam_metrics.get('holding', False)
        )
        if slam_ready:
            return

        position = _quat_rotate(
            self.slam_yaw_inv_quat,
            tuple(fix.position[i] - self.slam_offset[i] for i in range(3)),
        )
        velocity = _quat_rotate(self.slam_yaw_inv_quat, fix.velocity)
        sample = self.core._slam.pose if self.core._slam is not None else None
        if sample is not None and sample.orientation_valid:
            orientation = _quat_mul(self.slam_yaw_inv_quat, sample.orientation)
        else:
            orientation = (0.0, 0.0, 0.0, 1.0)

        msg = Odometry()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = 'camera_init'
        msg.child_frame_id = 'lidar_body'
        msg.pose.pose.position.x = position[0]
        msg.pose.pose.position.y = position[1]
        msg.pose.pose.position.z = position[2]
        msg.pose.pose.orientation.x = orientation[0]
        msg.pose.pose.orientation.y = orientation[1]
        msg.pose.pose.orientation.z = orientation[2]
        msg.pose.pose.orientation.w = orientation[3]
        msg.twist.twist.linear.x = velocity[0]
        msg.twist.twist.linear.y = velocity[1]
        msg.twist.twist.linear.z = velocity[2]
        for i in (0, 7, 14):
            msg.pose.covariance[i] = 4.0
        for i in (21, 28, 35):
            msg.pose.covariance[i] = 999.0
        for i in (0, 7, 14):
            msg.twist.covariance[i] = 1.0
        self.pub_recovery.publish(msg)
        self._recovery_last_pub = now
        self._recovery_seq += 1

    def _publish_cb(self):
        now = self._now()
        out = self.core.update(now)
        if out.valid:
            odom = Odometry()
            odom.header.stamp = self.get_clock().now().to_msg()
            odom.header.frame_id = self.frame_id
            odom.child_frame_id = 'base_link'
            odom.pose.pose.position.x = out.position[0]
            odom.pose.pose.position.y = out.position[1]
            odom.pose.pose.position.z = out.position[2]
            q = out.orientation
            odom.pose.pose.orientation.x = q[0]
            odom.pose.pose.orientation.y = q[1]
            odom.pose.pose.orientation.z = q[2]
            odom.pose.pose.orientation.w = q[3]
            odom.twist.twist.linear.x = out.velocity[0]
            odom.twist.twist.linear.y = out.velocity[1]
            odom.twist.twist.linear.z = out.velocity[2]
            self.pub_odom.publish(odom)

        scan_msg = Bool()
        scan_msg.data = bool(self.core.scan_usable)
        self.pub_scan_usable.publish(scan_msg)
        self._publish_recovery_prior(now)

        suspended = self.core.mapping_suspended
        if suspended and not self._mapping_suspended_prev:
            self.get_logger().warn(
                '[mapping] 建图已挂起：SLAM 不可用，已切换 GPS 定位，'
                '暂停写入点云地图（进程保持运行，SLAM 恢复后自动继续）: '
                f'reason={self.core.mapping_suspend_reason}')
        elif not suspended and self._mapping_suspended_prev:
            self.get_logger().info(
                '[mapping] SLAM 已恢复，切回激光雷达定位并恢复写入点云地图')
        self._mapping_suspended_prev = suspended

        if now - self._last_status_time >= self._status_period:
            self._last_status_time = now
            status = String()
            status_data = dict(self.core.last_status)
            status_data['recovery_prior_seq'] = self._recovery_seq
            status_data['recovery_prior_active'] = bool(
                self._recovery_last_pub >= 0.0 and
                now - self._recovery_last_pub <= self._recovery_period * 2.0)
            status.data = json.dumps(status_data, ensure_ascii=False)
            self.pub_status.publish(status)


def main(args=None):
    rclpy.init(args=args)
    node = LocalizationFusionNode()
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
