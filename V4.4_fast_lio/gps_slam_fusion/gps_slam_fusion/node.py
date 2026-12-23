"""ROS2 node: adaptive GPS + SLAM localization fusion."""
import json
import math

import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import (
    DurabilityPolicy,
    HistoryPolicy,
    QoSProfile,
    ReliabilityPolicy,
)
from nav_msgs.msg import Odometry
from sensor_msgs.msg import NavSatFix
from std_msgs.msg import Bool, String

from .fusion import FusionConfig, FusionCore, SlamEnuAlignment
from .geo import lla_to_enu

try:  # 可选依赖：无 px4_msgs 的纯单元测试环境仍可导入节点
    from px4_msgs.msg import VehicleAttitude
except Exception:  # pragma: no cover
    VehicleAttitude = None

# ENU(x=东,y=北,z=上) -> NED(x=北,y=东,z=下) 旋转四元数，ROS 顺序 (x,y,z,w)
_Q_ENU_TO_NED = (1.0 / math.sqrt(2.0), 1.0 / math.sqrt(2.0), 0.0, 0.0)
# NED -> ENU（_Q_ENU_TO_NED 的共轭）
_Q_NED_TO_ENU = (-1.0 / math.sqrt(2.0), -1.0 / math.sqrt(2.0), 0.0, 0.0)
# FRD(x=前,y=右,z=下) -> FLU(x=前,y=左,z=上)：绕 x 轴 180°，自逆
_Q_FRD_TO_FLU = (1.0, 0.0, 0.0, 0.0)


def _yaw_quat(yaw):
    return (0.0, 0.0, math.sin(yaw * 0.5), math.cos(yaw * 0.5))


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
            slam_degrade_confirm_time=p('slam_degrade_confirm_time').value,
            gps_max_speed=p('gps_max_speed').value,
            gps_speed_margin=p('gps_speed_margin').value,
            gps_jump_tolerance=p('gps_jump_tolerance').value,
            gps_reacquire_confirm_time=p('gps_reacquire_confirm_time').value,
            gps_reacquire_max_spread=p('gps_reacquire_max_spread').value,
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
            consistency_enabled=p('consistency_enabled').value,
            consistency_max_residual=p('consistency_max_residual').value,
            consistency_release_residual=p('consistency_release_residual').value,
            consistency_min_gps_score=p('consistency_min_gps_score').value,
            attitude_timeout=p('attitude_timeout').value,
            attitude_divergence_max=p('attitude_divergence_max').value,
            slam_residual_warn=p('slam_residual_warn').value,
            slam_residual_max=p('slam_residual_max').value,
            slam_novel_warn=p('slam_novel_warn').value,
            slam_novel_max=p('slam_novel_max').value,
            slam_zdrift_warn=p('slam_zdrift_warn').value,
            slam_zdrift_max=p('slam_zdrift_max').value,
        )
        self.core = FusionCore(cfg)
        self.gps_timeout = cfg.gps_timeout

        # 在线估计 SLAM(camera_init) -> ENU 的固定偏航+平移，避免反转/错帧融合
        self.slam_auto_align = bool(p('slam_auto_align').value)
        self.slam_align = SlamEnuAlignment(
            pair_window=p('slam_align_pair_window').value,
            min_baseline=p('slam_align_min_baseline').value,
            min_total_motion=p('slam_align_min_motion').value,
            sync_gap=p('slam_align_sync_gap').value,
            reset_residual=p('slam_align_reset_residual').value,
            reset_time=p('slam_align_reset_time').value,
            min_pairs=p('slam_align_min_pairs').value,
            max_recalib_offset_jump=p('slam_align_max_recalib_offset_jump').value,
            max_recalib_yaw_jump=p('slam_align_max_recalib_yaw_jump').value,
            recalib_reject_hold=p('slam_align_recalib_reject_hold').value,
            refit_timeout=p('slam_align_refit_timeout').value,
        )
        self._slam_aligned_prev = False
        self._slam_fallback_active = False
        self._slam_prev_pos = None
        self._slam_prev_pos_time = None
        self._slam_align_logged_calibrated = False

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

        # PX4 独立姿态：SLAM 不可用/被门控时提供可信航向，同时作为 FAST-LIO 恢复先验姿态
        self._use_px4_attitude = bool(p('use_px4_attitude').value)
        self._attitude_topic = p('attitude_topic').value
        self._independent_attitude_enu = None
        self._independent_attitude_stamp = None
        # PX4 uORB 话题以 BEST_EFFORT + TRANSIENT_LOCAL 发布；订阅端必须使用
        # BEST_EFFORT（RELIABLE 订阅与 BEST_EFFORT 发布不兼容，会收不到任何消息）
        px4_qos = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
            history=HistoryPolicy.KEEP_LAST,
            depth=10,
        )
        if self._use_px4_attitude and VehicleAttitude is not None:
            self.create_subscription(
                VehicleAttitude, self._attitude_topic, self._attitude_cb, px4_qos)
        elif self._use_px4_attitude:
            self.get_logger().warning(
                'px4_msgs not available; PX4 attitude source disabled')

        self.pub_odom = self.create_publisher(Odometry, '/localization/fused_odom', qos)
        self.pub_status = self.create_publisher(String, '/localization/status', qos)
        self.pub_scan_usable = self.create_publisher(
            Bool, '/localization/mapping_scan_usable', qos)
        self.pub_recovery = self.create_publisher(
            Odometry, p('recovery_prior_topic').value, qos)
        self._recovery_enabled = bool(p('recovery_enabled').value)
        self._recovery_period = 1.0 / max(float(p('recovery_rate_hz').value), 0.1)
        self._recovery_min_gps_score = float(p('recovery_min_gps_score').value)
        self._recovery_unhealthy_grace = max(
            float(p('recovery_unhealthy_grace').value), 0.0)
        self._recovery_last_pub = -1e9
        self._recovery_seq = 0
        self._slam_unhealthy_since = None
        self._mapping_suspended_prev = False
        self._recovery_trusted_att_cov = max(
            float(p('recovery_trusted_att_cov').value), 1e-4)
        self._recovery_no_points_period = 1.0 / max(
            float(p('recovery_no_points_rate_hz').value), 0.1)
        self._recovery_last_no_points_pub = -1e9
        self._recovery_attitude_source = 'slam'

        status_period = 1.0 / max(p('status_rate').value, 0.1)
        self._last_status_time = -1e9
        self._last_announced_reset_seq = 0
        self._last_announced_source = None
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
            'slam_recovery_confirm_time': 2.0,
            'slam_degrade_confirm_time': 1.0,
            'gps_max_speed': 8.0,
            'gps_speed_margin': 1.25,
            'gps_jump_tolerance': 2.0,
            'gps_reacquire_confirm_time': 3.0,
            'gps_reacquire_max_spread': 3.0,
            'consistency_enabled': True,
            'consistency_max_residual': 2.5,
            'consistency_release_residual': 1.8,
            'consistency_min_gps_score': 0.60,
            'slam_min_usable_score': 0.25,
            'confirm_time': 0.15,
            'transition_duration': 1.0,
            'fusion_mode': 'weighted',
            'weighted_power': 2.0,
            'weighted_smoothing_tau': 0.35,
            'mapping_mode': False,
            'mapping_slam_write_threshold': 0.75,
            'mapping_slam_lost_threshold': 0.35,
            'mapping_switch_confirm_time': 1.5,
            'mapping_recovery_confirm_time': 2.0,
            'mapping_gps_min_score': 0.60,
            'origin_lat': nan,
            'origin_lon': nan,
            'origin_alt': nan,
            'slam_offset_x': 0.0,
            'slam_offset_y': 0.0,
            'slam_offset_z': 0.0,
            'slam_yaw_offset_rad': 0.0,
            'slam_auto_align': False,
            'slam_align_pair_window': 8.0,
            'slam_align_min_baseline': 1.5,
            'slam_align_min_motion': 1.5,
            'slam_align_sync_gap': 0.35,
            'slam_align_reset_residual': 5.0,
            'slam_align_reset_time': 2.0,
            'slam_align_min_pairs': 8,
            'recovery_enabled': True,
            'recovery_prior_topic': '/slam/recovery_odometry',
            'recovery_rate_hz': 5.0,
            'recovery_min_gps_score': 0.60,
            # 持续 relocalizing/holding 超过该时长仍无法恢复时也注入 GPS 先验，
            # 避免 FAST-LIO 长期在退化/错误姿态下积分漂移并污染点云
            'recovery_unhealthy_grace': 1.5,
            'recovery_trusted_att_cov': 0.05,
            'recovery_no_points_rate_hz': 1.0,
            # 独立姿态源（PX4 VehicleAttitude, NED->ENU）
            'attitude_topic': '/fmu/out/vehicle_attitude',
            'use_px4_attitude': True,
            'attitude_timeout': 0.5,
            'attitude_divergence_max': 0.35,
            # SLAM 逐帧质量判定与配准残差门限
            'slam_residual_warn': 0.8,
            'slam_residual_max': 2.0,
            # 地图重影（新高度层占比）与高度上界漂移门限
            'slam_novel_warn': 0.20,
            'slam_novel_max': 0.35,
            'slam_zdrift_warn': 6.0,
            'slam_zdrift_max': 12.0,
            # 重标定相对旧标定允许的最大跳变，超限恢复旧标定
            'slam_align_max_recalib_offset_jump': 3.0,
            'slam_align_max_recalib_yaw_jump': 0.6,
            # 重标定被拒绝后的冷却时间与重新拟合超时回退旧标定的时间
            'slam_align_recalib_reject_hold': 10.0,
            'slam_align_refit_timeout': 2.0,
        }
        for name, value in defaults.items():
            self.declare_parameter(name, value)

    def _now(self):
        return self.get_clock().now().nanoseconds * 1e-9

    def _attitude_cb(self, msg):
        q = getattr(msg, 'q', None)
        if q is None or len(q) < 4:
            return
        try:
            w, x, y, z = (float(q[0]), float(q[1]), float(q[2]), float(q[3]))
        except (TypeError, ValueError):
            return
        if not all(math.isfinite(v) for v in (w, x, y, z)):
            return
        # PX4 q 为 FRD->NED，顺序 (w,x,y,z)；转换为 ROS 顺序 (x,y,z,w) 的 FLU->ENU：
        # q_enu_flu = q_ned_enu * q_ned_frd * q_frd_flu
        q_enu = _quat_mul(
            _quat_mul(_Q_NED_TO_ENU, (x, y, z, w)), _Q_FRD_TO_FLU)
        norm = math.sqrt(sum(v * v for v in q_enu))
        if norm < 1e-9:
            return
        q_enu = tuple(v / norm for v in q_enu)
        if q_enu[3] < 0.0:
            q_enu = tuple(-v for v in q_enu)
        self._independent_attitude_enu = q_enu
        self._independent_attitude_stamp = self._now()
        self.core.update_independent_attitude(self._independent_attitude_stamp, q_enu)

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
        if self.slam_auto_align and not self.core._gps_jump_rejected:
            sats = metrics.get('satellites')
            hdop = metrics.get('hdop')
            # hdop >= 90（如 99.0）是缺失占位值，按未知处理
            gps_trusted = ((sats is None or sats >= 6) and
                           (hdop is None or hdop >= 90.0 or hdop <= 5.0))
            healthy, reason = self._slam_alignment_health(now)
            self.slam_align.set_slam_health(healthy, reason)
            if gps_trusted:
                self.slam_align.note_gps(now, enu, valid=True)
                if healthy:
                    self.slam_align.process(now)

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

    def _gps_enu_reference_available(self, now):
        gps = self.core._gps
        if gps is None or gps.fix_status < 0:
            return False
        if now - gps.stamp > self.core.config.gps_timeout:
            return False
        return not self.core._gps_jump_rejected

    def _slam_alignment_health(self, now):
        """仅在 SLAM 质量新鲜且正常跟踪时允许参与坐标系标定。

        失锁/relocalizing/退化/holding 或断流期间保持旧标定，但不再喂入新配对，
        避免冻结帧与 GPS 错配导致误重置或错误重标定。
        """
        stamp = self.core._slam_quality_stamp
        if stamp is None or now - stamp > self.core.config.slam_timeout:
            return False, "quality_stale"
        m = self.core._slam_metrics
        state = str(m.get('relocalization_state', 'lost')).lower()
        if state != 'tracking':
            return False, "slam_" + state
        if bool(m.get('holding', False)):
            return False, "slam_holding"
        if bool(m.get('degenerate', False)):
            return False, "slam_degenerate"
        verdict = str(m.get('verdict', '')).upper()
        if verdict in ('REJECT', 'ESTIMATOR_FAULT', 'NO_POINTS', 'LARGE'):
            return False, "slam_" + verdict.lower()
        try:
            mean_residual = float(m.get('mean_residual', 0.0) or 0.0)
        except (TypeError, ValueError):
            mean_residual = 0.0
        if mean_residual > self.core.config.slam_residual_max:
            return False, "slam_large_residual"
        novel = m.get('novel_frac')
        if novel is not None:
            try:
                if float(novel) > self.core.config.slam_novel_max:
                    return False, "slam_ghost_points"
            except (TypeError, ValueError):
                pass
        return True, "ok"

    def _slam_odom_cb(self, msg):
        now = self._now()
        pos = msg.pose.pose.position
        rpos = _quat_rotate(self.slam_yaw_quat, (pos.x, pos.y, pos.z))
        base_pos = (rpos[0] + self.slam_offset[0],
                    rpos[1] + self.slam_offset[1],
                    rpos[2] + self.slam_offset[2])
        o = msg.pose.pose.orientation
        sq = (o.x, o.y, o.z, o.w)
        if all(math.isfinite(v) for v in sq) and (abs(o.w) + abs(o.x) + abs(o.y) + abs(o.z)) > 1e-6:
            base_quat = _quat_mul(self.slam_yaw_quat, sq)
        else:
            base_quat = (0.0, 0.0, 0.0, 1.0)
        tw = msg.twist.twist.linear
        base_vel = _quat_rotate(self.slam_yaw_quat, (tw.x, tw.y, tw.z))

        if self.slam_auto_align:
            healthy, reason = self._slam_alignment_health(now)
            self.slam_align.set_slam_health(healthy, reason)
            # 暂停期间仍连续记录原始 SLAM 采样，恢复后可立即使用仍在窗口内的
            # 健康配对完成重拟合，避免每次 holding 抖动都清空缓冲导致死锁
            self.slam_align.note_slam(now, base_pos)
            if healthy:
                self.slam_align.process(now)
            else:
                # 断流/失锁期间不要用旧位置差分产生假速度
                self._slam_prev_pos = None
                self._slam_prev_pos_time = None

        calibrated = (not self.slam_auto_align) or self.slam_align.calibrated
        if self.slam_auto_align and self.slam_align.calibrated:
            position, orientation, aligned_vel = self.slam_align.slam_to_enu(
                base_pos, base_quat, base_vel)
            if not self._slam_align_logged_calibrated:
                self._slam_align_logged_calibrated = True
                st = self.slam_align.status()
                self.get_logger().info(
                    f'SLAM->ENU auto alignment calibrated: yaw={st["yaw_deg"]:.2f}deg '
                    f'offset={st["offset"]} pairs={st["pairs"]} '
                    f'residual={st["residual"]}m')
        else:
            position, orientation, aligned_vel = base_pos, base_quat, base_vel

        aligned_prev = self._slam_aligned_prev
        if calibrated and not aligned_prev:
            if self._slam_fallback_active:
                # 从未对齐相对坐标切换到 ENU 对齐坐标：通知 PX4 重置，避免跨帧跳变
                self.core.request_reanchor('slam_alignment_acquired')
            self._slam_fallback_active = False
            self._slam_prev_pos = None
            self._slam_prev_pos_time = None
        elif not calibrated and aligned_prev:
            self._slam_align_logged_calibrated = False
            self._slam_prev_pos = None
            self._slam_prev_pos_time = None
        self._slam_aligned_prev = calibrated

        if not calibrated:
            # 未完成对齐且 GPS 可用：送入错误帧会污染加权融合与姿态，暂不提供给核心
            if self._gps_enu_reference_available(now):
                return
            # 无 GPS 时退化为相对 SLAM 定位，保持基本飞行安全；跨帧切换用重锚定隔离
            if not self._slam_fallback_active:
                self.core.request_reanchor('slam_uncalibrated_fallback')
                self._slam_fallback_active = True

        # FAST-LIO /Odometry 的 twist 恒为零，用位置差分补充线速度，避免 PX4 收到假零速度
        twist_speed = math.sqrt(sum(v * v for v in aligned_vel))
        velocity = aligned_vel
        if (not math.isfinite(twist_speed) or twist_speed < 0.05):
            velocity = (0.0, 0.0, 0.0)
            if (self._slam_prev_pos is not None and
                    self._slam_prev_pos_time is not None):
                dt = now - self._slam_prev_pos_time
                if 1e-3 < dt <= 0.5:
                    velocity = tuple(
                        (position[i] - self._slam_prev_pos[i]) / dt
                        for i in range(3))
        self._slam_prev_pos = position
        self._slam_prev_pos_time = now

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
            novel_frac=data.get('novel_frac'),
            zmax_drift=data.get('zmax_drift'),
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
        if self.slam_auto_align and not self.slam_align.calibrated:
            # 未标定坐标系下发出的先验会与 FAST-LIO 内部位姿错帧，造成瞬移/重影
            return
        # 质量过期时 _evaluate 已把状态判为 LOST/无效；不要直接用可能陈旧的 metrics
        slam_state = str(slam_q.relocalization_state or 'lost').lower()
        quality_stale = (self.core._slam_quality_stamp is None or
                         now - self.core._slam_quality_stamp > self.core.config.slam_timeout or
                         slam_q.age > self.core.config.slam_timeout)
        if quality_stale or slam_q.level == 'LOST':
            slam_state = 'lost'
        holding = bool(self.core._slam_metrics.get('holding', False)) and not quality_stale
        degenerate = bool(self.core._slam_metrics.get('degenerate', False)) and not quality_stale
        verdict = (str(self.core._slam_metrics.get('verdict', '') or '').upper()
                   if not quality_stale else '')
        verdict_bad = verdict in ('REJECT', 'ESTIMATOR_FAULT', 'NO_POINTS', 'LARGE')
        no_points = (not quality_stale) and (
            verdict == 'NO_POINTS' or slam_q.reason == 'no_points')
        # 自跟踪正常（未退化、未在保护窗、质量有效）时无需外部先验；
        # 仅 tracking 但分数偏低但仍有效的情况也先让 SLAM 自行运行
        healthy = (not quality_stale and slam_state == 'tracking' and
                   slam_q.valid and not holding and not degenerate and
                   not verdict_bad)
        if healthy:
            self._slam_unhealthy_since = None
            return
        # 注意：FAST-LIO 失锁(REJECT)后必然进入 holding 保护窗，因此 lost + holding
        # 不能再被 holding 拦截，否则恢复先验永久发不出去（历史故障根因）
        slam_stale = (self.core._slam is None or
                      now - self.core._slam.stamp > self.core.config.slam_timeout)
        slam_lost = (slam_stale or slam_state == 'lost' or
                     slam_q.level == 'LOST' or quality_stale)
        if self._slam_unhealthy_since is None:
            self._slam_unhealthy_since = now
        unhealthy_for = now - self._slam_unhealthy_since
        if not slam_lost and unhealthy_for < self._recovery_unhealthy_grace:
            # 短暂 relocalizing/holding/degenerate 先由 FAST-LIO 自行重定位/解除保护窗；
            # 持续异常超过 grace 后也注入 GPS 先验，防止长期发散
            return

        # 无点空帧期间降低先验发布频率（FAST-LIO 侧也会跳过重复重建），
        # 保留最新先验待有效点云恢复后一次性注入
        if no_points and now - self._recovery_last_no_points_pub < self._recovery_no_points_period:
            return

        # 姿态优先使用独立姿态源（PX4），避免恢复后沿用 SLAM 漂移 yaw；
        # 无独立姿态时回退旧 SLAM 姿态并保持高协方差（FAST-LIO 仅修倾角）
        indep_ok = (self.core._independent_attitude is not None and
                    self.core._independent_attitude_stamp is not None and
                    now - self.core._independent_attitude_stamp <= self.core.config.attitude_timeout)
        if indep_ok:
            sample_q = self.core._independent_attitude
            att_source = 'independent'
            att_cov = self._recovery_trusted_att_cov
        else:
            sample = self.core._slam.pose if self.core._slam is not None else None
            sample_q = (sample.orientation if sample is not None and
                        sample.orientation_valid else (0.0, 0.0, 0.0, 1.0))
            att_source = 'slam'
            att_cov = 999.0
        self._recovery_attitude_source = att_source
        if self.slam_auto_align and self.slam_align.calibrated:
            base_pos, _, base_vel = self.slam_align.enu_to_slam(
                fix.position, None, fix.velocity)
            inv_yaw_q = _yaw_quat(-self.slam_align.yaw)
            base_q = _quat_mul(inv_yaw_q, sample_q)
        else:
            base_pos, base_vel, base_q = fix.position, fix.velocity, sample_q

        position = _quat_rotate(
            self.slam_yaw_inv_quat,
            tuple(base_pos[i] - self.slam_offset[i] for i in range(3)),
        )
        velocity = _quat_rotate(self.slam_yaw_inv_quat, base_vel)
        orientation = _quat_mul(self.slam_yaw_inv_quat, base_q)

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
            msg.pose.covariance[i] = att_cov
        for i in (0, 7, 14):
            msg.twist.covariance[i] = 1.0
        self.pub_recovery.publish(msg)
        self._recovery_last_pub = now
        if no_points:
            self._recovery_last_no_points_pub = now
        self._recovery_seq += 1

    def _publish_cb(self):
        now = self._now()
        out = self.core.update(now)
        gps_reason = self.core.last_status.get('gps', {}).get('reason', '')
        if gps_reason.startswith('position_jump'):
            self.get_logger().warning(
                'GPS position jump rejected; output held or stopped: ' + gps_reason,
                throttle_duration_sec=1.0)
        reset_seq = self.core.last_status.get('position_reset_seq', 0)
        reset_changed = reset_seq != self._last_announced_reset_seq
        source_changed = out.source != self._last_announced_source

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

        if reset_changed or source_changed or now - self._last_status_time >= self._status_period:
            self._last_status_time = now
            status = String()
            status_data = dict(self.core.last_status)
            #region debug-point fusion-observation
            gps = self.core._gps
            slam = self.core._slam
            backend_last = getattr(self.core.backend, 'last_selected', None)
            backend_output = getattr(self.core.backend, 'last_output', None)
            status_data['observed'] = {
                'gps_position': list(gps.position) if gps is not None else None,
                'gps_velocity': list(gps.velocity) if gps is not None else None,
                'gps_reference_position': (list(self.core._gps_reference_position)
                                           if self.core._gps_reference_position is not None else None),
                'gps_jump_rejected': self.core._gps_jump_rejected,
                'gps_jump_distance': self.core._gps_jump_distance,
                'gps_reacquire_started': self.core._gps_reacquire_started,
                'gps_reacquire_center': (list(self.core._gps_reacquire_center)
                                         if self.core._gps_reacquire_center is not None else None),
                'gps_reacquire_samples': self.core._gps_reacquire_samples,
                'slam_position': list(slam.pose.position) if slam is not None else None,
                'slam_velocity': list(slam.pose.velocity) if slam is not None else None,
                'last_valid_position': (list(self.core._last_output.position)
                                        if self.core._last_output is not None else None),
                'backend_selected': backend_last,
                'backend_position': (list(backend_output.position)
                                     if backend_output is not None else None),
                'independent_attitude': (
                    list(self.core._independent_attitude)
                    if self.core._independent_attitude is not None else None),
            }
            #endregion debug-point fusion-observation
            if self.slam_auto_align:
                status_data['alignment'] = self.slam_align.status()
            else:
                status_data['alignment'] = {
                    'enabled': False, 'calibrated': True, 'reason': 'static_offset'}
            status_data['slam_uncalibrated_fallback'] = bool(
                self.slam_auto_align and not self.slam_align.calibrated and
                self._slam_fallback_active)
            status_data['recovery_prior_seq'] = self._recovery_seq
            status_data['recovery_prior_active'] = bool(
                self._recovery_last_pub >= 0.0 and
                now - self._recovery_last_pub <= self._recovery_period * 2.0)
            status_data['recovery_prior_attitude_source'] = self._recovery_attitude_source
            status.data = json.dumps(status_data, ensure_ascii=False)
            self.pub_status.publish(status)
            self._last_announced_reset_seq = reset_seq
            self._last_announced_source = out.source

        # 重锚定状态先发布，PX4 桥接随后收到的离散位置才能携带新 reset_counter。
        # 绝不发布零/非有限位姿，否则 PX4 EKF 会被拉回原点。
        if (out.valid and
                all(math.isfinite(v) for v in out.position) and
                all(math.isfinite(v) for v in out.orientation) and
                all(math.isfinite(v) for v in out.velocity)):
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
