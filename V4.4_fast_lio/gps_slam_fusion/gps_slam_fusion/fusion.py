"""Adaptive GPS/SLAM source selection, smooth switching and extensible fusion backend.

Pure Python core (no ROS imports) so scenarios can be unit-tested directly.
"""
import math
from abc import ABC, abstractmethod
from collections import deque
from dataclasses import dataclass, field, replace
from typing import Dict, Optional, Tuple

from .quality import GPSQuality, GPSQualityEvaluator, SLAMQuality, SLAMQualityEvaluator

Vec3 = Tuple[float, float, float]
Quat = Tuple[float, float, float, float]  # x, y, z, w


def _clamp01(v):
    return max(0.0, min(1.0, float(v)))


def vec_lerp(a: Vec3, b: Vec3, alpha: float) -> Vec3:
    return (
        a[0] + (b[0] - a[0]) * alpha,
        a[1] + (b[1] - a[1]) * alpha,
        a[2] + (b[2] - a[2]) * alpha,
    )


def quat_normalize(q: Quat) -> Quat:
    n = math.sqrt(sum(c * c for c in q))
    if n < 1e-12:
        return (0.0, 0.0, 0.0, 1.0)
    return (q[0] / n, q[1] / n, q[2] / n, q[3] / n)


def quat_slerp(qa: Quat, qb: Quat, alpha: float) -> Quat:
    qa = quat_normalize(qa)
    qb = quat_normalize(qb)
    dot = sum(a * b for a, b in zip(qa, qb))
    if dot < 0.0:
        qb = tuple(-c for c in qb)
        dot = -dot
    if dot > 0.9995:
        return quat_normalize(tuple(
            qa[i] + (qb[i] - qa[i]) * alpha for i in range(4)))
    theta0 = math.acos(_clamp01(dot))
    sin_t0 = math.sin(theta0)
    theta = theta0 * alpha
    s0 = math.sin(theta0 - theta) / sin_t0
    s1 = math.sin(theta) / sin_t0
    return quat_normalize(tuple(qa[i] * s0 + qb[i] * s1 for i in range(4)))


def quat_angle(a: Quat, b: Quat) -> float:
    """Rotation angle (rad) between two quaternions."""
    a = quat_normalize(a)
    b = quat_normalize(b)
    dot = abs(sum(x * y for x, y in zip(a, b)))
    return 2.0 * math.acos(_clamp01(dot))


def smoothstep(t: float) -> float:
    t = _clamp01(t)
    return t * t * (3.0 - 2.0 * t)


def quat_mul(a: Quat, b: Quat) -> Quat:
    ax, ay, az, aw = a
    bx, by, bz, bw = b
    return (
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
        aw * bw - ax * bx - ay * by - az * bz,
    )


def yaw_quat(yaw: float) -> Quat:
    return (0.0, 0.0, math.sin(yaw * 0.5), math.cos(yaw * 0.5))


def _rotate_z(yaw: float, v: Vec3) -> Vec3:
    c, s = math.cos(yaw), math.sin(yaw)
    return (c * v[0] - s * v[1], s * v[0] + c * v[1], v[2])


def _wrap_angle(a: float) -> float:
    return math.atan2(math.sin(a), math.cos(a))


class SlamEnuAlignment:
    """Estimate the 2D rigid transform (yaw + translation) from SLAM frame to ENU.

    FAST-LIO 的 camera_init 偏航基准由初始化时载体朝向决定，与 ENU 之间通常存在
    固定但未知的偏航偏移。这里利用同一时间段内 SLAM 与 GPS 的位置采样对估计
    ``p_enu = Rz(yaw) * p_slam + offset``，只有观测到足够的平移基线且拟合一致时
    才输出有效结果；GPS 丢失后保持已标定变换，保证定位连续性。
    """

    def __init__(self, pair_window: float = 6.0, min_baseline: float = 0.8,
                 min_total_motion: float = 1.0, sync_gap: float = 0.35,
                 reset_residual: float = 5.0, reset_time: float = 2.0,
                 max_offset_spread: float = 1.0, max_fit_residual: float = 1.5,
                 min_pairs: int = 5, max_slam_gap: float = 0.8,
                 reset_min_slam_motion: float = 1.0,
                 max_recalib_offset_jump: float = 3.0,
                 max_recalib_yaw_jump: float = 0.6,
                 recalib_reject_hold: float = 10.0,
                 refit_timeout: float = 2.0):
        self.pair_window = float(pair_window)
        self.min_baseline = float(min_baseline)
        self.min_total_motion = float(min_total_motion)
        self.sync_gap = float(sync_gap)
        self.reset_residual = float(reset_residual)
        self.reset_time = float(reset_time)
        self.max_offset_spread = float(max_offset_spread)
        self.max_fit_residual = float(max_fit_residual)
        self.min_pairs = max(2, int(min_pairs))
        self.max_slam_gap = float(max_slam_gap)
        self.reset_min_slam_motion = float(reset_min_slam_motion)
        self.max_recalib_offset_jump = float(max_recalib_offset_jump)
        self.max_recalib_yaw_jump = float(max_recalib_yaw_jump)
        self.recalib_reject_hold = float(max(0.0, recalib_reject_hold))
        self.refit_timeout = float(max(0.0, refit_timeout))
        self._previous_calibration = None
        self._reject_hold_until = None
        self._refit_started = None

        self._slam_samples = deque(maxlen=400)
        self._gps_samples = deque(maxlen=200)
        self._pairs = deque(maxlen=120)
        self._last_paired_gps_stamp = None
        self._last_slam_stamp = None
        self._healthy = True
        self._pause_reason = ""

        self.calibrated = False
        self.yaw = 0.0
        self.offset: Vec3 = (0.0, 0.0, 0.0)
        self.reason = "initializing"
        self.pair_count = 0
        self.baseline = 0.0
        self.residual = None
        self.yaw_confidence = 0.0
        self.offset_spread = 0.0
        self._inconsistent_since = None
        self._inconsistent_ref_pos = None

    def _clear_buffers(self):
        self._slam_samples.clear()
        self._gps_samples.clear()
        self._pairs.clear()
        self._last_paired_gps_stamp = None
        self._last_slam_stamp = None
        self._inconsistent_since = None
        self._inconsistent_ref_pos = None

    def set_slam_health(self, healthy: bool, reason: str = "slam_unhealthy"):
        """SLAM 健康门控：失锁/退化/holding/断流期间暂停采样并清空缓冲。

        已标定的 yaw/offset 保留，供恢复先验把 GPS 位姿映射回相机初始帧；
        只有重新标定才会覆盖它，避免一次失锁导致恢复链路永久失效。
        """
        healthy = bool(healthy)
        if healthy:
            if not self._healthy:
                self._healthy = True
                self._pause_reason = ""
                # 保留暂停前仍在 pair_window 内的配对，避免 holding 短暂抖动
                # 反复清空缓冲导致永远凑不够 min_pairs（对齐死锁）
                self.reason = "calibrated" if self.calibrated else "waiting_for_samples"
            return
        if self._healthy:
            self._pause_reason = str(reason or "slam_unhealthy")
            self._healthy = False
            self.residual = None
            self.reason = "paused_" + self._pause_reason
        elif reason:
            self._pause_reason = str(reason)
            self.reason = "paused_" + self._pause_reason

    def reset_calibration(self, reason: str = "reset"):
        self._clear_buffers()
        self._previous_calibration = None
        self._reject_hold_until = None
        self._refit_started = None
        self.calibrated = False
        self.yaw = 0.0
        self.offset = (0.0, 0.0, 0.0)
        self.reason = reason
        self.pair_count = 0
        self.baseline = 0.0
        self.residual = None
        self.yaw_confidence = 0.0
        self.offset_spread = 0.0

    def note_slam(self, stamp: float, position: Vec3):
        stamp = float(stamp)
        if (self._last_slam_stamp is not None and
                stamp - self._last_slam_stamp > self.max_slam_gap):
            # SLAM 数据跨大间隙：旧配对与新样本不再对应同一段轨迹，清缓冲但保留标定
            self._clear_buffers()
            if self._healthy:
                self.reason = "calibrated" if self.calibrated else "waiting_for_samples"
        self._slam_samples.append((stamp, tuple(position)))
        self._last_slam_stamp = stamp

    def note_gps(self, stamp: float, position: Vec3, valid: bool = True):
        if not valid:
            return
        self._gps_samples.append((float(stamp), tuple(position)))

    @staticmethod
    def _interp(samples, stamp: float):
        if len(samples) < 2:
            return None
        prev = None
        for entry in samples:
            if entry[0] <= stamp:
                prev = entry
                continue
            if prev is None:
                return None
            dt = entry[0] - prev[0]
            if dt <= 1e-6 or dt > 1.0:
                return None
            alpha = (stamp - prev[0]) / dt
            p0, p1 = prev[1], entry[1]
            return tuple(p0[i] + (p1[i] - p0[i]) * alpha for i in range(3))
        return None

    def process(self, now: float):
        if not self._healthy:
            # 暂停期间仅剪除过期样本，保留仍在窗口内的健康配对供恢复后拟合
            while self._slam_samples and self._slam_samples[0][0] < now - 2.5:
                self._slam_samples.popleft()
            while self._gps_samples and self._gps_samples[0][0] < now - 2.5:
                self._gps_samples.popleft()
            while self._pairs and self._pairs[0][0] < now - self.pair_window:
                self._pairs.popleft()
            self.residual = None
            self.reason = "paused_" + (self._pause_reason or "slam_unhealthy")
            return
        # 保留最近 2.5s 原始采样用于时间插值，剪除过期配对
        while self._slam_samples and self._slam_samples[0][0] < now - 2.5:
            self._slam_samples.popleft()
        while self._gps_samples and self._gps_samples[0][0] < now - 2.5:
            self._gps_samples.popleft()
        while self._pairs and self._pairs[0][0] < now - self.pair_window:
            self._pairs.popleft()

        # 仅在 GPS 时间戳被前后 SLAM 采样夹住时配对（线性插值，避免高速时间偏差）
        new_pair = None
        for stamp, g_pos in self._gps_samples:
            if self._last_paired_gps_stamp is not None and stamp <= self._last_paired_gps_stamp:
                continue
            if now - stamp > self.sync_gap * 2.0:
                continue
            s_pos = self._interp(self._slam_samples, stamp)
            if s_pos is None:
                continue
            pair = (stamp, s_pos, g_pos)
            self._pairs.append(pair)
            self._last_paired_gps_stamp = stamp
            new_pair = pair

        if not self._pairs:
            if not self.calibrated:
                if not self._maybe_restore_previous(now):
                    self.reason = "waiting_for_samples"
            return

        if not self.calibrated:
            self._fit(now)
        else:
            self._check_inconsistency(now, new_pair)

    def _restore_previous(self, now: float,
                          reason: str = "frame_inconsistent_rejected") -> bool:
        prev = self._previous_calibration
        if prev is None:
            return False
        self.calibrated = True
        self.yaw = prev["yaw"]
        self.offset = prev["offset"]
        self.pair_count = prev["pair_count"]
        self.baseline = prev["baseline"]
        self.residual = prev["residual"]
        self.yaw_confidence = prev["yaw_confidence"]
        self.offset_spread = prev["offset_spread"]
        self._previous_calibration = None
        self._refit_started = None
        self._inconsistent_since = None
        self._inconsistent_ref_pos = None
        self._reject_hold_until = now + self.recalib_reject_hold
        self.reason = reason
        return True

    def _maybe_restore_previous(self, now: float) -> bool:
        if self.calibrated or self._previous_calibration is None:
            return False
        if (self._refit_started is not None and
                now - self._refit_started >= self.refit_timeout):
            # 重拟合持续失败/无足够配对：恢复旧标定，避免长期停留在未标定状态
            # （未标定时 SLAM 样本被丢弃、恢复先验也无法发布，形成死锁）
            return self._restore_previous(now)
        return False

    def _fit(self, now: float):
        pairs = list(self._pairs)
        if len(pairs) < self.min_pairs:
            if not self._maybe_restore_previous(now):
                self.reason = "waiting_for_samples"
            return

        total_motion = 0.0
        for i in range(1, len(pairs)):
            total_motion += math.hypot(
                pairs[i][2][0] - pairs[i - 1][2][0],
                pairs[i][2][1] - pairs[i - 1][2][1])
        if total_motion < self.min_total_motion:
            if not self._maybe_restore_previous(now):
                self.reason = "waiting_for_motion"
            return

        # 位置增量方向估计 yaw（平移基线足够才参与）
        angles = []
        for i in range(len(pairs)):
            si, gi = pairs[i][1], pairs[i][2]
            for j in range(i + 1, len(pairs)):
                sj, gj = pairs[j][1], pairs[j][2]
                ds = (sj[0] - si[0], sj[1] - si[1])
                dg = (gj[0] - gi[0], gj[1] - gi[1])
                bs = math.hypot(*ds)
                bg = math.hypot(*dg)
                if bs < self.min_baseline or bg < self.min_baseline:
                    continue
                ratio = bg / bs
                if ratio < 0.5 or ratio > 1.6:
                    continue
                ang = _wrap_angle(
                    math.atan2(dg[1], dg[0]) - math.atan2(ds[1], ds[0]))
                angles.append((ang, min(bs, bg)))
        if not angles:
            if not self._maybe_restore_previous(now):
                self.reason = "waiting_for_baseline"
            return

        # 圆周加权均值 + 离群剔除
        def circular_mean(items):
            sw = sum(w for _, w in items)
            if sw <= 1e-9:
                return 0.0, 0.0
            cx = sum(w * math.cos(a) for a, w in items) / sw
            sy = sum(w * math.sin(a) for a, w in items) / sw
            return math.atan2(sy, cx), math.hypot(cx, sy)

        yaw, conf = circular_mean(angles)
        inliers = [(a, w) for a, w in angles
                   if abs(_wrap_angle(a - yaw)) < 0.25]
        if len(inliers) >= 2:
            yaw, conf = circular_mean(inliers)
        if conf < 0.90:
            if not self._maybe_restore_previous(now):
                self.reason = "yaw_low_confidence"
            return

        # 平移估计与一致性检查
        offsets = []
        for _, s, g in pairs:
            rotated = _rotate_z(yaw, s)
            offsets.append(tuple(g[i] - rotated[i] for i in range(3)))
        xs = sorted(o[0] for o in offsets)
        ys = sorted(o[1] for o in offsets)
        zs = sorted(o[2] for o in offsets)

        def median(vals):
            n = len(vals)
            if n % 2:
                return vals[n // 2]
            return 0.5 * (vals[n // 2 - 1] + vals[n // 2])

        offset = (median(xs), median(ys), median(zs))
        residuals = []
        spread = 0.0
        for _, s, g in pairs:
            pred = _rotate_z(yaw, s)
            err = [pred[i] + offset[i] - g[i] for i in range(3)]
            residuals.append(math.sqrt(sum(e * e for e in err)))
            spread = max(spread, math.hypot(err[0], err[1]))
        residual = max(residuals) if residuals else 0.0
        if spread > self.max_offset_spread or residual > self.max_fit_residual:
            self.residual = residual
            self.offset_spread = spread
            if not self._maybe_restore_previous(now):
                self.reason = "fit_inconsistent"
            return

        prev = self._previous_calibration
        if prev is not None:
            offset_jump = math.dist(offset, prev["offset"])
            yaw_jump = abs(_wrap_angle(yaw - prev["yaw"]))
            if (offset_jump > self.max_recalib_offset_jump or
                    yaw_jump > self.max_recalib_yaw_jump):
                # 重标定结果相对旧标定大幅跳变（世界帧重启/错帧配对），拒绝吸收，
                # 恢复旧标定并进入冷却期，避免每 2s 反复重置造成 cal 0/1 抖动
                self._restore_previous(now)
                return

        self._previous_calibration = None
        self.calibrated = True
        self.yaw = yaw
        self.offset = offset
        self.reason = "calibrated"
        self.pair_count = len(pairs)
        self.baseline = max(
            math.hypot(pairs[-1][1][0] - pairs[0][1][0],
                       pairs[-1][1][1] - pairs[0][1][1]),
            math.hypot(pairs[-1][2][0] - pairs[0][2][0],
                       pairs[-1][2][1] - pairs[0][2][1]))
        self.residual = residual
        self.yaw_confidence = conf
        self.offset_spread = spread
        self._inconsistent_since = None
        self._inconsistent_ref_pos = None

    def _check_inconsistency(self, now: float, new_pair):
        if new_pair is None:
            return
        _, s_pos, g_pos = new_pair
        pred = _rotate_z(self.yaw, s_pos)
        err = tuple(pred[i] + self.offset[i] - g_pos[i] for i in range(3))
        self.residual = math.sqrt(sum(e * e for e in err))
        if self.residual <= self.reset_residual:
            self._inconsistent_since = None
            self._inconsistent_ref_pos = None
            self._reject_hold_until = None
            if self.reason in ("frame_inconsistent_hold",
                               "frame_inconsistent_rejected"):
                self.reason = "calibrated"
            return
        if (self._reject_hold_until is not None and
                now < self._reject_hold_until):
            # 刚拒绝过一次错误重标定：冷却期内不再重复重置标定，仅报告不一致，
            # 由一致性门控抑制异常 SLAM，等待地图/对齐恢复一致
            self._inconsistent_since = None
            self._inconsistent_ref_pos = None
            self.reason = "frame_inconsistent_rejected"
            return
        if self._inconsistent_since is None:
            self._inconsistent_since = now
            self._inconsistent_ref_pos = s_pos
            self.reason = "frame_inconsistent_hold"
            return
        # 只有 SLAM 自身持续健康运动（不是冻结/停顿）且残差长期超限，才怀疑世界帧重启
        moved = 0.0
        if self._inconsistent_ref_pos is not None:
            moved = math.hypot(
                s_pos[0] - self._inconsistent_ref_pos[0],
                s_pos[1] - self._inconsistent_ref_pos[1])
        if (now - self._inconsistent_since >= self.reset_time and
                moved >= self.reset_min_slam_motion):
            # SLAM 世界帧可能已重启/改变，备份旧标定后重新收集健康配对；
            # 重拟合若相对旧标定大幅跳变会被拒绝并恢复旧标定
            backup = {
                "yaw": self.yaw,
                "offset": self.offset,
                "pair_count": self.pair_count,
                "baseline": self.baseline,
                "residual": self.residual,
                "yaw_confidence": self.yaw_confidence,
                "offset_spread": self.offset_spread,
            }
            self.reset_calibration("frame_inconsistent_reset")
            self._previous_calibration = backup
            self._refit_started = now

    def slam_to_enu(self, position: Vec3, orientation: Optional[Quat] = None,
                    velocity: Optional[Vec3] = None):
        rotated = _rotate_z(self.yaw, position)
        enu_pos = tuple(rotated[i] + self.offset[i] for i in range(3))
        enu_vel = _rotate_z(self.yaw, velocity) if velocity is not None else None
        enu_quat = (quat_mul(yaw_quat(self.yaw), orientation)
                    if orientation is not None else None)
        return enu_pos, enu_quat, enu_vel

    def enu_to_slam(self, position: Vec3, orientation: Optional[Quat] = None,
                    velocity: Optional[Vec3] = None):
        shifted = tuple(position[i] - self.offset[i] for i in range(3))
        slam_pos = _rotate_z(-self.yaw, shifted)
        slam_vel = _rotate_z(-self.yaw, velocity) if velocity is not None else None
        slam_quat = (quat_mul(yaw_quat(-self.yaw), orientation)
                     if orientation is not None else None)
        return slam_pos, slam_quat, slam_vel

    def status(self) -> Dict:
        return {
            "enabled": True,
            "calibrated": self.calibrated,
            "yaw": round(self.yaw, 4),
            "yaw_deg": round(math.degrees(self.yaw), 2),
            "offset": [round(v, 3) for v in self.offset],
            "reason": self.reason,
            "pairs": self.pair_count,
            "baseline": round(self.baseline, 3),
            "residual": round(self.residual, 3) if self.residual is not None else None,
            "yaw_confidence": round(self.yaw_confidence, 3),
        }


@dataclass
class FusionConfig:
    # Quality evaluation timeouts
    gps_timeout: float = 2.0
    slam_timeout: float = 1.0
    gps_excellent_score: float = 0.80
    gps_good_score: float = 0.60
    gps_fair_score: float = 0.40
    gps_poor_score: float = 0.20
    slam_tracking_score: float = 0.50
    # Switching thresholds / hysteresis
    gps_excellent_threshold: float = 0.80
    gps_degrade_threshold: float = 0.50
    gps_min_usable_score: float = 0.20
    slam_reliable_threshold: float = 0.75
    slam_min_usable_score: float = 0.25
    confirm_time: float = 0.15
    slam_recovery_confirm_time: float = 2.0
    # SLAM 仍可用但降级（非失锁）时切向 GPS 的确认时间，抑制重影门控抖动
    slam_degrade_confirm_time: float = 1.0
    transition_duration: float = 1.0
    # GPS 卫星质量再高也必须通过位置连续性检查
    gps_max_speed: float = 8.0
    # 速度门限余量：吸收 GPS 速度瞬时抖动与合法高速飞行（如 8.16 m/s > 8.0）
    gps_speed_margin: float = 1.25
    gps_jump_tolerance: float = 2.0
    gps_reacquire_confirm_time: float = 3.0
    gps_reacquire_max_spread: float = 3.0
    # 跨源一致性门控：GPS 可靠且 SLAM 对齐后残差过大时，抑制漂移的 SLAM
    consistency_enabled: bool = True
    consistency_max_residual: float = 2.5
    consistency_release_residual: float = 1.8
    consistency_min_gps_score: float = 0.60
    # 独立姿态源（PX4 attitude）超时与 SLAM 配准残差门限
    attitude_timeout: float = 0.5
    # SLAM 姿态与 PX4 独立姿态偏差超过该角度时不再信任 SLAM 姿态（回退独立姿态）
    attitude_divergence_max: float = 0.35
    slam_residual_warn: float = 0.8
    slam_residual_max: float = 2.0
    # 地图重影/高度漂移门限（由 FAST-LIO 逐帧点云高度直方图计算）
    slam_novel_warn: float = 0.20
    slam_novel_max: float = 0.35
    slam_zdrift_warn: float = 6.0
    slam_zdrift_max: float = 12.0
    # Fusion backend selection: "switch" (smooth crossfade) or "weighted" (score-weighted)
    fusion_mode: str = "switch"
    weighted_power: float = 2.0
    weighted_smoothing_tau: float = 0.35
    # Mapping mode: conservative SLAM-first rules + map write gating.
    # When SLAM falls back to GPS, map updates are suspended (process stays
    # alive); once SLAM is reliable again, writes resume automatically.
    mapping_mode: bool = False
    mapping_slam_write_threshold: float = 0.75
    mapping_slam_lost_threshold: float = 0.35
    mapping_switch_confirm_time: float = 1.5
    mapping_recovery_confirm_time: float = 2.0
    mapping_gps_min_score: float = 0.60


@dataclass
class PoseSample:
    stamp: float
    position: Vec3
    orientation: Quat = (0.0, 0.0, 0.0, 1.0)
    velocity: Vec3 = (0.0, 0.0, 0.0)
    orientation_valid: bool = True


@dataclass
class FusionOutput:
    position: Vec3 = (0.0, 0.0, 0.0)
    orientation: Quat = (0.0, 0.0, 0.0, 1.0)
    velocity: Vec3 = (0.0, 0.0, 0.0)
    source: str = "NONE"
    weights: Dict[str, float] = field(default_factory=lambda: {"gps": 0.0, "slam": 0.0})
    transition_active: bool = False
    transition_progress: float = 1.0
    reason: str = ""
    switching: bool = False
    valid: bool = False


def _pose_valid(pose: Optional[PoseSample]) -> bool:
    return pose is not None and all(math.isfinite(v) for v in pose.position)


class FusionBackend(ABC):
    """Extensible fusion interface (future EKF / factor-graph backends plug in here)."""

    @abstractmethod
    def reset(self):
        raise NotImplementedError

    @abstractmethod
    def update(self, dt, active_source, gps_target, slam_target,
               gps_weight, slam_weight) -> FusionOutput:
        raise NotImplementedError


class SwitchSmoothBackend(FusionBackend):
    """Primary-source switching with smoothstep + slerp crossfade during transitions."""

    def __init__(self, transition_duration=1.0):
        self.transition_duration = float(transition_duration)
        self.reset()

    def reset(self):
        self.last_output: Optional[FusionOutput] = None
        self.last_selected: Optional[str] = None
        self.transition_active = False
        self.transition_time = 0.0
        self.from_pos: Vec3 = (0.0, 0.0, 0.0)
        self.from_quat: Quat = (0.0, 0.0, 0.0, 1.0)
        self.from_vel: Vec3 = (0.0, 0.0, 0.0)

    @staticmethod
    def _hold_output(last: Optional[FusionOutput], reason="hold") -> FusionOutput:
        if last is None:
            return FusionOutput(source="NONE", valid=False, reason=reason)
        return FusionOutput(
            position=last.position,
            orientation=last.orientation,
            velocity=(0.0, 0.0, 0.0),
            source="HOLD",
            weights={"gps": 0.0, "slam": 0.0},
            transition_active=False,
            transition_progress=1.0,
            reason=reason,
            valid=True,
        )

    def update(self, dt, active_source, gps_target, slam_target,
               gps_weight, slam_weight) -> FusionOutput:
        if active_source == "HOLD":
            self.transition_active = False
            self.last_selected = "HOLD"
            out = self._hold_output(self.last_output, "hold")
            self.last_output = out
            return out

        target = gps_target if active_source == "GPS" else slam_target
        if not _pose_valid(target):
            self.transition_active = False
            self.last_selected = "HOLD"
            out = self._hold_output(self.last_output, "target_unavailable")
            self.last_output = out
            return out

        if self.last_output is None or self.last_output.source == "NONE":
            weights = {"gps": 1.0 if active_source == "GPS" else 0.0,
                       "slam": 1.0 if active_source == "SLAM" else 0.0}
            out = FusionOutput(
                position=target.position,
                orientation=quat_normalize(target.orientation),
                velocity=target.velocity,
                source=active_source,
                weights=weights,
                transition_active=False,
                transition_progress=1.0,
                valid=True,
            )
            self.last_selected = active_source
            self.transition_active = False
            self.last_output = out
            return out

        if active_source != self.last_selected:
            # Start a crossfade from the current output pose to the new source.
            self.from_pos = self.last_output.position
            self.from_quat = self.last_output.orientation
            self.from_vel = self.last_output.velocity
            self.transition_time = 0.0
            self.transition_active = self.transition_duration > 0.0
            self.last_selected = active_source
            if not self.transition_active:
                self.transition_progress = 1.0

        weights = {"gps": 1.0 if active_source == "GPS" else 0.0,
                   "slam": 1.0 if active_source == "SLAM" else 0.0}
        if self.transition_active:
            self.transition_time += max(0.0, dt)
            progress = _clamp01(self.transition_time / max(self.transition_duration, 1e-9))
            alpha = smoothstep(progress)
            target_quat = (target.orientation if target.orientation_valid
                           else self.from_quat)
            pos = vec_lerp(self.from_pos, target.position, alpha)
            quat = quat_slerp(self.from_quat, target_quat, alpha)
            vel = vec_lerp(self.from_vel, target.velocity, alpha)
            done = progress >= 1.0
            if done:
                self.transition_active = False
            out = FusionOutput(
                position=pos,
                orientation=quat,
                velocity=vel,
                source=active_source,
                weights=weights,
                transition_active=not done,
                transition_progress=progress,
                valid=True,
            )
        else:
            target_quat = (target.orientation if target.orientation_valid
                           else self.last_output.orientation)
            out = FusionOutput(
                position=target.position,
                orientation=quat_normalize(target_quat),
                velocity=target.velocity,
                source=active_source,
                weights=weights,
                transition_active=False,
                transition_progress=1.0,
                valid=True,
            )
        self.last_output = out
        return out


class WeightedFusionBackend(FusionBackend):
    """Score-weighted continuous fusion of GPS and SLAM (EKF-ready extension)."""

    def __init__(self, weight_power=2.0, smoothing_tau=0.35):
        self.weight_power = float(weight_power)
        self.smoothing_tau = float(smoothing_tau)
        self.reset()

    def reset(self):
        self.last_output: Optional[FusionOutput] = None
        self.w_gps = None
        self.w_slam = None

    def update(self, dt, active_source, gps_target, slam_target,
               gps_weight, slam_weight) -> FusionOutput:
        g_ok = _pose_valid(gps_target) and gps_weight > 0.0
        s_ok = _pose_valid(slam_target) and slam_weight > 0.0
        if not g_ok and not s_ok:
            if self.last_output is None:
                out = FusionOutput(source="NONE", valid=False)
            else:
                out = FusionOutput(
                    position=self.last_output.position,
                    orientation=self.last_output.orientation,
                    velocity=(0.0, 0.0, 0.0),
                    source="HOLD",
                    weights={"gps": 0.0, "slam": 0.0},
                    transition_active=False,
                    transition_progress=1.0,
                    valid=True,
                )
            self.last_output = out
            return out

        if g_ok and s_ok:
            wg_raw = max(gps_weight, 0.0) ** self.weight_power
            ws_raw = max(slam_weight, 0.0) ** self.weight_power
            total = wg_raw + ws_raw
            if total <= 0.0:
                wg_t, ws_t = 0.5, 0.5
            else:
                wg_t, ws_t = wg_raw / total, ws_raw / total
            if self.w_gps is None or self.smoothing_tau <= 0.0:
                wg, ws = wg_t, ws_t
            else:
                alpha = 1.0 - math.exp(-max(0.0, dt) / self.smoothing_tau)
                wg = self.w_gps + (wg_t - self.w_gps) * alpha
                ws = self.w_slam + (ws_t - self.w_slam) * alpha
                wsum = wg + ws
                if wsum > 0.0:
                    wg, ws = wg / wsum, ws / wsum
            self.w_gps, self.w_slam = wg, ws
            gp, gv = gps_target.position, gps_target.velocity
            sp, sv = slam_target.position, slam_target.velocity
            pos = (
                wg * gp[0] + ws * sp[0],
                wg * gp[1] + ws * sp[1],
                wg * gp[2] + ws * sp[2],
            )
            vel = (
                wg * gv[0] + ws * sv[0],
                wg * gv[1] + ws * sv[1],
                wg * gv[2] + ws * sv[2],
            )
            # GPS provides no attitude; use SLAM attitude whenever available.
            if slam_target.orientation_valid:
                quat = quat_normalize(slam_target.orientation)
            elif self.last_output is not None:
                quat = self.last_output.orientation
            else:
                quat = (0.0, 0.0, 0.0, 1.0)
            if wg > 0.05 and ws > 0.05:
                source = "FUSED"
            else:
                source = "GPS" if wg >= ws else "SLAM"
        else:
            # Only one source usable: ease toward it from the previous fused pose.
            wg, ws = (1.0, 0.0) if g_ok else (0.0, 1.0)
            self.w_gps, self.w_slam = wg, ws
            target = gps_target if g_ok else slam_target
            if (self.last_output is None or self.last_output.source in ("NONE", "HOLD")
                    or self.smoothing_tau <= 0.0):
                pos = target.position
                vel = target.velocity
                quat = (quat_normalize(target.orientation)
                        if target.orientation_valid else
                        (self.last_output.orientation if self.last_output else
                         (0.0, 0.0, 0.0, 1.0)))
            else:
                alpha = 1.0 - math.exp(-max(0.0, dt) / self.smoothing_tau)
                pos = vec_lerp(self.last_output.position, target.position, alpha)
                vel = vec_lerp(self.last_output.velocity, target.velocity, alpha)
                tq = (target.orientation if target.orientation_valid
                      else self.last_output.orientation)
                quat = quat_slerp(self.last_output.orientation, tq, alpha)
            source = "GPS" if g_ok else "SLAM"

        out = FusionOutput(
            position=pos,
            orientation=quat,
            velocity=vel,
            source=source,
            weights={"gps": wg, "slam": ws},
            transition_active=False,
            transition_progress=1.0,
            valid=True,
        )
        self.last_output = out
        return out


@dataclass
class _GpsState:
    stamp: float
    position: Vec3
    velocity: Vec3 = (0.0, 0.0, 0.0)
    fix_status: int = 0


@dataclass
class _SlamState:
    stamp: float
    pose: PoseSample
    features: int = 0
    tracking_success_rate: float = 0.0
    relocalization_state: str = "lost"


class FusionCore:
    """Combines source quality evaluation, source decision logic and a fusion backend."""

    def __init__(self, config: Optional[FusionConfig] = None, backend: Optional[FusionBackend] = None):
        self.config = config or FusionConfig()
        cfg = self.config
        self.gps_eval = GPSQualityEvaluator(
            timeout=cfg.gps_timeout,
            excellent=cfg.gps_excellent_score,
            good=cfg.gps_good_score,
            fair=cfg.gps_fair_score,
            poor=cfg.gps_poor_score,
        )
        self.slam_eval = SLAMQualityEvaluator(
            timeout=cfg.slam_timeout,
            tracking_threshold=cfg.slam_tracking_score,
            residual_warn=cfg.slam_residual_warn,
            residual_max=cfg.slam_residual_max,
            novel_warn=cfg.slam_novel_warn,
            novel_max=cfg.slam_novel_max,
            zdrift_warn=cfg.slam_zdrift_warn,
            zdrift_max=cfg.slam_zdrift_max,
        )
        if backend is not None:
            self.backend = backend
        elif cfg.fusion_mode == "weighted" and not cfg.mapping_mode:
            self.backend = WeightedFusionBackend(
                cfg.weighted_power, cfg.weighted_smoothing_tau)
        else:
            self.backend = SwitchSmoothBackend(cfg.transition_duration)

        self.active_source = "NONE"
        self.pending_source: Optional[str] = None
        self.pending_time = 0.0
        self._pending_confirm_time = cfg.confirm_time
        self.last_switch: Optional[Dict] = None
        self._last_update_time: Optional[float] = None

        # Mapping mode state
        self.scan_usable: bool = True
        self.mapping_suspended: bool = False
        self.mapping_suspend_reason: str = ""
        self._mapping_slam_started: bool = False
        self._slam_sample_seen: bool = False

        self._gps_metrics = {"satellites": None, "hdop": None, "snr": None}
        self._gps_quality_stamp: Optional[float] = None
        self._slam_metrics = {
            "features_matched": 0, "tracking_success_rate": 0.0,
            "relocalization_state": "lost", "degenerate": False,
            "holding": False, "effective_features": 0,
            "verdict": "", "mean_residual": 0.0,
            "novel_frac": None, "zmax_drift": None,
        }
        self._slam_quality_stamp: Optional[float] = None
        self._gps: Optional[_GpsState] = None
        self._gps_reference_position: Optional[Vec3] = None
        self._gps_reference_stamp: Optional[float] = None
        self._gps_last_sample_stamp: Optional[float] = None
        self._gps_jump_rejected = False
        self._gps_jump_distance = 0.0
        self._gps_reanchored = False
        self._gps_reacquire_started: Optional[float] = None
        self._gps_reacquire_center: Optional[Vec3] = None
        self._gps_reacquire_samples = 0
        self._gps_reacquire_last_stamp: Optional[float] = None
        # 跨源一致性门控状态
        self._slam_consistency_gated = False
        self._consistency_reason = "initializing"
        self._consistency_residual: Optional[float] = None
        # 节点请求的离散重锚定（如 SLAM 坐标系对齐切换后通知 PX4 重置）
        self._force_reanchor = False
        self._force_reanchor_reason = ""
        self._position_reset_seq = 0
        self._slam: Optional[_SlamState] = None
        self._last_orientation: Quat = (0.0, 0.0, 0.0, 1.0)
        self._has_orientation = False
        # 独立姿态（如 PX4 vehicle_attitude）：SLAM 不可用/被门控时不依赖 SLAM 姿态
        self._independent_attitude: Optional[Quat] = None
        self._independent_attitude_stamp: Optional[float] = None
        self._last_attitude_source = "identity"
        self._last_output: Optional[FusionOutput] = None
        self.last_status: Dict = {}

    # ---- input ingestion -------------------------------------------------
    def update_independent_attitude(self, now, orientation):
        """Record an external attitude sample (e.g. PX4 vehicle_attitude in ENU)."""
        try:
            q = tuple(float(v) for v in orientation)
        except (TypeError, ValueError):
            return
        if len(q) != 4 or not all(math.isfinite(v) for v in q):
            return
        q = quat_normalize(q)
        if q[3] < 0.0:
            q = tuple(-v for v in q)
        self._independent_attitude = q
        self._independent_attitude_stamp = float(now)

    def update_gps_fix(self, now, position, velocity=(0.0, 0.0, 0.0),
                       fix_status=0, satellites=None, hdop=None, snr=None):
        now = float(now)
        position = tuple(float(v) for v in position)
        fix_status = int(fix_status)
        finite_position = all(math.isfinite(v) for v in position)
        self._gps_jump_rejected = False
        self._gps_jump_distance = 0.0
        reacquisition_jump = False
        prev_gps = self._gps
        if (fix_status >= 0 and finite_position and
                self._gps_reference_position is not None and
                self._gps_reference_stamp is not None):
            dt = now - self._gps_reference_stamp
            if dt > 1e-6:
                self._gps_jump_distance = math.dist(position, self._gps_reference_position)
                base_speed = (self.config.gps_max_speed *
                              self.config.gps_speed_margin)
                # 基于 GPS 上报速度自适应放宽门限，避免合法高速飞行被误判为跳变；
                # 上限为基础门限的 2 倍，防止异常大速度绕过跳变保护。
                speed_meas = math.sqrt(sum(float(v) ** 2 for v in velocity))
                allowed_speed = base_speed
                if math.isfinite(speed_meas) and speed_meas > 0.0:
                    allowed_speed = max(
                        base_speed,
                        min(speed_meas * self.config.gps_speed_margin,
                            base_speed * 2.0))
                allowed = max(
                    self.config.gps_jump_tolerance,
                    allowed_speed * min(dt, 1.0))
                if self._gps_jump_distance > allowed:
                    self._gps_jump_rejected = True
                    # 只有真实数据断流后的首帧才允许在新位置重新锚定
                    reacquisition_jump = (
                        self._gps_last_sample_stamp is None or
                        now - self._gps_last_sample_stamp > self.config.gps_timeout)
        step_speed = 0.0
        if (prev_gps is not None and prev_gps.stamp is not None and
                finite_position and
                all(math.isfinite(v) for v in prev_gps.position)):
            dt_prev = now - prev_gps.stamp
            if dt_prev > 1e-6:
                step_speed = math.dist(position, prev_gps.position) / dt_prev
        self._gps = _GpsState(stamp=now, position=position,
                              velocity=tuple(velocity), fix_status=fix_status)
        if fix_status >= 0 and finite_position:
            self._gps_last_sample_stamp = now
            if not self._gps_jump_rejected or reacquisition_jump:
                # 连续异常样本不更新可信参考，不能靠重复发布把自己变成参考
                self._gps_reanchored = self._gps_jump_rejected and reacquisition_jump
                self._gps_reference_position = position
                self._gps_reference_stamp = now
                self._reset_gps_reacquire_candidate()
        elif not finite_position:
            self._gps_reference_position = None
            self._gps_reference_stamp = None
            self._gps_last_sample_stamp = None
        if satellites is not None or hdop is not None or snr is not None:
            self._gps_metrics = {
                "satellites": satellites,
                "hdop": hdop,
                "snr": snr,
            }
            self._gps_quality_stamp = now
        if self._gps_jump_rejected:
            self._confirm_stable_gps_reacquisition(
                now, position, velocity, fix_status, step_speed)

    def _reset_gps_reacquire_candidate(self):
        self._gps_reacquire_started = None
        self._gps_reacquire_center = None
        self._gps_reacquire_samples = 0
        self._gps_reacquire_last_stamp = None

    def _confirm_stable_gps_reacquisition(self, now, position, velocity, fix_status,
                                          step_speed=0.0):
        """连续高质量且位置步长合理的新轨迹簇重捕获，兼容高速巡航飞行。

        不再要求 active_source == "HOLD"：SLAM 持续可用时 GPS 若长期处于跳变
        拒绝态同样需要重捕获，否则 GPS 会永久失效。
        """
        reset_candidate = self._reset_gps_reacquire_candidate

        raw_quality = self.gps_eval.evaluate(
            now, self._gps.stamp, fix_status,
            self._effective_gps_metric("satellites", now),
            self._effective_gps_metric("hdop", now),
            self._effective_gps_metric("snr", now))
        speed = math.sqrt(sum(float(v) ** 2 for v in velocity))
        base_speed = self.config.gps_max_speed * self.config.gps_speed_margin
        # 速度上限自适应：只有实际位置步长与速度一致（真实运动）时才放宽，
        # 静止位置却上报高速度的异常样本仍被基础门限拒绝。
        speed_limit = base_speed
        if math.isfinite(step_speed) and step_speed > 0.0:
            speed_limit = max(
                base_speed,
                min(step_speed * self.config.gps_speed_margin, base_speed * 2.0))
        if (not math.isfinite(speed) or not raw_quality.valid or
                raw_quality.score < self.config.gps_excellent_threshold or
                speed > speed_limit):
            reset_candidate()
            return
        if self._gps_reacquire_started is None or self._gps_reacquire_center is None:
            self._gps_reacquire_started = now
            self._gps_reacquire_center = position
            self._gps_reacquire_samples = 1
            self._gps_reacquire_last_stamp = now
            return
        step = math.dist(position, self._gps_reacquire_center)
        dt = (max(0.0, now - self._gps_reacquire_last_stamp)
              if self._gps_reacquire_last_stamp is not None else 0.0)
        allowed_step = max(
            self.config.gps_reacquire_max_spread,
            speed_limit * min(dt, 1.0))
        if step > allowed_step:
            # 新位置簇发生跳变，重新开始确认，避免把随机跳点拼成轨迹
            self._gps_reacquire_started = now
            self._gps_reacquire_center = position
            self._gps_reacquire_samples = 1
            self._gps_reacquire_last_stamp = now
            return
        self._gps_reacquire_center = position
        self._gps_reacquire_last_stamp = now
        self._gps_reacquire_samples += 1
        if (now - self._gps_reacquire_started + 1e-9 <
                self.config.gps_reacquire_confirm_time or
                self._gps_reacquire_samples < 3):
            return
        self._gps_reference_position = position
        self._gps_reference_stamp = now
        self._gps_jump_rejected = False
        self._gps_reanchored = True
        reset_candidate()

    def update_gps_quality(self, now, satellites=None, hdop=None, snr=None):
        self._gps_metrics = {"satellites": satellites, "hdop": hdop, "snr": snr}
        self._gps_quality_stamp = now

    def update_slam_sample(self, now, position, orientation=(0.0, 0.0, 0.0, 1.0),
                           velocity=(0.0, 0.0, 0.0),
                           features=None, tracking_success_rate=None,
                           relocalization_state=None):
        pose = PoseSample(stamp=now, position=tuple(position),
                          orientation=quat_normalize(orientation),
                          velocity=tuple(velocity))
        self._slam_sample_seen = True
        prev = self._slam
        self._slam = _SlamState(
            stamp=now,
            pose=pose,
            features=prev.features if prev is not None else 0,
            tracking_success_rate=prev.tracking_success_rate if prev is not None else 0.0,
            relocalization_state=prev.relocalization_state if prev is not None else "lost",
        )
        if features is not None or tracking_success_rate is not None or relocalization_state is not None:
            self._slam_metrics = {
                "features_matched": int(features or 0),
                "tracking_success_rate": float(tracking_success_rate or 0.0),
                "relocalization_state": relocalization_state or "lost",
                "degenerate": False,
                "holding": False,
                "effective_features": int(features or 0),
                "verdict": "",
                "mean_residual": 0.0,
                "novel_frac": None,
                "zmax_drift": None,
            }
            self._slam_quality_stamp = now
            self._slam.features = self._slam_metrics["features_matched"]
            self._slam.tracking_success_rate = self._slam_metrics["tracking_success_rate"]
            self._slam.relocalization_state = self._slam_metrics["relocalization_state"]

    def update_slam_quality(self, now, features_matched, tracking_success_rate,
                            relocalization_state, degenerate=False, holding=False,
                            effective_features=None, verdict="", mean_residual=0.0,
                            novel_frac=None, zmax_drift=None):
        fm = int(features_matched or 0)
        eff = int(effective_features if effective_features is not None else fm)

        def _opt_float(v):
            if v is None:
                return None
            try:
                f = float(v)
            except (TypeError, ValueError):
                return None
            return f if math.isfinite(f) else None

        self._slam_metrics = {
            "features_matched": fm,
            "tracking_success_rate": float(tracking_success_rate or 0.0),
            "relocalization_state": relocalization_state or "lost",
            "degenerate": bool(degenerate),
            "holding": bool(holding),
            "effective_features": eff,
            "verdict": str(verdict or ""),
            "mean_residual": float(mean_residual or 0.0),
            "novel_frac": _opt_float(novel_frac),
            "zmax_drift": _opt_float(zmax_drift),
        }
        self._slam_quality_stamp = now
        self._slam_sample_seen = True
        if self._slam is not None:
            self._slam.features = self._slam_metrics["features_matched"]
            self._slam.tracking_success_rate = self._slam_metrics["tracking_success_rate"]
            self._slam.relocalization_state = self._slam_metrics["relocalization_state"]

    # ---- main step -------------------------------------------------------
    def _evaluate(self, now):
        cfg = self.config
        gps_q = self.gps_eval.evaluate(
            now,
            self._gps.stamp if self._gps is not None else None,
            self._gps.fix_status if self._gps is not None else None,
            self._effective_gps_metric("satellites", now),
            self._effective_gps_metric("hdop", now),
            self._effective_gps_metric("snr", now),
        )
        if self._gps_jump_rejected:
            gps_q = replace(
                gps_q, valid=False, score=0.0, level="LOST",
                reason=f"position_jump_{self._gps_jump_distance:.2f}m",
                components={**gps_q.components, "position_continuity": 0.0})
        if self._slam is not None:
            q_fresh = (self._slam_quality_stamp is not None and
                       now - self._slam_quality_stamp <= cfg.slam_timeout)
            if q_fresh:
                m = self._slam_metrics
                features = m.get("features_matched", 0)
                tsr = m.get("tracking_success_rate", 0.0)
                state = m.get("relocalization_state", "lost")
                degenerate = bool(m.get("degenerate", False))
                holding = bool(m.get("holding", False))
                eff = m.get("effective_features", features)
                verdict = str(m.get("verdict", "") or "")
                mean_residual = float(m.get("mean_residual", 0.0) or 0.0)
                novel_frac = m.get("novel_frac")
                zmax_drift = m.get("zmax_drift")
            else:
                features, tsr, state = 0, 0.0, "lost"
                degenerate = holding = False
                eff = 0
                verdict = ""
                mean_residual = None
                novel_frac = zmax_drift = None
            slam_q = self.slam_eval.evaluate(
                now, self._slam.stamp, features, tsr, state,
                degenerate=degenerate, holding=holding,
                effective_features=eff,
                verdict=verdict, mean_residual=mean_residual,
                novel_frac=novel_frac, zmax_drift=zmax_drift)
        else:
            slam_q = self.slam_eval.evaluate(now, None, 0, 0.0, "lost")
        return gps_q, slam_q

    def _effective_gps_metric(self, key, now):
        cfg = self.config
        if self._gps_quality_stamp is None:
            return None
        if now - self._gps_quality_stamp > cfg.gps_timeout:
            return None
        return self._gps_metrics.get(key)

    def _gps_usable(self, q: GPSQuality):
        return (self._gps is not None and q.valid and
                q.score >= self.config.gps_min_usable_score)

    def _slam_usable(self, q: SLAMQuality):
        return (self._slam is not None and q.valid and
                q.score >= self.config.slam_min_usable_score)

    def request_reanchor(self, reason: str = "external_reanchor"):
        """请求下一帧执行离散重锚定（重置后端并递增 PX4 reset 序号）。"""
        self._force_reanchor = True
        self._force_reanchor_reason = str(reason)

    def _update_consistency_gate(self, now, gps_q, slam_q, gps_usable,
                                 raw_slam_usable):
        """跨源一致性门控。

        GPS 可靠且与 SLAM 对齐后位置偏差持续超过阈值时，暂时抑制漂移的 SLAM，
        避免加权融合把明显错误的位置混入输出。SLAM 偏差恢复（或 GPS 不再
        可靠/丢失，需要 SLAM 独立定位）后自动释放。
        """
        cfg = self.config
        self._consistency_residual = None
        if not cfg.consistency_enabled:
            self._slam_consistency_gated = False
            self._consistency_reason = "disabled"
            return raw_slam_usable, False

        gps_confident = (gps_usable and self._gps is not None and
                         gps_q.score >= cfg.consistency_min_gps_score)
        slam_fresh_usable = (
            raw_slam_usable and self._slam is not None and
            now - self._slam.stamp <= cfg.slam_timeout)

        if gps_confident and slam_fresh_usable:
            residual = math.dist(self._gps.position, self._slam.pose.position)
            self._consistency_residual = residual
            if self._slam_consistency_gated:
                if residual < cfg.consistency_release_residual:
                    self._slam_consistency_gated = False
                    self._consistency_reason = "released"
                else:
                    self._consistency_reason = "slam_offset_exceeds_limit"
            elif residual > cfg.consistency_max_residual:
                self._slam_consistency_gated = True
                self._consistency_reason = "slam_offset_exceeds_limit"
            else:
                self._consistency_reason = "consistent"
        elif not raw_slam_usable:
            self._consistency_reason = "slam_unusable"
        elif not gps_confident:
            self._consistency_reason = (
                "gps_not_confident_hold_gate" if self._slam_consistency_gated
                else "gps_not_confident")
        else:
            self._consistency_reason = "insufficient_data"

        gate_active = bool(
            self._slam_consistency_gated and gps_confident and raw_slam_usable)
        slam_usable = raw_slam_usable and not gate_active
        return slam_usable, gate_active

    def _slam_ready_to_track(self, q: SLAMQuality, slam_usable: bool):
        # verdict/残差明确异常时即使 tracking 分数高也不允许切换/混合
        verdict = str(self._slam_metrics.get("verdict", "")).upper()
        if verdict in ("REJECT", "ESTIMATOR_FAULT", "NO_POINTS", "LARGE"):
            return False
        if q.reason in ("large_registration_residual", "no_points",
                        "map_ghost_points", "map_z_drift"):
            return False
        residual = float(self._slam_metrics.get("mean_residual", 0.0) or 0.0)
        if residual > self.config.slam_residual_max:
            return False
        return (slam_usable and q.valid and q.level == "TRACKING" and
                q.score >= self.config.slam_reliable_threshold and
                not self._slam_metrics.get("degenerate", False) and
                not self._slam_metrics.get("holding", False))

    def _decide(self, active, gps_q, slam_q, gps_usable, slam_usable):
        cfg = self.config
        proposed = active
        immediate = False
        reason = "keep_" + active.lower()
        slam_ready = self._slam_ready_to_track(slam_q, slam_usable)

        if active == "NONE":
            if slam_ready:
                proposed, immediate, reason = "SLAM", True, "initial_slam_reliable"
            elif gps_usable and gps_q.score >= cfg.gps_excellent_threshold:
                proposed, immediate, reason = "GPS", True, "initial_gps_quality_excellent"
            elif gps_usable:
                proposed, immediate, reason = "GPS", True, "initial_gps_only_usable"
            elif slam_usable:
                proposed, immediate, reason = "SLAM", True, "initial_slam_only_usable"
            else:
                proposed, immediate, reason = "HOLD", True, "initial_no_valid_source"
        elif active == "GPS":
            if slam_ready:
                proposed, immediate, reason = (
                    "SLAM", False, "slam_reliable_recover_to_slam")
            elif not gps_usable:
                if slam_usable:
                    proposed, immediate, reason = (
                        "SLAM", True, "gps_unavailable_switch_to_slam")
                else:
                    proposed, immediate, reason = (
                        "HOLD", True, "gps_unavailable_and_slam_unavailable_hold")
            elif gps_q.score < cfg.gps_degrade_threshold:
                proposed, reason = "GPS", "gps_degraded_slam_unreliable_keep_gps"
            else:
                proposed, reason = "GPS", "gps_quality_sufficient"
        elif active == "SLAM":
            if slam_ready:
                proposed, reason = "SLAM", "slam_primary_reliable"
            elif not slam_usable:
                if gps_usable:
                    proposed, immediate, reason = (
                        "GPS", True, "slam_unavailable_switch_to_gps")
                else:
                    proposed, immediate, reason = (
                        "HOLD", True, "slam_unavailable_and_gps_unavailable_hold")
            elif gps_usable:
                if (cfg.fusion_mode == "weighted" and
                        slam_q.reason in ("map_ghost_points", "map_z_drift")):
                    # weighted 模式下重影/高度漂移已通过降低 SLAM 权重渐进处理，
                    # 不硬切主源，避免 SLAM/GPS 反复抖动
                    proposed, reason = (
                        "SLAM", "slam_ghost_degraded_weighted_keep_primary")
                else:
                    proposed, immediate, reason = (
                        "GPS", False, "slam_below_reliable_threshold_switch_to_gps")
            else:
                proposed, reason = "SLAM", "slam_primary_gps_unavailable"
        elif active == "HOLD":
            if slam_ready:
                proposed, immediate, reason = "SLAM", False, "recover_slam_reliable"
            elif gps_usable and gps_q.score >= cfg.gps_excellent_threshold:
                proposed, immediate, reason = "GPS", True, "recover_gps_excellent"
            elif gps_usable:
                proposed, immediate, reason = "GPS", True, "recover_gps_usable"
            elif slam_usable:
                proposed, immediate, reason = "SLAM", False, "recover_slam_usable"
            else:
                proposed, reason = "HOLD", "both_sources_unavailable_hold"

        return proposed, immediate, reason

    def _decide_mapping(self, active, gps_q, slam_q, gps_usable, slam_usable):
        """Conservative SLAM-first rules for mapping mode.

        Differences from normal flight mode:
          - GPS never preempts a healthy SLAM; only SLAM loss can trigger GPS fallback.
          - SLAM -> GPS requires a longer confirmation and good GPS quality.
          - Degraded SLAM stops map writes before the output source is switched.
        """
        cfg = self.config
        slam_primary_ok = (slam_usable and slam_q.level != "LOST" and
                           slam_q.score >= cfg.mapping_slam_lost_threshold)
        slam_reliable = (slam_usable and slam_q.level == "TRACKING" and
                         slam_q.score >= cfg.slam_reliable_threshold)
        gps_fallback_ok = gps_usable and gps_q.score >= cfg.mapping_gps_min_score

        if active == "NONE":
            if slam_usable:
                return "SLAM", True, "mapping_initial_slam_primary"
            if gps_fallback_ok:
                return "GPS", True, "mapping_initial_gps_no_slam"
            return "HOLD", True, "mapping_initial_waiting_for_slam"

        if active == "SLAM":
            if slam_primary_ok:
                if slam_q.score >= cfg.mapping_slam_write_threshold:
                    return "SLAM", False, "mapping_slam_primary"
                return "SLAM", False, "mapping_slam_degraded_keep_primary"
            if gps_fallback_ok:
                return "GPS", False, "mapping_slam_lost_confirm_gps_fallback"
            return "HOLD", True, "mapping_slam_lost_gps_insufficient_hold"

        if active == "GPS":
            if slam_reliable:
                return "SLAM", False, "mapping_prefer_slam_reliable"
            if slam_usable:
                return "GPS", False, "mapping_wait_slam_reliable"
            return "GPS", False, "mapping_gps_primary_slam_unavailable"

        if active == "HOLD":
            if slam_reliable:
                return "SLAM", True, "mapping_recover_slam_reliable"
            if gps_fallback_ok:
                return "GPS", False, "mapping_recover_gps_fallback"
            return "HOLD", False, "mapping_both_sources_unavailable_hold"

        return active, False, "mapping_keep_" + active.lower()

    def update(self, now) -> FusionOutput:
        cfg = self.config
        dt = 0.0 if self._last_update_time is None else max(0.0, now - self._last_update_time)
        dt = min(dt, 0.5)
        self._last_update_time = now

        gps_q, slam_q = self._evaluate(now)
        gps_usable = self._gps_usable(gps_q)
        raw_slam_usable = self._slam_usable(slam_q)
        slam_usable, gate_active = self._update_consistency_gate(
            now, gps_q, slam_q, gps_usable, raw_slam_usable)

        # 姿态来源优先级：健康且未被门控的 SLAM 姿态 > 独立姿态(PX4) > 上次有效姿态。
        # 门控/不可用 SLAM 的姿态绝不允许进入输出（历史 yaw 跳变/冻结根因）。
        independ_ok = (
            self._independent_attitude is not None and
            self._independent_attitude_stamp is not None and
            now - self._independent_attitude_stamp <= cfg.attitude_timeout)
        slam_verdict = str(self._slam_metrics.get("verdict", "")).upper()
        attitude_divergence = None
        if (independ_ok and self._slam is not None and
                self._slam.pose.orientation_valid and
                now - self._slam.stamp <= cfg.slam_timeout):
            attitude_divergence = quat_angle(
                self._slam.pose.orientation, self._independent_attitude)
        attitude_diverged = bool(
            attitude_divergence is not None and
            attitude_divergence > cfg.attitude_divergence_max)
        slam_attitude_trusted = bool(
            self._slam is not None and
            self._slam.pose.orientation_valid and
            now - self._slam.stamp <= cfg.slam_timeout and
            slam_usable and not gate_active and
            slam_q.valid and slam_q.level == "TRACKING" and
            not self._slam_metrics.get("degenerate", False) and
            not self._slam_metrics.get("holding", False) and
            not attitude_diverged and
            slam_verdict not in ("REJECT", "ESTIMATOR_FAULT", "NO_POINTS", "LARGE"))
        if slam_attitude_trusted:
            orientation = quat_normalize(self._slam.pose.orientation)
            attitude_source = "slam"
            orientation_valid = True
        elif independ_ok:
            orientation = self._independent_attitude
            attitude_source = "independent"
            orientation_valid = True
        elif self._has_orientation:
            orientation = self._last_orientation
            attitude_source = "last"
            orientation_valid = True
        else:
            orientation = (0.0, 0.0, 0.0, 1.0)
            attitude_source = "identity"
            orientation_valid = False
        self._last_attitude_source = attitude_source

        active = self.active_source
        if cfg.mapping_mode:
            proposed, immediate, reason = self._decide_mapping(
                active, gps_q, slam_q, gps_usable, slam_usable)
        else:
            proposed, immediate, reason = self._decide(
                active, gps_q, slam_q, gps_usable, slam_usable)

        required_confirm = cfg.confirm_time
        if cfg.mapping_mode:
            if proposed == "GPS" and active in ("SLAM", "HOLD"):
                required_confirm = cfg.mapping_switch_confirm_time
            elif proposed == "SLAM" and active in ("GPS", "HOLD"):
                required_confirm = cfg.mapping_recovery_confirm_time
        elif proposed == "SLAM" and active in ("GPS", "HOLD"):
            required_confirm = cfg.slam_recovery_confirm_time
        elif proposed == "GPS" and active == "SLAM":
            required_confirm = cfg.slam_degrade_confirm_time

        new_active = active
        switching = False
        if proposed != active:
            if immediate or required_confirm <= 0.0:
                new_active = proposed
                self.pending_source = None
                self.pending_time = 0.0
                switching = active not in ("NONE", "HOLD") or proposed not in ("NONE", "HOLD")
            else:
                if self.pending_source == proposed:
                    self.pending_time += dt
                else:
                    self.pending_source = proposed
                    self.pending_time = 0.0
                    self._pending_confirm_time = required_confirm
                if self.pending_time >= required_confirm:
                    new_active = proposed
                    self.pending_source = None
                    self.pending_time = 0.0
                    switching = True
                else:
                    reason = "confirming_switch_to_%s:%s" % (
                        proposed.lower(), reason)
        else:
            self.pending_source = None
            self.pending_time = 0.0
            self._pending_confirm_time = required_confirm
        if new_active != active:
            self.last_switch = {
                "stamp": now,
                "from": active,
                "to": new_active,
                "reason": reason,
                "smooth_transition": (active in ("GPS", "SLAM") and
                                      new_active in ("GPS", "SLAM") and
                                      cfg.fusion_mode != "weighted"),
            }
        self.active_source = new_active

        # Build target samples
        gps_pose = None
        if self._gps is not None:
            gps_pose = PoseSample(
                stamp=self._gps.stamp,
                position=self._gps.position,
                orientation=orientation,
                velocity=self._gps.velocity,
                orientation_valid=orientation_valid,
            )
        slam_pose = None
        if self._slam is not None:
            if slam_attitude_trusted:
                slam_pose = self._slam.pose
            else:
                # SLAM 位置仍可用但姿态不可信时，用统一姿态替换，避免坏姿态泄漏
                sample = self._slam.pose
                slam_pose = PoseSample(
                    stamp=sample.stamp,
                    position=sample.position,
                    orientation=orientation,
                    velocity=sample.velocity,
                    orientation_valid=orientation_valid,
                )

        gps_target = gps_pose if gps_usable else None
        slam_target = slam_pose if slam_usable else None
        gps_weight = gps_q.score if gps_usable else 0.0
        slam_weight = slam_q.score if slam_usable else 0.0

        if self._force_reanchor:
            # SLAM/ENU 坐标系切换等外部事件：清后端历史并通知 PX4 重置。
            self._force_reanchor = False
            self.backend.reset()
            self._position_reset_seq += 1
        if self._gps_reanchored:
            # 离散重锚定不是平滑切换：清后端历史并递增序号，PX4 桥接据此通知 EKF 重置。
            self.backend.reset()
            self._gps_reanchored = False
            self._position_reset_seq += 1

        out = self.backend.update(
            dt=dt,
            active_source=new_active,
            gps_target=gps_target,
            slam_target=slam_target,
            gps_weight=gps_weight,
            slam_weight=slam_weight,
        )
        out.switching = switching
        if (not out.valid or
                not all(math.isfinite(v) for v in out.position)):
            # 重锚定/后端 reset 后瞬时无源时保持上次有效位姿，绝不输出零位姿
            if self._last_output is not None:
                last = self._last_output
                out = FusionOutput(
                    position=last.position,
                    orientation=last.orientation,
                    velocity=(0.0, 0.0, 0.0),
                    source="HOLD",
                    weights={"gps": 0.0, "slam": 0.0},
                    transition_active=False,
                    transition_progress=1.0,
                    reason="hold_last_valid",
                    switching=switching,
                    valid=True,
                )
        if out.valid:
            self._last_orientation = out.orientation
            self._has_orientation = True
            self._last_output = out

        # If the backend had to hold (e.g. missing pose), reflect that in selection.
        if out.source == "HOLD":
            self.active_source = "HOLD"
        elif out.source in ("GPS", "SLAM") or (out.source == "FUSED" and new_active == "HOLD"):
            self.active_source = new_active

        # Mapping-mode map-write gate: suspend (not abort) on SLAM -> GPS fallback,
        # and resume automatically once SLAM is primary and reliable again.
        if cfg.mapping_mode:
            if self.active_source == "SLAM":
                self._mapping_slam_started = True
                if self.mapping_suspended:
                    self.mapping_suspended = False
                    self.mapping_suspend_reason = ""
            elif (self._mapping_slam_started and
                  self.active_source == "GPS" and
                  not self.mapping_suspended):
                self.mapping_suspended = True
                self.mapping_suspend_reason = reason
            if not self._slam_sample_seen:
                # SLAM 尚未产出数据（启动时序）：保持写图门控打开，避免 FAST_LIO
                # 在初始化地图/发布质量前就被门控卡住
                self.scan_usable = True
            else:
                verdict = str(self._slam_metrics.get("verdict", "")).upper()
                residual = float(self._slam_metrics.get("mean_residual", 0.0) or 0.0)
                self.scan_usable = bool(
                    self.active_source == "SLAM" and
                    not self.mapping_suspended and
                    slam_usable and slam_q.valid and
                    slam_q.level != "LOST" and
                    not self._slam_metrics.get("degenerate", False) and
                    not self._slam_metrics.get("holding", False) and
                    verdict not in ("REJECT", "ESTIMATOR_FAULT", "NO_POINTS", "LARGE") and
                    residual <= cfg.slam_residual_max and
                    slam_q.score >= cfg.mapping_slam_write_threshold)
        else:
            # 普通飞行（非建图模式）同样需要阻止 FAST-LIO 在门控/降级/重影期间
            # 继续把错误配准的点云写入地图，否则地图会被叠层污染且难以自愈。
            if not self._slam_sample_seen:
                self.scan_usable = True
            else:
                verdict = str(self._slam_metrics.get("verdict", "")).upper()
                residual = float(self._slam_metrics.get("mean_residual", 0.0) or 0.0)
                novel = self._slam_metrics.get("novel_frac")
                zdrift = self._slam_metrics.get("zmax_drift")
                ghost_bad = (
                    (novel is not None and float(novel) > cfg.slam_novel_max) or
                    (zdrift is not None and float(zdrift) > cfg.slam_zdrift_max))
                self.scan_usable = bool(
                    slam_usable and not gate_active and
                    slam_q.valid and slam_q.level == "TRACKING" and
                    not self._slam_metrics.get("degenerate", False) and
                    not self._slam_metrics.get("holding", False) and
                    verdict not in ("REJECT", "ESTIMATOR_FAULT", "NO_POINTS", "LARGE") and
                    residual <= cfg.slam_residual_max and
                    not ghost_bad and
                    slam_q.score >= cfg.mapping_slam_write_threshold)

        effective_reason = reason
        if out.transition_active:
            effective_reason = effective_reason + "|smooth_transition"
        out.reason = effective_reason

        self.last_status = {
            "stamp": now,
            "source": out.source,
            "selected_source": self.active_source,
            "fusion_mode": cfg.fusion_mode,
            "reason": effective_reason,
            "switching": switching,
            "last_switch": self.last_switch,
            "hold": out.source == "HOLD",
            "position_reset_seq": self._position_reset_seq,
            "gps": {
                "score": round(gps_q.score, 4),
                "level": gps_q.level,
                "valid": gps_q.valid,
                "usable": gps_usable,
                "satellites": gps_q.satellites,
                "hdop": round(gps_q.hdop, 3),
                "snr": round(gps_q.snr, 2),
                "age": round(gps_q.age, 3) if math.isfinite(gps_q.age) else None,
                "reason": gps_q.reason,
                "components": {k: round(v, 3) for k, v in gps_q.components.items()},
            },
            "slam": {
                "score": round(slam_q.score, 4),
                "level": slam_q.level,
                "valid": slam_q.valid,
                "usable": slam_usable,
                "raw_usable": raw_slam_usable,
                "position_gated": gate_active,
                "features_matched": slam_q.features_matched,
                "tracking_success_rate": round(slam_q.tracking_success_rate, 3),
                "relocalization_state": slam_q.relocalization_state,
                "verdict": self._slam_metrics.get("verdict", ""),
                "mean_residual": round(
                    float(self._slam_metrics.get("mean_residual", 0.0) or 0.0), 3),
                "novel_frac": (round(float(self._slam_metrics["novel_frac"]), 4)
                               if self._slam_metrics.get("novel_frac") is not None else None),
                "zmax_drift": (round(float(self._slam_metrics["zmax_drift"]), 3)
                               if self._slam_metrics.get("zmax_drift") is not None else None),
                "attitude_trusted": bool(slam_attitude_trusted),
                "age": round(slam_q.age, 3) if math.isfinite(slam_q.age) else None,
                "reason": slam_q.reason,
                "components": {k: round(v, 3) for k, v in slam_q.components.items()},
            },
            "weights": {
                "gps": round(out.weights.get("gps", 0.0), 4),
                "slam": round(out.weights.get("slam", 0.0), 4),
            },
            "consistency": {
                "enabled": bool(cfg.consistency_enabled),
                "residual": (round(self._consistency_residual, 3)
                             if self._consistency_residual is not None else None),
                "gated": bool(self._slam_consistency_gated),
                "gate_active": bool(gate_active),
                "reason": self._consistency_reason,
                "max_residual": cfg.consistency_max_residual,
                "release_residual": cfg.consistency_release_residual,
            },
            "transition": {
                "active": out.transition_active,
                "progress": round(out.transition_progress, 4),
            },
            "pending_switch": {
                "target": self.pending_source,
                "elapsed": round(self.pending_time, 3),
                "confirm_time": self._pending_confirm_time,
            },
            "attitude": {
                "source": attitude_source,
                "slam_trusted": bool(slam_attitude_trusted),
                "independent_valid": bool(independ_ok),
                "divergence_deg": (round(math.degrees(attitude_divergence), 2)
                                   if attitude_divergence is not None else None),
                "diverged": bool(attitude_diverged),
            },
            "mapping": {
                "mode": cfg.mapping_mode,
                "scan_usable": self.scan_usable,
                "suspended": self.mapping_suspended,
                "suspend_reason": self.mapping_suspend_reason,
            },
            "output": {
                "position": [round(v, 4) for v in out.position],
                "orientation": [round(v, 5) for v in out.orientation],
                "velocity": [round(v, 4) for v in out.velocity],
            },
        }
        return out
