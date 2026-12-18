"""Adaptive GPS/SLAM source selection, smooth switching and extensible fusion backend.

Pure Python core (no ROS imports) so scenarios can be unit-tested directly.
"""
import math
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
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


def smoothstep(t: float) -> float:
    t = _clamp01(t)
    return t * t * (3.0 - 2.0 * t)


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
    slam_recovery_confirm_time: float = 0.5
    transition_duration: float = 1.0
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
    mapping_recovery_confirm_time: float = 0.5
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
        )
        if backend is not None:
            self.backend = backend
        elif cfg.fusion_mode == "weighted":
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
        }
        self._slam_quality_stamp: Optional[float] = None
        self._gps: Optional[_GpsState] = None
        self._slam: Optional[_SlamState] = None
        self._last_orientation: Quat = (0.0, 0.0, 0.0, 1.0)
        self._has_orientation = False
        self._last_output: Optional[FusionOutput] = None
        self.last_status: Dict = {}

    # ---- input ingestion -------------------------------------------------
    def update_gps_fix(self, now, position, velocity=(0.0, 0.0, 0.0),
                       fix_status=0, satellites=None, hdop=None, snr=None):
        self._gps = _GpsState(stamp=now, position=tuple(position),
                              velocity=tuple(velocity), fix_status=int(fix_status))
        if satellites is not None or hdop is not None or snr is not None:
            self._gps_metrics = {
                "satellites": satellites,
                "hdop": hdop,
                "snr": snr,
            }
            self._gps_quality_stamp = now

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
            }
            self._slam_quality_stamp = now
            self._slam.features = self._slam_metrics["features_matched"]
            self._slam.tracking_success_rate = self._slam_metrics["tracking_success_rate"]
            self._slam.relocalization_state = self._slam_metrics["relocalization_state"]

    def update_slam_quality(self, now, features_matched, tracking_success_rate,
                            relocalization_state, degenerate=False, holding=False,
                            effective_features=None, verdict="", mean_residual=0.0):
        fm = int(features_matched or 0)
        eff = int(effective_features if effective_features is not None else fm)
        self._slam_metrics = {
            "features_matched": fm,
            "tracking_success_rate": float(tracking_success_rate or 0.0),
            "relocalization_state": relocalization_state or "lost",
            "degenerate": bool(degenerate),
            "holding": bool(holding),
            "effective_features": eff,
            "verdict": str(verdict or ""),
            "mean_residual": float(mean_residual or 0.0),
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
            else:
                features, tsr, state = 0, 0.0, "lost"
                degenerate = holding = False
                eff = 0
            slam_q = self.slam_eval.evaluate(
                now, self._slam.stamp, features, tsr, state,
                degenerate=degenerate, holding=holding,
                effective_features=eff)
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

    def _slam_ready_to_track(self, q: SLAMQuality, slam_usable: bool):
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
                proposed, immediate, reason = (
                    "GPS", False, "slam_below_reliable_threshold_switch_to_gps")
            else:
                proposed, reason = "SLAM", "slam_primary_gps_unavailable"
        elif active == "HOLD":
            if slam_ready:
                proposed, immediate, reason = "SLAM", True, "recover_slam_reliable"
            elif gps_usable and gps_q.score >= cfg.gps_excellent_threshold:
                proposed, immediate, reason = "GPS", True, "recover_gps_excellent"
            elif gps_usable:
                proposed, immediate, reason = "GPS", True, "recover_gps_usable"
            elif slam_usable:
                proposed, immediate, reason = "SLAM", True, "recover_slam_usable"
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
        slam_usable = self._slam_usable(slam_q)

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
        elif proposed == "SLAM" and active == "GPS":
            required_confirm = cfg.slam_recovery_confirm_time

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
            slam_ori_ok = (self._slam is not None and
                           now - self._slam.stamp <= cfg.slam_timeout and
                           slam_q.valid and slam_q.level == "TRACKING" and
                           not self._slam_metrics.get("degenerate", False) and
                           not self._slam_metrics.get("holding", False))
            if slam_ori_ok:
                ori = self._slam.pose.orientation
                ori_valid = True
            elif self._has_orientation:
                ori = self._last_orientation
                ori_valid = True
            else:
                ori = (0.0, 0.0, 0.0, 1.0)
                ori_valid = False
            gps_pose = PoseSample(
                stamp=self._gps.stamp,
                position=self._gps.position,
                orientation=ori,
                velocity=self._gps.velocity,
                orientation_valid=ori_valid,
            )
        slam_pose = self._slam.pose if self._slam is not None else None

        gps_target = gps_pose if gps_usable else None
        slam_target = slam_pose if slam_usable else None
        gps_weight = gps_q.score if gps_usable else 0.0
        slam_weight = slam_q.score if slam_usable else 0.0

        out = self.backend.update(
            dt=dt,
            active_source=new_active,
            gps_target=gps_target,
            slam_target=slam_target,
            gps_weight=gps_weight,
            slam_weight=slam_weight,
        )
        out.switching = switching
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
                self.scan_usable = bool(
                    self.active_source == "SLAM" and
                    not self.mapping_suspended and
                    slam_usable and slam_q.level != "LOST" and
                    not self._slam_metrics.get("degenerate", False) and
                    slam_q.score >= cfg.mapping_slam_write_threshold)
        else:
            self.scan_usable = True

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
                "features_matched": slam_q.features_matched,
                "tracking_success_rate": round(slam_q.tracking_success_rate, 3),
                "relocalization_state": slam_q.relocalization_state,
                "age": round(slam_q.age, 3) if math.isfinite(slam_q.age) else None,
                "reason": slam_q.reason,
                "components": {k: round(v, 3) for k, v in slam_q.components.items()},
            },
            "weights": {
                "gps": round(out.weights.get("gps", 0.0), 4),
                "slam": round(out.weights.get("slam", 0.0), 4),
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
