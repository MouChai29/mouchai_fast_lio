"""GPS / SLAM localization source quality evaluation (pure Python)."""
import math
from dataclasses import dataclass, field
from typing import Dict

GPS_LEVELS = ("LOST", "POOR", "FAIR", "GOOD", "EXCELLENT")
SLAM_LEVELS = ("LOST", "RELOCALIZING", "TRACKING")


@dataclass
class GPSQuality:
    score: float = 0.0
    level: str = "LOST"
    valid: bool = False
    satellites: int = 0
    hdop: float = 99.0
    snr: float = 0.0
    age: float = float("inf")
    reason: str = "no_data"
    components: Dict[str, float] = field(default_factory=dict)


@dataclass
class SLAMQuality:
    score: float = 0.0
    level: str = "LOST"
    valid: bool = False
    features_matched: int = 0
    tracking_success_rate: float = 0.0
    relocalization_state: str = "lost"
    age: float = float("inf")
    reason: str = "no_data"
    components: Dict[str, float] = field(default_factory=dict)


def _clamp01(v):
    return max(0.0, min(1.0, float(v)))


def _score_satellites(sats):
    if sats >= 12:
        return 1.0
    if sats >= 9:
        return 0.85
    if sats >= 7:
        return 0.7
    if sats >= 5:
        return 0.45
    if sats >= 4:
        return 0.25
    return 0.1


def _score_hdop(hdop):
    if hdop <= 1.0:
        return 1.0
    if hdop <= 1.5:
        return 0.85
    if hdop <= 2.0:
        return 0.7
    if hdop <= 3.0:
        return 0.5
    if hdop <= 5.0:
        return 0.25
    return 0.05


def _score_snr(snr):
    if snr >= 40.0:
        return 1.0
    if snr >= 35.0:
        return 0.85
    if snr >= 30.0:
        return 0.7
    if snr >= 25.0:
        return 0.5
    if snr >= 20.0:
        return 0.3
    if snr >= 15.0:
        return 0.1
    return 0.0


class GPSQualityEvaluator:
    """Judges GPS quality from satellites / HDOP / SNR and fix freshness."""

    W_SATS = 0.40
    W_HDOP = 0.35
    W_SNR = 0.25

    def __init__(self, timeout=2.0, excellent=0.80, good=0.60, fair=0.40, poor=0.20):
        self.timeout = float(timeout)
        self.th_excellent = float(excellent)
        self.th_good = float(good)
        self.th_fair = float(fair)
        self.th_poor = float(poor)

    def evaluate(self, now, sample_stamp, fix_status, satellites, hdop, snr):
        sats = int(satellites) if satellites is not None else 0
        hdop_v = float(hdop) if hdop is not None else 99.0
        snr_v = float(snr) if snr is not None else 0.0
        if sample_stamp is None:
            return GPSQuality(satellites=sats, hdop=hdop_v, snr=snr_v, reason="no_data")
        age = max(0.0, now - sample_stamp)
        if age > self.timeout:
            return GPSQuality(
                satellites=sats, hdop=hdop_v, snr=snr_v, age=age, reason="stale")
        if fix_status is not None and fix_status < 0:
            return GPSQuality(
                satellites=sats, hdop=hdop_v, snr=snr_v, age=age, reason="no_fix")

        components = {}
        weighted = 0.0
        used_w = 0.0
        if satellites is not None:
            s = _score_satellites(sats)
            components["satellites"] = s
            weighted += self.W_SATS * s
            used_w += self.W_SATS
        # HDOP >= 90（如 99.0）是缺失占位值，视为 N/A 不计入加权
        hdop_available = hdop is not None and math.isfinite(hdop_v) and hdop_v < 90.0
        if hdop_available:
            s = _score_hdop(hdop_v)
            components["hdop"] = s
            weighted += self.W_HDOP * s
            used_w += self.W_HDOP
        if snr is not None:
            s = _score_snr(snr_v)
            components["snr"] = s
            weighted += self.W_SNR * s
            used_w += self.W_SNR

        if used_w <= 0.0:
            # No quality metrics published: stay conservative so GPS is not trusted as primary.
            score = 0.35
            reason = "metrics_unavailable"
        else:
            score = _clamp01(weighted / used_w)
            reason = "evaluated"

        if score >= self.th_excellent:
            level = "EXCELLENT"
        elif score >= self.th_good:
            level = "GOOD"
        elif score >= self.th_fair:
            level = "FAIR"
        elif score >= self.th_poor:
            level = "POOR"
        else:
            level = "LOST"
            reason = reason + "_low_score"

        return GPSQuality(
            score=score,
            level=level,
            valid=score >= self.th_poor,
            satellites=sats,
            hdop=hdop_v,
            snr=snr_v,
            age=age,
            reason=reason,
            components=components,
        )


def _score_features(n):
    if n >= 50:
        return 1.0
    if n >= 30:
        return 0.85
    if n >= 20:
        return 0.7
    if n >= 10:
        return 0.5
    if n >= 5:
        return 0.25
    return 0.1


def _score_state(state):
    state = (state or "lost").lower()
    if state == "tracking":
        return 1.0
    if state == "relocalizing":
        return 0.4
    return 0.0


class SLAMQualityEvaluator:
    """Judges SLAM validity from feature matches / tracking success / relocalization state."""

    W_FEATURES = 0.35
    W_TRACKING = 0.45
    W_STATE = 0.20

    def __init__(self, timeout=1.0, tracking_threshold=0.50,
                 residual_warn=0.8, residual_max=2.0,
                 novel_warn=0.20, novel_max=0.35,
                 zdrift_warn=6.0, zdrift_max=12.0):
        self.timeout = float(timeout)
        self.tracking_threshold = float(tracking_threshold)
        self.residual_warn = float(residual_warn)
        self.residual_max = float(residual_max)
        self.novel_warn = float(novel_warn)
        self.novel_max = float(novel_max)
        self.zdrift_warn = float(zdrift_warn)
        self.zdrift_max = float(zdrift_max)

    def evaluate(self, now, sample_stamp, features_matched,
                 tracking_success_rate, relocalization_state,
                 degenerate=False, holding=False, effective_features=None,
                 verdict="", mean_residual=None,
                 novel_frac=None, zmax_drift=None):
        state = (relocalization_state or "lost").lower()
        fm = int(features_matched or 0)
        if effective_features is not None:
            fm = int(effective_features or 0)
        tsr = _clamp01(tracking_success_rate or 0.0)
        degenerate = bool(degenerate)
        holding = bool(holding)
        if sample_stamp is None:
            return SLAMQuality(
                features_matched=fm,
                tracking_success_rate=tsr,
                relocalization_state=state,
                reason="no_data",
            )
        age = max(0.0, now - sample_stamp)
        if age > self.timeout:
            return SLAMQuality(
                features_matched=fm,
                tracking_success_rate=tsr,
                relocalization_state=state,
                age=age,
                reason="stale",
            )
        if state == "lost":
            return SLAMQuality(
                features_matched=fm,
                tracking_success_rate=tsr,
                relocalization_state=state,
                age=age,
                reason="relocalization_lost",
            )

        sf = _score_features(fm)
        st = tsr
        ss = _score_state(state)
        score = _clamp01(self.W_FEATURES * sf + self.W_TRACKING * st + self.W_STATE * ss)
        components = {"features": sf, "tracking": st, "state": ss}

        verdict_u = str(verdict or "").upper()
        residual = None
        if mean_residual is not None:
            try:
                residual = float(mean_residual)
            except (TypeError, ValueError):
                residual = None
            if residual is not None and (not math.isfinite(residual) or residual <= 0.0):
                residual = None

        if verdict_u == "NO_POINTS":
            return SLAMQuality(
                score=0.0,
                level="LOST",
                valid=False,
                features_matched=fm,
                tracking_success_rate=tsr,
                relocalization_state=state,
                age=age,
                reason="no_points",
                components=components,
            )
        if verdict_u in ("REJECT", "ESTIMATOR_FAULT"):
            score = min(score, 0.20)
            components["verdict"] = 0.0
            return SLAMQuality(
                score=score,
                level="RELOCALIZING",
                valid=False,
                features_matched=fm,
                tracking_success_rate=tsr,
                relocalization_state=state,
                age=age,
                reason="verdict_" + verdict_u.lower(),
                components=components,
            )

        if degenerate:
            # 几何退化：平移不可观，SLAM 位姿不可用于定位/写图，交由 GPS 接管
            score = min(score, 0.30)
            components["degenerate"] = 0.0
            return SLAMQuality(
                score=score,
                level="RELOCALIZING",
                valid=False,
                features_matched=fm,
                tracking_success_rate=tsr,
                relocalization_state=state,
                age=age,
                reason="degenerate_geometry",
                components=components,
            )
        if holding:
            # 保护窗内（断流恢复/零偏限幅/大修正/有效点不足）位姿可信度受限，禁止写图
            score = min(score, 0.50)
            components["holding"] = 0.0
        if verdict_u == "LARGE":
            # 大修正帧已过稳定性检查但需保护窗口，降权且禁止作为可靠主源
            score = min(score, 0.60)
            components["verdict"] = 0.0
        if residual is not None:
            if residual > self.residual_max:
                # 配准残差过大说明当前帧与局部地图不匹配，位姿不可用于定位/写图
                score = min(score, 0.30)
                components["residual"] = 0.0
                return SLAMQuality(
                    score=score,
                    level="RELOCALIZING",
                    valid=False,
                    features_matched=fm,
                    tracking_success_rate=tsr,
                    relocalization_state=state,
                    age=age,
                    reason="large_registration_residual",
                    components=components,
                )
            if residual > self.residual_warn:
                score = min(score, 0.60)
                components["residual"] = round(
                    max(0.0, 1.0 - residual / max(self.residual_max, 1e-6)), 3)
            else:
                components["residual"] = round(
                    max(0.0, 1.0 - residual / max(self.residual_max, 1e-6)), 3)

        # 地图重影/叠层检测：当前帧落在初始地图空白高度层（或高度上界漂移）的
        # 质量占比过高说明地图被污染/位姿在垂直方向失配，降权并停止作为可靠主源
        # 与写图依据；但不直接将 valid 置 False，无 GPS 时仍保留降级可用性避免 HOLD。
        ghost_reason = ""
        novel = None
        if novel_frac is not None:
            try:
                novel = float(novel_frac)
            except (TypeError, ValueError):
                novel = None
            if novel is not None and (not math.isfinite(novel) or novel < 0.0):
                novel = None
        drift = None
        if zmax_drift is not None:
            try:
                drift = float(zmax_drift)
            except (TypeError, ValueError):
                drift = None
            if drift is not None and (not math.isfinite(drift) or drift < 0.0):
                drift = None
        if novel is not None:
            components["novelty"] = round(
                max(0.0, 1.0 - novel / max(self.novel_max, 1e-6)), 3)
            if novel > self.novel_max:
                score = min(score, 0.30)
                ghost_reason = "map_ghost_points"
            elif novel > self.novel_warn:
                score = min(score, 0.60)
        if drift is not None:
            components["zdrift"] = round(
                max(0.0, 1.0 - drift / max(self.zdrift_max, 1e-6)), 3)
            if drift > self.zdrift_max:
                score = min(score, 0.30)
                if not ghost_reason:
                    ghost_reason = "map_z_drift"
            elif drift > self.zdrift_warn:
                score = min(score, 0.60)

        if (state == "tracking" and not holding and
                score >= self.tracking_threshold and not ghost_reason):
            level = "TRACKING"
            valid = True
            reason = "evaluated"
        else:
            level = "RELOCALIZING"
            valid = not holding and score >= 0.25
            if ghost_reason:
                reason = ghost_reason
            elif holding:
                reason = "holding_guard"
            else:
                reason = ("relocalizing" if state != "tracking"
                          else "low_tracking_score")

        return SLAMQuality(
            score=score,
            level=level,
            valid=valid,
            features_matched=fm,
            tracking_success_rate=tsr,
            relocalization_state=state,
            age=age,
            reason=reason,
            components=components,
        )
