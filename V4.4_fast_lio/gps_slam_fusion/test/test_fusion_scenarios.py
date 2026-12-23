"""Scenario and unit tests for GPS/SLAM quality evaluation, switching, smoothness, fusion."""
import math
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from gps_slam_fusion.fusion import (  # noqa: E402
    FusionBackend,
    FusionConfig,
    FusionCore,
    FusionOutput,
    SlamEnuAlignment,
    quat_normalize,
    yaw_quat,
)
from gps_slam_fusion.geo import enu_to_lla, lla_to_enu  # noqa: E402
from gps_slam_fusion.quality import (  # noqa: E402
    GPSQualityEvaluator,
    SLAMQualityEvaluator,
)

GOOD_GPS = (14, 0.8, 42.0)
DEGRADED_GPS = (5, 4.0, 18.0)
SLAM_STABLE = (80, 0.98, "tracking")
DEGRADED_SLAM = (30, 0.5, "tracking")  # usable (~0.72) but below write gate
SLAM_LOST = (0, 0.0, "lost")


def _rotate_z(yaw, v):
    c, s = math.cos(yaw), math.sin(yaw)
    return (c * v[0] - s * v[1], s * v[0] + c * v[1], v[2])


class Scenario:
    def __init__(self, cfg=None):
        self.cfg = cfg or FusionConfig(
            gps_timeout=0.8, slam_timeout=0.6,
            confirm_time=0.15, slam_recovery_confirm_time=0.5,
            mapping_recovery_confirm_time=0.5, transition_duration=0.5)
        self.core = FusionCore(self.cfg)
        self.outputs = []
        self.states = []

    def true_state(self, t):
        pos = (1.5 * t, 0.3 * t, 2.0 + 0.1 * math.sin(t))
        vel = (1.5, 0.3, 0.1 * math.cos(t))
        yaw = 0.1 * math.sin(t)
        quat = (0.0, 0.0, math.sin(yaw * 0.5), math.cos(yaw * 0.5))
        return pos, vel, quat

    def step(self, t, gps_on=True, gps_metrics=GOOD_GPS, slam_on=True,
             slam_metrics=SLAM_STABLE, gps_noise=0.02, slam_offset=(0.0, 0.0, 0.0)):
        pos, vel, quat = self.true_state(t)
        if gps_on:
            gpos = (
                pos[0] + gps_noise * math.sin(7.0 * t),
                pos[1] + gps_noise * math.cos(5.0 * t),
                pos[2] + gps_noise * math.sin(3.0 * t),
            )
            sats, hdop, snr = gps_metrics
            self.core.update_gps_fix(t, gpos, vel, 0, satellites=sats, hdop=hdop, snr=snr)
        else:
            self.core.update_gps_quality(t, 0, 99.0, 0.0)
        if slam_on:
            spos = (pos[0] + slam_offset[0], pos[1] + slam_offset[1],
                    pos[2] + slam_offset[2])
            features, tsr, state = slam_metrics
            self.core.update_slam_sample(
                t, spos, quat, vel,
                features=features, tracking_success_rate=tsr,
                relocalization_state=state)
        else:
            self.core.update_slam_quality(t, 0, 0.0, "lost")
        out = self.core.update(t)
        self.outputs.append((t, out))
        self.states.append(dict(self.core.last_status))
        return out

    def run(self, t0, t1, dt=0.05, **kwargs):
        t = t0
        while t <= t1 + 1e-9:
            self.step(t, **kwargs)
            t += dt

    def max_step(self, start_idx=1, end_idx=None):
        end_idx = len(self.outputs) if end_idx is None else end_idx
        best = 0.0
        for i in range(max(1, start_idx), end_idx):
            p0 = self.outputs[i - 1][1].position
            p1 = self.outputs[i][1].position
            best = max(best, math.dist(p0, p1))
        return best


class QualityEvaluatorTest(unittest.TestCase):
    def test_gps_levels(self):
        ev = GPSQualityEvaluator(timeout=1.0)
        q = ev.evaluate(10.0, 9.9, 0, 14, 0.8, 42.0)
        self.assertEqual(q.level, "EXCELLENT")
        self.assertTrue(q.valid)
        self.assertGreater(q.score, 0.9)

        q = ev.evaluate(10.0, 9.9, 0, 8, 1.8, 28.0)
        self.assertEqual(q.level, "GOOD")
        self.assertTrue(q.valid)

        q = ev.evaluate(10.0, 9.9, 0, *DEGRADED_GPS)
        self.assertEqual(q.level, "POOR")
        self.assertTrue(q.valid)

        q = ev.evaluate(10.0, 9.9, 0, 0, 99.0, 0.0)
        self.assertEqual(q.level, "LOST")
        self.assertFalse(q.valid)

        # stale / no fix
        self.assertEqual(ev.evaluate(12.0, 9.9, 0, 14, 0.8, 42.0).level, "LOST")
        self.assertEqual(ev.evaluate(10.0, 9.9, -1, 14, 0.8, 42.0).level, "LOST")
        self.assertEqual(ev.evaluate(10.0, None, 0, None, None, None).level, "LOST")

    def test_slam_levels(self):
        ev = SLAMQualityEvaluator(timeout=1.0)
        q = ev.evaluate(10.0, 9.9, *SLAM_STABLE)
        self.assertEqual(q.level, "TRACKING")
        self.assertTrue(q.valid)
        self.assertGreater(q.score, 0.95)

        q = ev.evaluate(10.0, 9.9, 80, 0.5, "relocalizing")
        self.assertEqual(q.level, "RELOCALIZING")
        self.assertTrue(q.valid)

        q = ev.evaluate(10.0, 9.9, 30, 0.5, "relocalizing", holding=True)
        self.assertEqual(q.level, "RELOCALIZING")
        self.assertFalse(q.valid)
        self.assertEqual(q.reason, "holding_guard")

        q = ev.evaluate(10.0, 9.9, *SLAM_LOST)
        self.assertEqual(q.level, "LOST")
        self.assertFalse(q.valid)

        q = ev.evaluate(12.0, 9.9, *SLAM_STABLE)
        self.assertEqual(q.level, "LOST")

    def test_geo_roundtrip(self):
        lat0, lon0, alt0 = 30.0, 120.0, 10.0
        lat, lon, alt = enu_to_lla(12.5, -7.25, 3.0, lat0, lon0, alt0)
        e, n, u = lla_to_enu(lat, lon, alt, lat0, lon0, alt0)
        self.assertAlmostEqual(e, 12.5, places=3)
        self.assertAlmostEqual(n, -7.25, places=3)
        self.assertAlmostEqual(u, 3.0, places=3)


class FusionScenarioTest(unittest.TestCase):
    def test_good_gps_does_not_steal_healthy_slam(self):
        s = Scenario()
        s.run(0.0, 3.0)
        self.assertEqual(s.outputs[-1][1].source, "SLAM")
        self.assertEqual(s.states[-1]["gps"]["level"], "EXCELLENT")
        self.assertTrue(all(o.valid for _, o in s.outputs))
        self.assertLess(s.max_step(), 0.3)
        self.assertFalse(any(o.transition_active for _, o in s.outputs))

    def test_gps_lost_switches_to_slam_fast_and_smooth(self):
        s = Scenario()
        s.run(0.0, 1.5, slam_metrics=DEGRADED_SLAM)
        self.assertEqual(s.outputs[-1][1].source, "GPS")
        t_loss = 1.55
        s.run(t_loss, 4.0, gps_on=False, slam_metrics=DEGRADED_SLAM)
        switch_idx = None
        for i, (t, o) in enumerate(s.outputs):
            if t >= t_loss and o.source == "SLAM":
                switch_idx = i
                break
        self.assertIsNotNone(switch_idx)
        self.assertLessEqual(s.outputs[switch_idx][0] - t_loss, 0.1 + 1e-6)
        self.assertEqual(s.states[-1]["source"], "SLAM")
        self.assertEqual(s.states[-1]["gps"]["level"], "LOST")
        self.assertIn("gps_unavailable_switch_to_slam",
                      s.states[switch_idx]["reason"])
        self.assertTrue(all(o.valid and o.source != "NONE" for _, o in s.outputs))
        self.assertLess(s.max_step(), 0.35)

    def test_gps_degraded_confirms_then_switches_to_slam(self):
        s = Scenario()
        s.run(0.0, 1.5, slam_metrics=DEGRADED_SLAM)
        self.assertEqual(s.outputs[-1][1].source, "GPS")
        t_deg = 1.55
        s.run(t_deg, 3.5, gps_metrics=DEGRADED_GPS)
        switch_idx = None
        saw_transition = False
        for i, (t, o) in enumerate(s.outputs):
            if t >= t_deg:
                if o.source == "SLAM" and switch_idx is None:
                    switch_idx = i
                if o.transition_active:
                    saw_transition = True
        self.assertIsNotNone(switch_idx)
        self.assertGreaterEqual(s.outputs[switch_idx][0] - t_deg,
                                s.cfg.slam_recovery_confirm_time - 1e-6)
        self.assertLessEqual(s.outputs[switch_idx][0] - t_deg,
                             s.cfg.slam_recovery_confirm_time + 0.2)
        self.assertTrue(saw_transition)
        self.assertIn("slam_reliable_recover_to_slam",
                      s.states[switch_idx]["reason"])
        self.assertEqual(s.outputs[-1][1].source, "SLAM")
        self.assertTrue(all(o.valid for _, o in s.outputs))
        self.assertLess(s.max_step(), 0.3)

    def test_slam_failure_switches_to_gps_immediately(self):
        # GPS only "GOOD" (not excellent) -> initial primary is SLAM.
        # When SLAM fails, fall back to GPS immediately (latency <= one tick).
        cfg = FusionConfig(gps_timeout=0.8, slam_timeout=0.6,
                           confirm_time=0.15, transition_duration=0.5)
        s = Scenario(cfg)
        good_not_excellent = (8, 1.8, 28.0)  # score ~0.65 GOOD
        s.run(0.0, 1.5, gps_metrics=good_not_excellent)
        self.assertEqual(s.outputs[-1][1].source, "SLAM")
        t_fail = 1.55
        s.run(t_fail, 3.5, gps_metrics=good_not_excellent, slam_on=False)
        switch_idx = None
        for i, (t, o) in enumerate(s.outputs):
            if t >= t_fail and o.source == "GPS":
                switch_idx = i
                break
        self.assertIsNotNone(switch_idx)
        self.assertLessEqual(s.outputs[switch_idx][0] - t_fail, 0.1 + 1e-6)
        self.assertEqual(s.outputs[-1][1].source, "GPS")
        self.assertIn("slam_unavailable_switch_to_gps",
                      s.states[switch_idx]["reason"])
        self.assertTrue(all(o.valid for _, o in s.outputs))
        self.assertLess(s.max_step(), 0.35)

    def test_both_unavailable_holds_and_recovers_continuously(self):
        s = Scenario()
        s.run(0.0, 1.5)
        last_good = s.outputs[-1][1].position
        t_fail = 1.55
        s.run(t_fail, 3.5, gps_on=False, slam_on=False)
        hold_outputs = [(t, o) for t, o in s.outputs if t >= t_fail]
        self.assertTrue(hold_outputs)
        for _, o in hold_outputs:
            self.assertEqual(o.source, "HOLD")
            self.assertTrue(o.valid)
            self.assertAlmostEqual(math.dist(o.position, last_good), 0.0, places=6)
        self.assertIn("hold", s.states[-1]["reason"])
        # Recovery: both sources good again -> smooth resume with no gap.
        t_rec = 3.55
        s.run(t_rec, 5.0)
        self.assertIn(s.outputs[-1][1].source, ("GPS", "SLAM"))
        self.assertTrue(all(o.valid and o.source != "NONE" for _, o in s.outputs))
        rec_outputs = [(t, o) for t, o in s.outputs if t >= t_rec]
        self.assertTrue(any(o.transition_active for _, o in rec_outputs))
        # First recovered sample starts from held pose (no sudden teleport).
        self.assertLess(math.dist(rec_outputs[0][1].position, last_good), 0.25)
        self.assertLess(s.max_step(), 0.8)

    def test_transition_no_pose_jump_between_offset_sources(self):
        # GPS and SLAM disagree by 0.5 m in y: switching must crossfade, not jump.
        cfg = FusionConfig(gps_timeout=0.8, slam_timeout=0.6,
                           confirm_time=0.0, transition_duration=0.5)
        s = Scenario(cfg)
        s.run(0.0, 1.0, slam_metrics=DEGRADED_SLAM,
              slam_offset=(0.0, 0.5, 0.0))
        self.assertEqual(s.outputs[-1][1].source, "GPS")
        s.run(1.05, 2.0, gps_on=False, slam_metrics=DEGRADED_SLAM,
              slam_offset=(0.0, 0.5, 0.0))
        transitions = [o for _, o in s.outputs if o.transition_active]
        self.assertTrue(transitions)
        self.assertEqual(s.outputs[-1][1].source, "SLAM")
        dt = 0.05
        # Expected motion per tick ~1.53*dt=0.077 plus finite transition slope.
        self.assertLess(s.max_step(), 0.077 + 0.12)
        # Final output converges to SLAM target after transition completes.
        target_y = 0.3 * s.outputs[-1][0] + 0.5
        self.assertAlmostEqual(s.outputs[-1][1].position[1], target_y, delta=0.08)

    def test_gps_recovery_does_not_preempt_healthy_slam(self):
        s = Scenario()
        s.run(0.0, 1.5)
        s.run(1.55, 2.5, gps_on=False)
        self.assertEqual(s.outputs[-1][1].source, "SLAM")
        t_rec = 2.55
        s.run(t_rec, 4.5, gps_on=True)
        recovered = [(t, o) for t, o in s.outputs if t >= t_rec]
        self.assertTrue(recovered)
        self.assertTrue(all(o.source == "SLAM" for _, o in recovered))
        self.assertFalse(any(o.transition_active for _, o in recovered))
        self.assertEqual(s.states[-1]["gps"]["level"], "EXCELLENT")
        self.assertIn("slam_primary_reliable", s.states[-1]["reason"])
        self.assertTrue(all(o.valid for _, o in s.outputs))
        self.assertLess(s.max_step(), 0.35)

    def test_slam_recovery_does_not_switch_before_confirmation(self):
        s = Scenario()
        s.step(0.0, slam_metrics=DEGRADED_SLAM)
        self.assertEqual(s.outputs[-1][1].source, "GPS")

        s.run(0.1, 0.5, dt=0.1)
        self.assertEqual(s.outputs[-1][1].source, "GPS")
        self.assertEqual(s.states[-1]["gps"]["level"], "EXCELLENT")
        pending = s.states[-1]["pending_switch"]
        self.assertEqual(pending["target"], "SLAM")
        self.assertLess(pending["elapsed"], s.cfg.slam_recovery_confirm_time)
        self.assertIn("confirming_switch_to_slam", s.states[-1]["reason"])

    def test_slam_recovery_switches_after_half_second_with_excellent_gps(self):
        s = Scenario()
        s.step(0.0, slam_metrics=DEGRADED_SLAM)
        self.assertEqual(s.outputs[-1][1].source, "GPS")

        t_ready = 0.1
        s.run(t_ready, 0.6, dt=0.1)
        switch_idx = next(
            i for i, (t, o) in enumerate(s.outputs)
            if t >= t_ready and o.source == "SLAM")
        self.assertAlmostEqual(
            s.outputs[switch_idx][0] - t_ready,
            s.cfg.slam_recovery_confirm_time)
        self.assertEqual(s.states[switch_idx]["gps"]["level"], "EXCELLENT")
        self.assertIn("slam_reliable_recover_to_slam",
                      s.states[switch_idx]["reason"])
        self.assertEqual(s.outputs[-1][1].source, "SLAM")

    def test_default_recovery_rejects_brief_health_and_requires_two_seconds(self):
        cfg = FusionConfig(gps_timeout=0.8, slam_timeout=0.6,
                           confirm_time=0.15, transition_duration=0.5)
        s = Scenario(cfg)
        s.step(0.0, slam_metrics=DEGRADED_SLAM)
        self.assertEqual(s.outputs[-1][1].source, "GPS")

        s.run(0.1, 0.6, dt=0.1)
        self.assertEqual(s.outputs[-1][1].source, "GPS")
        s.run(0.7, 2.1, dt=0.1)
        switch_idx = next(
            i for i, (t, o) in enumerate(s.outputs)
            if t >= 0.1 and o.source == "SLAM")
        self.assertAlmostEqual(
            s.outputs[switch_idx][0] - 0.1,
            cfg.slam_recovery_confirm_time, delta=0.11)
        self.assertEqual(cfg.slam_recovery_confirm_time, 2.0)

    def test_continuous_gps_jump_stays_rejected_until_position_recovers(self):
        core = FusionCore(FusionConfig(
            gps_timeout=1.0, transition_duration=0.5,
            gps_max_speed=2.0, gps_jump_tolerance=0.5))

        def sample(t, x):
            core.update_gps_fix(t, (x, 0.0, 0.0), (0.0, 0.0, 0.0), 0,
                                satellites=14, hdop=0.8, snr=42.0)
            return core.update(t)

        self.assertEqual(sample(0.0, 0.0).source, "GPS")
        for t, x in ((0.1, 70.0), (0.2, 70.1), (0.3, 70.0)):
            out = sample(t, x)
            self.assertTrue(out.valid)
            self.assertEqual(out.source, "HOLD")
            self.assertEqual(out.position, (0.0, 0.0, 0.0))
            self.assertEqual(core.active_source, "HOLD")
            self.assertTrue(core.last_status["gps"]["reason"].startswith("position_jump"))

        out = sample(0.4, 0.1)
        self.assertTrue(out.valid)
        self.assertEqual(out.source, "GPS")
        self.assertLess(out.position[0], 0.02)
        self.assertTrue(out.transition_active)
        for i in range(5, 10):
            out = core.update(i * 0.1)
        self.assertAlmostEqual(out.position[0], 0.1)
        self.assertFalse(out.transition_active)

    def test_rejected_gps_jump_cannot_select_holding_slam(self):
        core = FusionCore(FusionConfig(
            gps_timeout=1.0, slam_timeout=0.6,
            slam_recovery_confirm_time=0.5, transition_duration=0.5,
            gps_max_speed=2.0, gps_jump_tolerance=0.5))
        core.update_gps_fix(0.0, (0.0, 0.0, 10.0), (0.0, 0.0, 0.0), 0,
                            satellites=14, hdop=0.8, snr=42.0)
        self.assertEqual(core.update(0.0).source, "GPS")

        def sample(t, slam_metrics, holding):
            core.update_gps_fix(t, (12.0, 0.0, 10.0), (0.0, 0.0, 0.0), 0,
                                satellites=14, hdop=0.8, snr=42.0)
            core.update_slam_sample(
                t, (12.0, 0.0, 10.0), (0.0, 0.0, 0.0, 1.0),
                (0.0, 0.0, 0.0), features=slam_metrics[0],
                tracking_success_rate=slam_metrics[1],
                relocalization_state=slam_metrics[2])
            core.update_slam_quality(t, *slam_metrics, holding=holding)
            return core.update(t)

        out = sample(0.1, (30, 0.5, "relocalizing"), True)
        self.assertEqual(core.active_source, "HOLD")
        self.assertEqual(out.source, "HOLD")
        self.assertTrue(out.valid)
        self.assertEqual(out.position, (0.0, 0.0, 10.0))

        for i in range(2, 7):
            out = sample(i * 0.1, SLAM_STABLE, False)
            self.assertEqual(core.active_source, "HOLD")
        out = sample(0.8, SLAM_STABLE, False)
        self.assertEqual(out.source, "SLAM")
        self.assertTrue(out.transition_active)
        self.assertAlmostEqual(out.position[0], 4.224)
        self.assertEqual(core.last_status["position_reset_seq"], 0)
        out = sample(1.2, SLAM_STABLE, False)
        self.assertFalse(out.transition_active)
        self.assertAlmostEqual(out.position[0], 12.0)

    def test_stable_gps_cluster_reacquires_and_signals_one_reset(self):
        core = FusionCore(FusionConfig(
            gps_timeout=1.0, slam_timeout=0.6, transition_duration=0.5,
            gps_max_speed=2.0, gps_jump_tolerance=0.5,
            gps_reacquire_confirm_time=0.3, gps_reacquire_max_spread=0.5))

        def sample(t, x):
            core.update_gps_fix(t, (x, 0.0, 0.0), (0.0, 0.0, 0.0), 0,
                                satellites=14, hdop=0.8, snr=42.0)
            return core.update(t)

        self.assertEqual(sample(0.0, 0.0).source, "GPS")
        # 跳变首帧即开始候选确认，持续 confirm_time=0.3s 后在 t=0.4 重捕获
        for t in (0.1, 0.2, 0.3):
            out = sample(t, 20.0)
            self.assertEqual(out.source, "HOLD")
            self.assertEqual(out.position, (0.0, 0.0, 0.0))
            self.assertEqual(core.last_status["position_reset_seq"], 0)
        out = sample(0.4, 20.0)
        self.assertEqual(out.source, "GPS")
        self.assertEqual(out.position, (20.0, 0.0, 0.0))
        self.assertFalse(out.transition_active)
        self.assertEqual(core.last_status["position_reset_seq"], 1)
        out = sample(0.5, 20.1)
        self.assertEqual(out.source, "GPS")
        self.assertEqual(out.position, (20.1, 0.0, 0.0))
        self.assertEqual(core.last_status["position_reset_seq"], 1)
        out = sample(0.6, 20.1)
        self.assertEqual(core.last_status["position_reset_seq"], 1)
        self.assertFalse(out.transition_active)

    def test_gps_cluster_spread_restarts_confirmation(self):
        core = FusionCore(FusionConfig(
            gps_timeout=1.0, gps_max_speed=2.0, gps_jump_tolerance=0.5,
            gps_reacquire_confirm_time=0.3, gps_reacquire_max_spread=0.5))

        def sample(t, x):
            core.update_gps_fix(t, (x, 0.0, 0.0), (0.0, 0.0, 0.0), 0,
                                satellites=14, hdop=0.8, snr=42.0)
            return core.update(t)

        sample(0.0, 0.0)
        for t, x in ((0.1, 20.0), (0.2, 20.0), (0.3, 20.2),
                     (0.4, 22.0), (0.5, 22.0), (0.6, 22.1)):
            out = sample(t, x)
            self.assertEqual(out.source, "HOLD")
        self.assertEqual(core._gps_reacquire_samples, 3)
        out = sample(0.7, 22.1)
        self.assertEqual(out.source, "GPS")
        self.assertEqual(core.last_status["position_reset_seq"], 1)

    def test_gps_cluster_rejects_low_quality_and_high_speed(self):
        core = FusionCore(FusionConfig(
            gps_timeout=1.0, gps_max_speed=2.0, gps_jump_tolerance=0.5,
            gps_reacquire_confirm_time=0.3, gps_reacquire_max_spread=0.5))
        core.update_gps_fix(0.0, (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), 0,
                            satellites=14, hdop=0.8, snr=42.0)
        core.update(0.0)

        def sample(t, velocity, satellites, hdop, snr):
            core.update_gps_fix(t, (20.0, 0.0, 0.0), velocity, 0,
                                satellites=satellites, hdop=hdop, snr=snr)
            return core.update(t)

        for i in range(1, 6):
            out = sample(i * 0.1, (0.0, 0.0, 0.0), 5, 4.0, 15.0)
            self.assertEqual(out.source, "HOLD")
        self.assertEqual(core._gps_reacquire_samples, 0)
        for i in range(6, 11):
            out = sample(i * 0.1, (3.0, 0.0, 0.0), 14, 0.8, 42.0)
            self.assertEqual(out.source, "HOLD")
        self.assertEqual(core._gps_reacquire_samples, 0)
        for i in range(11, 14):
            out = sample(i * 0.1, (0.0, 0.0, 0.0), 14, 0.8, 42.0)
            self.assertEqual(out.source, "HOLD")
        out = sample(1.4, (0.0, 0.0, 0.0), 14, 0.8, 42.0)
        self.assertEqual(out.source, "GPS")
        self.assertEqual(core.last_status["position_reset_seq"], 1)

    def test_gps_reacquisition_after_gap_reanchors_without_long_crossfade(self):
        core = FusionCore(FusionConfig(
            gps_timeout=1.0, transition_duration=0.5,
            gps_max_speed=2.0, gps_jump_tolerance=0.5))

        def sample(t, x):
            core.update_gps_fix(t, (x, 0.0, 0.0), (0.0, 0.0, 0.0), 0,
                                satellites=14, hdop=0.8, snr=42.0)
            return core.update(t)

        self.assertEqual(sample(0.0, 0.0).source, "GPS")
        # 重锚定帧不得输出零位姿：保持上次有效位姿
        hold = sample(1.2, 70.0)
        self.assertTrue(hold.valid)
        self.assertEqual(hold.source, "HOLD")
        self.assertEqual(hold.position, (0.0, 0.0, 0.0))
        out = sample(1.3, 70.1)
        self.assertTrue(out.valid)
        self.assertEqual(out.source, "GPS")
        self.assertAlmostEqual(out.position[0], 70.1)
        self.assertFalse(out.transition_active)
        self.assertEqual(core.last_status["position_reset_seq"], 1)

    def test_repeated_slam_recovery_interruptions_reset_confirmation(self):
        s = Scenario()
        s.step(0.0, slam_metrics=DEGRADED_SLAM)
        self.assertEqual(s.outputs[-1][1].source, "GPS")

        s.run(0.1, 0.3, dt=0.1)
        self.assertEqual(s.outputs[-1][1].source, "GPS")
        s.step(0.4, slam_metrics=DEGRADED_SLAM)
        self.assertIsNone(s.states[-1]["pending_switch"]["target"])
        self.assertEqual(s.states[-1]["pending_switch"]["elapsed"], 0.0)

        s.run(0.5, 0.6, dt=0.1)
        s.step(0.7, slam_metrics=SLAM_LOST)
        self.assertEqual(s.outputs[-1][1].source, "GPS")
        self.assertIsNone(s.states[-1]["pending_switch"]["target"])

        s.run(0.8, 1.2, dt=0.1)
        self.assertEqual(s.outputs[-1][1].source, "GPS")
        s.step(1.3)
        self.assertEqual(s.outputs[-1][1].source, "SLAM")

        s.step(1.4, slam_metrics=SLAM_LOST)
        self.assertEqual(s.outputs[-1][1].source, "GPS")
        s.step(1.5)
        s.step(1.6, slam_metrics=DEGRADED_SLAM)
        self.assertIsNone(s.states[-1]["pending_switch"]["target"])
        s.run(1.7, 2.1, dt=0.1)
        self.assertEqual(s.outputs[-1][1].source, "GPS")
        s.step(2.2)
        self.assertEqual(s.outputs[-1][1].source, "SLAM")

    def test_weighted_config_adapts_between_fused_and_single_source(self):
        core = FusionCore(FusionConfig(
            fusion_mode="weighted", weighted_smoothing_tau=0.0))
        core.update_gps_fix(0.1, (0.0, 0.0, 0.0), fix_status=0,
                            satellites=18, hdop=0.6, snr=48.0)
        core.update_slam_sample(0.1, (0.0, 0.0, 0.0))
        core.update_slam_quality(0.1, 0, 0.0, "lost")
        out = core.update(0.1)
        self.assertEqual(out.source, "GPS")
        self.assertAlmostEqual(out.weights["gps"], 1.0)

        core.update_slam_sample(0.2, (2.0, 0.0, 0.0))
        core.update_slam_quality(0.2, 100, 0.99, "tracking")
        out = core.update(0.2)
        self.assertTrue(out.valid)
        self.assertEqual(out.source, "FUSED")
        self.assertGreater(out.position[0], 0.0)
        self.assertLess(out.position[0], 2.0)
        self.assertAlmostEqual(sum(out.weights.values()), 1.0)

        core.update_gps_fix(0.3, (0.0, 0.0, 0.0), fix_status=-1,
                            satellites=3, hdop=9.0, snr=15.0)
        out = core.update(0.3)
        self.assertTrue(out.valid)
        self.assertEqual(out.source, "SLAM")
        self.assertEqual(out.position, (2.0, 0.0, 0.0))
        self.assertEqual(out.weights["gps"], 0.0)

        core.update_gps_fix(0.4, (0.0, 0.0, 0.0), fix_status=0,
                            satellites=18, hdop=0.6, snr=48.0)
        core.update_slam_quality(0.4, 0, 0.0, "lost")
        out = core.update(0.4)
        self.assertTrue(out.valid)
        self.assertEqual(out.source, "GPS")
        self.assertEqual(out.position, (0.0, 0.0, 0.0))
        self.assertEqual(out.weights["slam"], 0.0)

        core.update_gps_fix(0.5, (0.0, 0.0, 0.0), fix_status=-1,
                            satellites=3, hdop=9.0, snr=15.0)
        out = core.update(0.5)
        self.assertEqual(out.source, "HOLD")
        self.assertTrue(core.last_status["hold"])
        self.assertEqual(out.position, (0.0, 0.0, 0.0))

    def test_mapping_mode_keeps_switch_backend(self):
        core = FusionCore(FusionConfig(fusion_mode="weighted", mapping_mode=True))
        self.assertEqual(type(core.backend).__name__, "SwitchSmoothBackend")

    def test_weighted_fusion_mode(self):
        cfg = FusionConfig(
            gps_timeout=0.8, slam_timeout=0.6,
            confirm_time=0.15, transition_duration=0.5,
            fusion_mode="weighted", weighted_power=2.0,
            weighted_smoothing_tau=0.2)
        s = Scenario(cfg)
        s.run(0.0, 2.0, slam_offset=(0.0, 0.4, 0.0))
        out = s.outputs[-1][1]
        st = s.states[-1]
        self.assertEqual(out.source, "FUSED")
        self.assertAlmostEqual(out.weights["gps"] + out.weights["slam"], 1.0, places=6)
        self.assertGreater(out.weights["gps"], 0.4)
        self.assertGreater(out.weights["slam"], 0.4)
        # Blended output lies strictly between GPS and SLAM y positions.
        gps_y = 0.3 * 2.0 + 0.02 * math.cos(5.0 * 2.0)
        slam_y = 0.3 * 2.0 + 0.4
        self.assertGreater(out.position[1], gps_y + 0.1)
        self.assertLess(out.position[1], slam_y - 0.1)
        self.assertEqual(st["source"], "FUSED")

        # Degrade GPS: weight shifts smoothly toward SLAM, no output jump.
        s.run(2.05, 3.5, gps_metrics=DEGRADED_GPS, slam_offset=(0.0, 0.4, 0.0))
        st2 = s.states[-1]
        self.assertGreater(st2["weights"]["slam"], st2["weights"]["gps"])
        self.assertTrue(all(o.valid for _, o in s.outputs))
        self.assertLess(s.max_step(), 0.4)

        # GPS lost: weighted backend converges smoothly to pure SLAM.
        s.run(3.55, 4.5, gps_on=False, slam_offset=(0.0, 0.4, 0.0))
        self.assertEqual(s.outputs[-1][1].source, "SLAM")
        self.assertLess(s.max_step(), 0.35)
        self.assertEqual(s.outputs[-1][1].weights["slam"], 1.0)

    def test_extensible_fusion_backend_interface(self):
        class PassThroughBackend(FusionBackend):
            def __init__(self):
                self.calls = 0

            def reset(self):
                self.calls = 0

            def update(self, dt, active_source, gps_target, slam_target,
                       gps_weight, slam_weight):
                self.calls += 1
                target = gps_target if active_source == "GPS" else slam_target
                if target is None:
                    return FusionOutput(source="HOLD", valid=False)
                return FusionOutput(position=target.position,
                                    orientation=target.orientation,
                                    source=active_source, valid=True)

        backend = PassThroughBackend()
        core = FusionCore(FusionConfig(fusion_mode="switch"), backend=backend)
        core.update_gps_fix(0.0, (1.0, 2.0, 3.0), (0.0, 0.0, 0.0), 0,
                            satellites=14, hdop=0.8, snr=42.0)
        out = core.update(0.0)
        self.assertEqual(out.source, "GPS")
        self.assertEqual(out.position, (1.0, 2.0, 3.0))
        self.assertEqual(backend.calls, 1)

    def test_hold_to_slam_recovery_uses_full_confirmation(self):
        s = Scenario(FusionConfig(
            gps_timeout=0.8, slam_timeout=0.6, confirm_time=0.15,
            slam_recovery_confirm_time=2.0, transition_duration=0.5))
        s.run(0.0, 1.0)
        s.run(1.05, 1.20, gps_on=False, slam_on=False)
        self.assertEqual(s.states[-1]["selected_source"], "HOLD")

        t_recover = 1.25
        s.run(t_recover, 3.6, gps_on=False)
        switched_at = next(
            (t for (t, _), st in zip(s.outputs, s.states)
             if t >= t_recover and st["selected_source"] == "SLAM"),
            None,
        )
        self.assertIsNotNone(switched_at)
        self.assertGreaterEqual(
            switched_at - t_recover, s.cfg.slam_recovery_confirm_time - 1e-6)


class ConsistencyAndAlignmentTest(unittest.TestCase):
    def test_high_speed_legal_gps_motion_is_not_rejected(self):
        core = FusionCore(FusionConfig(
            gps_timeout=2.0, gps_max_speed=8.0, gps_jump_tolerance=2.0))
        core.update_gps_fix(0.0, (0.0, 0.0, 10.0), (8.16, 0.0, 0.0), 0,
                            satellites=14, hdop=0.8, snr=42.0)
        self.assertEqual(core.update(0.0).source, "GPS")
        # 8.16 m/s * 0.8 s = 6.528 m：旧门限 6.4 m 会误拒
        core.update_gps_fix(0.8, (6.528, 0.0, 10.0), (8.16, 0.0, 0.0), 0,
                            satellites=14, hdop=0.8, snr=42.0)
        out = core.update(0.8)
        self.assertFalse(core._gps_jump_rejected)
        self.assertEqual(out.source, "GPS")
        self.assertAlmostEqual(out.position[0], 6.528, places=3)

    def test_moving_gps_cluster_reacquires_after_jump(self):
        core = FusionCore(FusionConfig(
            gps_timeout=1.0, gps_max_speed=2.0, gps_jump_tolerance=0.5,
            gps_reacquire_confirm_time=0.3, gps_reacquire_max_spread=0.5))
        core.update_gps_fix(0.0, (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), 0,
                            satellites=14, hdop=0.8, snr=42.0)
        self.assertEqual(core.update(0.0).source, "GPS")
        # 跳变后以 2 m/s 匀速运动重捕获；固定 0.5 m 中心半径无法覆盖 0.6 m 轨迹
        # 跳变首帧即开始候选确认，0.3s 后在 t=0.4 重捕获
        for i, t in enumerate((0.1, 0.2, 0.3)):
            x = 20.0 + 0.2 * i
            core.update_gps_fix(t, (x, 0.0, 0.0), (2.0, 0.0, 0.0), 0,
                                satellites=14, hdop=0.8, snr=42.0)
            out = core.update(t)
            self.assertEqual(out.source, "HOLD")
        core.update_gps_fix(0.4, (20.6, 0.0, 0.0), (2.0, 0.0, 0.0), 0,
                            satellites=14, hdop=0.8, snr=42.0)
        out = core.update(0.4)
        self.assertEqual(out.source, "GPS")
        self.assertAlmostEqual(out.position[0], 20.6, places=3)
        self.assertEqual(core.last_status["position_reset_seq"], 1)
        core.update_gps_fix(0.5, (20.8, 0.0, 0.0), (2.0, 0.0, 0.0), 0,
                            satellites=14, hdop=0.8, snr=42.0)
        out = core.update(0.5)
        self.assertEqual(out.source, "GPS")
        self.assertAlmostEqual(out.position[0], 20.8, places=3)
        self.assertEqual(core.last_status["position_reset_seq"], 1)

    def test_consistency_gate_suppresses_drifting_slam_in_weighted_fusion(self):
        good = (18, 0.6, 48.0)
        core = FusionCore(FusionConfig(
            fusion_mode="weighted", weighted_smoothing_tau=0.0,
            gps_timeout=0.8, slam_timeout=0.6,
            consistency_max_residual=2.5, consistency_release_residual=1.8))
        def gps_fix(t, status=0):
            core.update_gps_fix(
                t, (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), status,
                satellites=good[0], hdop=good[1], snr=good[2])

        gps_fix(0.0)
        core.update_slam_quality(0.0, 0, 0.0, "lost")
        self.assertEqual(core.update(0.0).source, "GPS")

        # SLAM 相对 GPS 漂移约 4.8 m，质量仍报告 TRACKING
        gps_fix(0.1)
        core.update_slam_sample(0.1, (4.8, 0.0, 0.0))
        core.update_slam_quality(0.1, 100, 0.99, "tracking")
        out = core.update(0.1)
        self.assertEqual(out.source, "GPS")
        self.assertAlmostEqual(out.weights["gps"], 1.0)
        self.assertEqual(out.weights["slam"], 0.0)
        self.assertEqual(out.position, (0.0, 0.0, 0.0))
        st = core.last_status
        self.assertTrue(st["consistency"]["gated"])
        self.assertTrue(st["consistency"]["gate_active"])
        self.assertAlmostEqual(st["consistency"]["residual"], 4.8, places=2)
        self.assertTrue(st["slam"]["position_gated"])

        # 漂移期间 GPS 丢失：仍允许 SLAM 独立定位，不因门控锁死
        core.update_gps_fix(0.2, (0.0, 0.0, 0.0), fix_status=-1,
                            satellites=3, hdop=9.0, snr=15.0)
        core.update_slam_sample(0.2, (4.8, 0.0, 0.0))
        core.update_slam_quality(0.2, 100, 0.99, "tracking")
        out = core.update(0.2)
        self.assertEqual(out.source, "SLAM")
        self.assertEqual(out.weights["slam"], 1.0)
        self.assertFalse(core.last_status["consistency"]["gate_active"])

        # SLAM 回到 GPS 附近后门控释放，恢复加权融合
        gps_fix(0.3)
        core.update_slam_sample(0.3, (0.5, 0.0, 0.0))
        core.update_slam_quality(0.3, 100, 0.99, "tracking")
        out = core.update(0.3)
        self.assertEqual(out.source, "FUSED")
        self.assertFalse(core.last_status["consistency"]["gated"])
        self.assertFalse(core.last_status["consistency"]["gate_active"])
        self.assertAlmostEqual(out.weights["gps"] + out.weights["slam"], 1.0)

    def test_slam_enu_alignment_estimates_180ish_yaw_and_inverse(self):
        yaw = 3.1
        offset = (12.0, -7.0, 3.0)
        align = SlamEnuAlignment()

        def enu_pose(t):
            return (1.5 * t, 0.3 * t, 2.0 + 0.1 * t)

        def raw_pos(enu):
            c, s = math.cos(-yaw), math.sin(-yaw)
            d = tuple(enu[i] - offset[i] for i in range(3))
            return (c * d[0] - s * d[1], s * d[0] + c * d[1], d[2])

        t = 0.0
        while t <= 2.0 + 1e-9:
            align.note_slam(t, raw_pos(enu_pose(t)))
            if t <= 1.9 + 1e-9:
                align.note_gps(t, enu_pose(t), valid=True)
            align.process(t)
            t = round(t + 0.1, 3)
        self.assertTrue(align.calibrated)
        self.assertAlmostEqual(
            math.atan2(math.sin(align.yaw - yaw), math.cos(align.yaw - yaw)),
            0.0, places=2)
        for actual, expected in zip(align.offset, offset):
            self.assertAlmostEqual(actual, expected, delta=0.05)

        enu = enu_pose(3.2)
        raw = raw_pos(enu)
        mapped, _, _ = align.slam_to_enu(raw)
        for actual, expected in zip(mapped, enu):
            self.assertAlmostEqual(actual, expected, delta=0.05)
        back, _, _ = align.enu_to_slam(enu)
        for actual, expected in zip(back, raw):
            self.assertAlmostEqual(actual, expected, delta=0.05)

        vel_raw = (0.5, -0.2, 0.1)
        vel_enu = align.slam_to_enu((0.0, 0.0, 0.0), None, vel_raw)[2]
        vel_back = align.enu_to_slam((0.0, 0.0, 0.0), None, vel_enu)[2]
        for actual, expected in zip(vel_back, vel_raw):
            self.assertAlmostEqual(actual, expected, places=5)

        raw_q = quat_normalize((0.05, -0.1, 0.2, 0.97))
        q_enu = align.slam_to_enu((0.0, 0.0, 0.0), raw_q)[1]
        q_back = align.enu_to_slam((0.0, 0.0, 0.0), q_enu)[1]
        dot = abs(sum(a * b for a, b in zip(q_back, raw_q)))
        self.assertAlmostEqual(dot, 1.0, places=6)

        # GPS 丢失后保持标定，不因缺少新配对而失准
        saved = (align.yaw, align.offset)
        for i in range(1, 10):
            align.note_slam(2.0 + 0.1 * i, raw_pos(enu_pose(2.0 + 0.1 * i)))
            align.process(2.0 + 0.1 * i)
        self.assertTrue(align.calibrated)
        self.assertEqual(align.yaw, saved[0])
        self.assertEqual(align.offset, saved[1])

    def test_slam_enu_alignment_waits_without_motion(self):
        align = SlamEnuAlignment()
        for i in range(30):
            t = i * 0.1
            # 静止抖动，位移增量远小于 min_baseline
            jitter = 0.01 * math.sin(5.0 * t)
            align.note_slam(t, (jitter, 0.0, 0.0))
            align.note_gps(t, (jitter, 0.0, 0.0), valid=True)
            align.process(t)
        self.assertFalse(align.calibrated)
        self.assertIn(align.reason, ("waiting_for_motion", "waiting_for_samples",
                                     "waiting_for_baseline"))

    def test_slam_enu_alignment_requires_min_pairs(self):
        align = SlamEnuAlignment(min_pairs=5)
        yaw = 2.0
        # 第 5 个连续健康配对完成后才允许标定；不足 5 个点时不得接受拟合
        for i in range(6):
            t = i * 0.1
            enu = (1.0 * i, 0.2 * i, 0.0)
            align.note_slam(t, _rotate_z(-yaw, enu))
            align.note_gps(t, enu, valid=True)
            align.process(t)
            if i < 5:
                self.assertFalse(align.calibrated)
                self.assertEqual(align.reason, "waiting_for_samples")
        self.assertTrue(align.calibrated)
        self.assertAlmostEqual(
            math.atan2(math.sin(align.yaw - yaw), math.cos(align.yaw - yaw)),
            0.0, places=2)

    def test_slam_enu_alignment_pauses_without_losing_calibration(self):
        yaw = 3.1
        offset = (12.0, -7.0, 3.0)
        align = SlamEnuAlignment()

        def enu_pose(t):
            return (1.5 * t, 0.3 * t, 2.0 + 0.1 * t)

        def raw_pos(enu):
            c, s = math.cos(-yaw), math.sin(-yaw)
            d = tuple(enu[i] - offset[i] for i in range(3))
            return (c * d[0] - s * d[1], s * d[0] + c * d[1], d[2])

        for i in range(25):
            t = i * 0.1
            align.note_slam(t, raw_pos(enu_pose(t)))
            align.note_gps(t, enu_pose(t), valid=True)
            align.process(t)
        self.assertTrue(align.calibrated)
        saved = (align.yaw, align.offset)

        # 失锁期间暂停：SLAM 冻结、GPS 继续移动，也不得污染或重置标定
        align.set_slam_health(False, "slam_relocalizing")
        self.assertTrue(align.calibrated)
        self.assertEqual((align.yaw, align.offset), saved)
        self.assertTrue(align.reason.startswith("paused_"))
        for i in range(1, 30):
            t = 2.5 + i * 0.1
            align.note_gps(t, enu_pose(t), valid=True)
            align.process(t)
        self.assertTrue(align.calibrated)
        self.assertEqual((align.yaw, align.offset), saved)

        # 恢复健康后继续使用原标定，不重新拟合
        align.set_slam_health(True)
        for i in range(10):
            t = 5.6 + i * 0.1
            align.note_slam(t, raw_pos(enu_pose(t)))
            align.note_gps(t, enu_pose(t), valid=True)
            align.process(t)
        self.assertTrue(align.calibrated)
        self.assertEqual((align.yaw, align.offset), saved)
        self.assertLess(align.residual, 0.1)

    def test_slam_enu_alignment_does_not_reset_on_frozen_slam(self):
        yaw = -2.5
        align = SlamEnuAlignment()

        def raw_pos(enu):
            return _rotate_z(-yaw, enu)

        for i in range(30):
            t = i * 0.1
            enu = (1.0 * t, 0.5 * t, 0.0)
            align.note_slam(t, raw_pos(enu))
            align.note_gps(t, enu, valid=True)
            align.process(t)
        self.assertTrue(align.calibrated)
        saved = (align.yaw, align.offset)

        # SLAM 质量仍上报 tracking 但位置冻结，GPS 持续移动 4s：
        # 残差会超限，但 SLAM 自身没有位移，不能判定世界帧重启
        frozen = raw_pos((3.0, 1.5, 0.0))
        for i in range(1, 41):
            t = 3.0 + i * 0.1
            enu = (3.0 + 2.0 * i * 0.1, 1.5 + 1.0 * i * 0.1, 0.0)
            align.note_slam(t, frozen)
            align.note_gps(t, enu, valid=True)
            align.process(t)
        self.assertTrue(align.calibrated)
        self.assertEqual((align.yaw, align.offset), saved)
        self.assertGreater(align.residual, align.reset_residual)


class MappingModeTest(unittest.TestCase):
    def _mapping_scenario(self):
        cfg = FusionConfig(
            gps_timeout=0.8, slam_timeout=0.6,
            confirm_time=0.15, mapping_recovery_confirm_time=0.5,
            transition_duration=0.5, mapping_mode=True)
        return Scenario(cfg)

    def test_mapping_prefers_slam_and_gates_map_writes(self):
        s = self._mapping_scenario()
        s.run(0.0, 1.5)
        self.assertEqual(s.outputs[-1][1].source, "SLAM")
        st = s.states[-1]["mapping"]
        self.assertTrue(st["mode"])
        self.assertTrue(st["scan_usable"])
        self.assertFalse(st["suspended"])

        # Degraded SLAM: close map-write gate, keep SLAM, no suspend.
        t_deg = 1.55
        s.run(t_deg, 2.5, slam_metrics=DEGRADED_SLAM)
        self.assertEqual(s.outputs[-1][1].source, "SLAM")
        st = s.states[-1]["mapping"]
        self.assertFalse(st["scan_usable"])
        self.assertFalse(st["suspended"])
        self.assertTrue(all(not x["mapping"]["suspended"] for x in s.states))

        # Recovery reopens the gate.
        s.run(2.55, 3.5)
        self.assertEqual(s.outputs[-1][1].source, "SLAM")
        self.assertTrue(s.states[-1]["mapping"]["scan_usable"])
        self.assertFalse(s.states[-1]["mapping"]["suspended"])

    def test_mapping_slam_loss_suspends_then_resumes_with_slam(self):
        s = self._mapping_scenario()
        s.run(0.0, 1.5)
        self.assertEqual(s.outputs[-1][1].source, "SLAM")
        t_fail = 1.55
        s.run(t_fail, 3.5, slam_on=False)
        first_fail = next(
            st for (t, _), st in zip(s.outputs, s.states) if t >= t_fail)
        # Map writes stop immediately; suspend waits for the confirm window.
        self.assertFalse(first_fail["mapping"]["scan_usable"])
        self.assertFalse(first_fail["mapping"]["suspended"])
        self.assertEqual(s.outputs[-1][1].source, "GPS")
        st = s.states[-1]["mapping"]
        self.assertFalse(st["scan_usable"])
        self.assertTrue(st["suspended"])
        self.assertIn("mapping_", st["suspend_reason"])
        self.assertIn("gps", st["suspend_reason"])
        # Suspend latency respects confirmation window.
        suspend_idx = next(
            i for i, x in enumerate(s.states)
            if x["mapping"]["suspended"])
        self.assertGreaterEqual(s.outputs[suspend_idx][0] - t_fail,
                                1.5 - 1e-6)
        self.assertLessEqual(s.outputs[suspend_idx][0] - t_fail, 1.8)

        # SLAM reliable again: confirm then resume SLAM and reopen the write gate.
        t_rec = 3.55
        s.run(t_rec, 5.0)
        self.assertEqual(s.outputs[-1][1].source, "SLAM")
        st = s.states[-1]["mapping"]
        self.assertTrue(st["scan_usable"])
        self.assertFalse(st["suspended"])
        resume_idx = next(
            i for i, (t, o) in enumerate(s.outputs)
            if t >= t_rec and o.source == "SLAM")
        self.assertGreaterEqual(s.outputs[resume_idx][0] - t_rec,
                                0.5 - 1e-6)
        self.assertLessEqual(s.outputs[resume_idx][0] - t_rec, 0.8)
        self.assertTrue(s.states[resume_idx]["mapping"]["scan_usable"])

    def test_mapping_slam_loss_with_poor_gps_holds_without_suspend(self):
        s = self._mapping_scenario()
        s.run(0.0, 1.5)
        self.assertEqual(s.outputs[-1][1].source, "SLAM")
        t_fail = 1.55
        s.run(t_fail, 2.5, gps_metrics=DEGRADED_GPS, slam_on=False)
        self.assertEqual(s.outputs[-1][1].source, "HOLD")
        st = s.states[-1]["mapping"]
        self.assertFalse(st["scan_usable"])
        self.assertFalse(st["suspended"])

    def test_mapping_startup_gate_open_before_slam_data(self):
        empty = FusionCore(FusionConfig(mapping_mode=True))
        out = empty.update(0.0)
        self.assertFalse(out.valid)
        self.assertTrue(empty.scan_usable)
        self.assertFalse(empty.mapping_suspended)

        # GPS already available while SLAM has not published yet: do not suspend.
        core = FusionCore(FusionConfig(mapping_mode=True))
        core.update_gps_fix(0.0, (1.0, 2.0, 3.0), (0.0, 0.0, 0.0), 0,
                            satellites=14, hdop=0.8, snr=42.0)
        out = core.update(0.0)
        self.assertEqual(out.source, "GPS")
        self.assertEqual(core.active_source, "GPS")
        self.assertFalse(core.mapping_suspended)
        self.assertTrue(core.scan_usable)

    def test_normal_mode_gates_map_writes_but_never_suspends(self):
        s = Scenario()
        s.run(0.0, 1.0)
        for st in s.states:
            self.assertFalse(st["mapping"]["mode"])
            self.assertTrue(st["mapping"]["scan_usable"])
            self.assertFalse(st["mapping"]["suspended"])
        s.run(1.05, 2.0, slam_on=False)
        for st in s.states[-5:]:
            self.assertFalse(st["mapping"]["mode"])
            # 普通飞行同样在 SLAM 失锁/降级时停止写图，防止污染地图
            self.assertFalse(st["mapping"]["scan_usable"])
            self.assertFalse(st["mapping"]["suspended"])


class OptimizationRegressionTest(unittest.TestCase):
    def test_quality_verdict_and_residual_gating(self):
        ev = SLAMQualityEvaluator(timeout=1.0)
        # 不传 verdict/mean_residual 时保持旧行为
        q_ok = ev.evaluate(1.0, 0.9, 80, 0.98, "tracking")
        self.assertTrue(q_ok.valid)
        self.assertEqual(q_ok.level, "TRACKING")

        q = ev.evaluate(1.0, 0.9, 80, 0.98, "tracking", verdict="REJECT")
        self.assertFalse(q.valid)
        self.assertEqual(q.level, "RELOCALIZING")
        self.assertLessEqual(q.score, 0.20)

        q = ev.evaluate(1.0, 0.9, 80, 0.98, "tracking", verdict="NO_POINTS")
        self.assertFalse(q.valid)
        self.assertEqual(q.level, "LOST")
        self.assertEqual(q.score, 0.0)

        q = ev.evaluate(1.0, 0.9, 80, 0.98, "tracking", verdict="OK",
                        mean_residual=2.6)
        self.assertFalse(q.valid)
        self.assertEqual(q.level, "RELOCALIZING")
        self.assertEqual(q.reason, "large_registration_residual")
        self.assertLessEqual(q.score, 0.30)

        q = ev.evaluate(1.0, 0.9, 80, 0.98, "tracking", verdict="LARGE",
                        mean_residual=1.2)
        self.assertLessEqual(q.score, 0.60)

    def test_ghost_points_degrade_slam_quality_without_losing_fallback(self):
        ev = SLAMQualityEvaluator(timeout=1.0, novel_warn=0.20, novel_max=0.35)
        q_ok = ev.evaluate(1.0, 0.9, 80, 0.98, "tracking", verdict="OK",
                           mean_residual=0.3, novel_frac=0.05, zmax_drift=0.2)
        self.assertEqual(q_ok.level, "TRACKING")

        q_warn = ev.evaluate(1.0, 0.9, 80, 0.98, "tracking", verdict="OK",
                             mean_residual=0.3, novel_frac=0.25)
        self.assertEqual(q_warn.level, "TRACKING")
        self.assertLessEqual(q_warn.score, 0.60)

        q_bad = ev.evaluate(1.0, 0.9, 80, 0.98, "tracking", verdict="OK",
                            mean_residual=0.3, novel_frac=0.50)
        self.assertEqual(q_bad.level, "RELOCALIZING")
        self.assertEqual(q_bad.reason, "map_ghost_points")
        self.assertLessEqual(q_bad.score, 0.30)
        # 无 GPS 时仍需保持降级可用性（避免直接 HOLD/失控）
        self.assertTrue(q_bad.valid)

        q_drift = ev.evaluate(1.0, 0.9, 80, 0.98, "tracking", verdict="OK",
                              mean_residual=0.3, novel_frac=0.05, zmax_drift=15.0)
        self.assertEqual(q_drift.reason, "map_z_drift")
        self.assertLessEqual(q_drift.score, 0.30)

    def test_ghost_points_stop_map_writes_in_normal_mode(self):
        core = FusionCore(FusionConfig(confirm_time=0.0))
        gps = (0.0, 0.0, 0.0)
        vel = (0.0, 0.0, 0.0)
        core.update_gps_fix(0.1, gps, vel, 0, satellites=18, hdop=0.6, snr=48.0)
        core.update_slam_sample(0.1, gps, (0.0, 0.0, 0.0, 1.0), vel)
        core.update_slam_quality(0.1, 100, 0.99, "tracking", verdict="OK",
                                 mean_residual=0.3, novel_frac=0.05, zmax_drift=0.1)
        core.update(0.1)
        self.assertTrue(core.scan_usable)

        core.update_slam_sample(0.2, gps, (0.0, 0.0, 0.0, 1.0), vel)
        core.update_slam_quality(0.2, 100, 0.99, "tracking", verdict="OK",
                                 mean_residual=0.3, novel_frac=0.50, zmax_drift=0.1)
        core.update(0.2)
        self.assertFalse(core.scan_usable)
        self.assertEqual(core.last_status["slam"]["reason"], "map_ghost_points")
        self.assertFalse(core.last_status["attitude"]["slam_trusted"])

    def test_slam_attitude_leak_prevented_and_independent_attitude_used(self):
        cfg = FusionConfig(fusion_mode="weighted", weighted_smoothing_tau=0.0,
                           confirm_time=0.0, slam_recovery_confirm_time=0.0)
        core = FusionCore(cfg)
        gps = (0.0, 0.0, 0.0)
        vel = (0.0, 0.0, 0.0)
        bad_slam_q = yaw_quat(2.5)
        indep_q = yaw_quat(0.4)
        core.update_gps_fix(0.1, gps, vel, 0, satellites=18, hdop=0.6, snr=48.0)
        core.update_slam_sample(0.1, (8.0, 0.0, 0.0), bad_slam_q, vel)
        core.update_slam_quality(0.1, 100, 0.99, "tracking",
                                 verdict="OK", mean_residual=0.3)
        core.update_independent_attitude(0.1, indep_q)
        out = core.update(0.1)
        # 跨源位置偏差触发一致性门控：SLAM 姿态不得进入融合输出
        self.assertEqual(out.source, "GPS")
        self.assertEqual(core.last_status["attitude"]["source"], "independent")
        self.assertFalse(core.last_status["attitude"]["slam_trusted"])
        dot = abs(sum(a * b for a, b in zip(out.orientation, indep_q)))
        self.assertAlmostEqual(dot, 1.0, places=6)

        # 独立姿态超时后保持上次有效姿态，仍不得跳回被门控的 SLAM 姿态
        for t, slam_x in ((0.2, 8.0), (0.7, 8.0)):
            core.update_gps_fix(t, gps, vel, 0, satellites=18,
                                hdop=0.6, snr=48.0)
            core.update_slam_sample(t, (slam_x, 0.0, 0.0), bad_slam_q, vel)
            core.update_slam_quality(t, 100, 0.99, "tracking",
                                     verdict="OK", mean_residual=0.3)
            out = core.update(t)
        self.assertEqual(out.source, "GPS")
        self.assertEqual(core.last_status["attitude"]["source"], "last")
        dot = abs(sum(a * b for a, b in zip(out.orientation, indep_q)))
        self.assertAlmostEqual(dot, 1.0, places=6)

        # SLAM 健康且一致时优先使用 SLAM 姿态
        core2 = FusionCore(cfg)
        core2.update_gps_fix(0.1, gps, vel, 0, satellites=18, hdop=0.6, snr=48.0)
        core2.update_slam_sample(0.1, gps, bad_slam_q, vel)
        core2.update_slam_quality(0.1, 100, 0.99, "tracking",
                                  verdict="OK", mean_residual=0.3)
        core2.update_independent_attitude(0.1, yaw_quat(2.4))
        out = core2.update(0.1)
        self.assertEqual(core2.last_status["attitude"]["source"], "slam")
        dot = abs(sum(a * b for a, b in zip(out.orientation, bad_slam_q)))
        self.assertAlmostEqual(dot, 1.0, places=6)

        # SLAM 与 PX4 独立姿态偏差超限：不再信任 SLAM 姿态并回退独立姿态
        core3 = FusionCore(cfg)
        core3.update_gps_fix(0.1, gps, vel, 0, satellites=18, hdop=0.6, snr=48.0)
        core3.update_slam_sample(0.1, gps, bad_slam_q, vel)
        core3.update_slam_quality(0.1, 100, 0.99, "tracking",
                                  verdict="OK", mean_residual=0.3)
        core3.update_independent_attitude(0.1, indep_q)
        core3.update(0.1)
        self.assertEqual(core3.last_status["attitude"]["source"], "independent")
        self.assertFalse(core3.last_status["attitude"]["slam_trusted"])
        self.assertTrue(core3.last_status["attitude"]["diverged"])

    def test_large_registration_residual_blocks_recovery_and_map_write(self):
        cfg = FusionConfig(
            fusion_mode="weighted", weighted_smoothing_tau=0.0,
            confirm_time=0.0, slam_recovery_confirm_time=0.0,
            mapping_mode=True, mapping_switch_confirm_time=0.0,
            mapping_recovery_confirm_time=0.0)
        core = FusionCore(cfg)
        gps = (0.0, 0.0, 0.0)
        vel = (0.0, 0.0, 0.0)
        core.update_gps_fix(0.1, gps, vel, 0, satellites=18, hdop=0.6, snr=48.0)
        core.update_slam_sample(0.1, gps, (0.0, 0.0, 0.0, 1.0), vel)
        core.update_slam_quality(0.1, 100, 0.99, "tracking",
                                 verdict="OK", mean_residual=0.3)
        out = core.update(0.1)
        self.assertEqual(out.source, "SLAM")
        self.assertTrue(core.scan_usable)

        # tracking/OK 但配准残差过大：禁止 SLAM 恢复为主源/写图
        for i in range(20):
            t = round(0.2 + i * 0.1, 2)
            core.update_gps_fix(t, gps, vel, 0, satellites=18,
                                hdop=0.6, snr=48.0)
            core.update_slam_sample(t, gps, (0.0, 0.0, 0.0, 1.0), vel)
            core.update_slam_quality(t, 100, 0.99, "tracking",
                                     verdict="OK", mean_residual=2.6)
            out = core.update(t)
            self.assertFalse(core.last_status["slam"]["valid"])
            self.assertEqual(core.last_status["slam"]["reason"],
                             "large_registration_residual")
            self.assertFalse(core.scan_usable)
            if i >= 3:
                self.assertEqual(out.source, "GPS")

    def test_alignment_rejects_large_recalibration_jump(self):
        align = SlamEnuAlignment()
        yaw0 = 0.3
        offset0 = (4.0, -3.0, 1.0)

        def raw_from_enu(enu, extra=(0.0, 0.0, 0.0)):
            c, s = math.cos(-yaw0), math.sin(-yaw0)
            dx = enu[0] - offset0[0]
            dy = enu[1] - offset0[1]
            return (c * dx - s * dy + extra[0],
                    s * dx + c * dy + extra[1],
                    enu[2] - offset0[2] + extra[2])

        for i in range(40):
            t = round(i * 0.1, 2)
            enu = (1.0 * t, 0.5 * t, 0.0)
            align.note_slam(t, raw_from_enu(enu))
            align.note_gps(t, enu, valid=True)
            align.process(t)
        self.assertTrue(align.calibrated)
        saved_yaw = align.yaw
        saved_offset = align.offset
        self.assertAlmostEqual(saved_yaw, yaw0, places=6)
        self.assertAlmostEqual(saved_offset[0], offset0[0], places=6)

        # 模拟 SLAM 世界帧突变（offset 跳变 ~12m）：持续不一致触发重标定
        saw_reject = False
        for i in range(40, 105):
            t = round(i * 0.1, 2)
            enu = (1.0 * t, 0.5 * t, 0.0)
            align.note_slam(t, raw_from_enu(enu, extra=(0.0, -12.0, 0.0)))
            align.note_gps(t, enu, valid=True)
            align.process(t)
            if align.reason == "frame_inconsistent_rejected":
                saw_reject = True
                self.assertTrue(align.calibrated)
                self.assertAlmostEqual(align.yaw, saved_yaw, places=6)
                self.assertEqual(align.offset, saved_offset)

        # 重拟合结果相对旧标定跳变超限：拒绝吸收并保留旧标定
        self.assertTrue(saw_reject)
        self.assertTrue(align.calibrated)
        self.assertAlmostEqual(align.yaw, saved_yaw, places=6)
        self.assertEqual(align.offset, saved_offset)


if __name__ == "__main__":
    unittest.main()
