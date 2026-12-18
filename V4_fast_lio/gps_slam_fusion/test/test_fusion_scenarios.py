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


class Scenario:
    def __init__(self, cfg=None):
        self.cfg = cfg or FusionConfig(
            gps_timeout=0.8, slam_timeout=0.6,
            confirm_time=0.15, transition_duration=0.5)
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


class MappingModeTest(unittest.TestCase):
    def _mapping_scenario(self):
        cfg = FusionConfig(
            gps_timeout=0.8, slam_timeout=0.6,
            confirm_time=0.15, transition_duration=0.5,
            mapping_mode=True)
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

    def test_normal_mode_never_gates_or_suspends(self):
        s = Scenario()
        s.run(0.0, 1.0)
        s.run(1.05, 2.0, slam_on=False)
        for st in s.states:
            self.assertFalse(st["mapping"]["mode"])
            self.assertTrue(st["mapping"]["scan_usable"])
            self.assertFalse(st["mapping"]["suspended"])


if __name__ == "__main__":
    unittest.main()
