"""Unit tests for slam_eval_baseline pure functions."""
import importlib.util
import math
import os

_HERE = os.path.dirname(os.path.abspath(__file__))
_SPEC = importlib.util.spec_from_file_location(
    'slam_eval_baseline', os.path.join(_HERE, 'slam_eval_baseline.py'))
_MOD = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_MOD)

compute_trajectory_metrics = _MOD.compute_trajectory_metrics
match_trajectories = _MOD.match_trajectories
quat_angle_deg = _MOD.quat_angle_deg


def _circle(n=20, dt=0.2, offset=(0.0, 0.0, 0.0)):
    traj = []
    for i in range(n):
        t = i * dt
        p = (2.0 * math.cos(t) + offset[0],
             2.0 * math.sin(t) + offset[1],
             1.0 + offset[2])
        q = (0.0, 0.0, math.sin(t * 0.5), math.cos(t * 0.5))
        traj.append((t, p, q))
    return traj


def test_quat_angle_deg_identity_and_90():
    q0 = (0.0, 0.0, 0.0, 1.0)
    q90 = (0.0, 0.0, math.sqrt(0.5), math.sqrt(0.5))
    assert quat_angle_deg(q0, q0) == 0.0
    assert abs(quat_angle_deg(q0, q90) - 90.0) < 1e-6
    # sign flip represents same rotation
    assert quat_angle_deg(q0, (0.0, 0.0, 0.0, -1.0)) < 1e-6


def test_match_trajectories_tolerance():
    truth = [(0.0, (0, 0, 0), (0, 0, 0, 1)),
             (1.0, (1, 0, 0), (0, 0, 0, 1))]
    est = [(0.01, (0, 0, 0), (0, 0, 0, 1)),
           (1.2, (1, 0, 0), (0, 0, 0, 1))]
    m = match_trajectories(truth, est, max_dt=0.05)
    assert len(m) == 1
    assert m[0][0] == 0.0
    assert match_trajectories([], est) == []
    assert match_trajectories(truth, []) == []


def test_metrics_zero_error_for_identical_trajectories():
    traj = _circle()
    m = compute_trajectory_metrics(traj, traj, max_dt=0.05, rpe_dt=0.6)
    assert m['matched_samples'] == len(traj)
    assert m['ate_rmse'] < 1e-9
    assert m['ate_max'] < 1e-9
    assert m['rot_rmse_deg'] < 1e-9
    assert m['rpe_samples'] > 0
    assert m['rpe_rmse'] < 1e-9


def test_metrics_constant_offset_ate_and_zero_rpe():
    truth = _circle()
    est = _circle(offset=(0.3, 0.4, 0.0))
    m = compute_trajectory_metrics(truth, est, max_dt=0.05, rpe_dt=0.6)
    assert abs(m['ate_rmse'] - 0.5) < 1e-6
    assert abs(m['ate_max'] - 0.5) < 1e-6
    assert abs(m['ate_mean'] - 0.5) < 1e-6
    # constant offset cancels in relative motion
    assert m['rpe_rmse'] < 1e-6


def test_metrics_align_first_removes_constant_offset():
    truth = _circle()
    est = _circle(offset=(1.0, -2.0, 0.5))
    raw = compute_trajectory_metrics(truth, est, align_first=False)
    aligned = compute_trajectory_metrics(truth, est, align_first=True)
    assert raw['ate_rmse'] > 1.0
    assert aligned['ate_rmse'] < 1e-9
    assert aligned['aligned_first'] is True


def test_metrics_no_match_returns_none():
    truth = _circle()
    est = [(t + 100.0, p, q) for t, p, q in truth]
    m = compute_trajectory_metrics(truth, est, max_dt=0.05)
    assert m['matched_samples'] == 0
    assert m['ate_rmse'] is None
    assert m['rpe_rmse'] is None
