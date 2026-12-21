#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""SLAM 仿真评测基线工具

订阅真值 (/sim/ground_truth)、SLAM 里程计 (/Odometry)、融合输出 (/localization/fused_odom)、
/slam/quality 与 /localization/status，统计轨迹精度与帧级质量基线：
  - ATE: 绝对位置误差 RMSE / mean / max
  - RPE: 间隔 rpe_dt 秒的相对位移误差 RMSE
  - 姿态误差 RMSE (deg)
  - SLAM 质量：tracking/relocalizing/lost 帧数、degenerate/持有写图比例、
    有效特征数均值/最小值、无效点云帧数、时钟跳变次数
  - 融合状态：定位源分布、abort 次数、输出频率

用法：
    source /opt/ros/humble/setup.bash
    ros2 launch gps_slam_fusion gps_slam_fusion.launch.py sim:=true sim_scenario:=sequence
    python3 slam_eval_baseline.py --output /tmp/slam_baseline.json --duration 12

依赖：仅 Python 标准库 + rclpy。
"""
import argparse
import json
import math
import sys
import time

ROS_IMPORT_ERROR = None
try:
    import rclpy
    from rclpy.node import Node
    from nav_msgs.msg import Odometry
    from std_msgs.msg import String
except ImportError as exc:  # pragma: no cover
    ROS_IMPORT_ERROR = exc
    rclpy = Odometry = String = None
    Node = object


# ---------------- 纯函数：几何与指标 ----------------

def quat_angle_deg(q1, q2):
    """两个四元数 (x,y,z,w) 之间的旋转夹角（度）。"""
    n1 = math.sqrt(sum(v * v for v in q1))
    n2 = math.sqrt(sum(v * v for v in q2))
    if n1 < 1e-9 or n2 < 1e-9:
        return 0.0
    d = abs(sum(a * b for a, b in zip(q1, q2))) / (n1 * n2)
    d = max(-1.0, min(1.0, d))
    return math.degrees(2.0 * math.acos(d))


def match_trajectories(truth, est, max_dt=0.05):
    """按时间戳最近邻匹配两条轨迹，返回 [(t, p_truth, q_truth, p_est, q_est)]。"""
    out = []
    j = 0
    n = len(est)
    for t_t, p_t, q_t in sorted(truth, key=lambda x: x[0]):
        while j + 1 < n and abs(est[j + 1][0] - t_t) <= abs(est[j][0] - t_t):
            j += 1
        if n == 0:
            break
        t_e, p_e, q_e = est[j]
        if abs(t_e - t_t) <= max_dt:
            out.append((t_t, p_t, q_t, p_e, q_e))
    return out


def compute_trajectory_metrics(truth, est, max_dt=0.05, rpe_dt=1.0, align_first=False):
    """计算 ATE / RPE / 姿态误差。truth/est 为 [(t, (x,y,z), (qx,qy,qz,qw))]。

    align_first=True 时将估计轨迹整体平移，使其首帧与真值首帧重合，用于帧原点不同
    （如 local_enu 以首个 GPS fix 为原点）但姿态/形状可比的情形。
    """
    matched = match_trajectories(truth, est, max_dt=max_dt)
    if len(matched) < 2:
        return {
            'matched_samples': len(matched),
            'ate_rmse': None,
            'ate_mean': None,
            'ate_max': None,
            'rpe_rmse': None,
            'rpe_samples': 0,
            'rot_rmse_deg': None,
            'aligned_first': bool(align_first),
        }
    offset = (0.0, 0.0, 0.0)
    if align_first:
        p_t0 = matched[0][1]
        p_e0 = matched[0][3]
        offset = tuple(p_t0[k] - p_e0[k] for k in range(3))
    pos_err = []
    rot_err = []
    for _, p_t, q_t, p_e, q_e in matched:
        p_ea = tuple(p_e[k] + offset[k] for k in range(3))
        e = math.sqrt(sum((a - b) ** 2 for a, b in zip(p_t, p_ea)))
        pos_err.append(e)
        rot_err.append(quat_angle_deg(q_t, q_e))

    rpe_err = []
    j = 0
    for i in range(len(matched)):
        while j < len(matched) and matched[j][0] - matched[i][0] < rpe_dt:
            j += 1
        if j >= len(matched):
            break
        # 用匹配项的自身时间间隔做相对位移
        dt_true = matched[j][0] - matched[i][0]
        if dt_true <= 1e-6:
            continue
        d_t = [matched[j][1][k] - matched[i][1][k] for k in range(3)]
        d_e = [matched[j][3][k] - matched[i][3][k] for k in range(3)]
        rpe_err.append(math.sqrt(sum((a - b) ** 2 for a, b in zip(d_t, d_e))))

    def rmse(vals):
        return math.sqrt(sum(v * v for v in vals) / len(vals)) if vals else None

    return {
        'matched_samples': len(matched),
        'ate_rmse': rmse(pos_err),
        'ate_mean': sum(pos_err) / len(pos_err),
        'ate_max': max(pos_err),
        'rpe_rmse': rmse(rpe_err),
        'rpe_samples': len(rpe_err),
        'rot_rmse_deg': rmse(rot_err),
        'aligned_first': bool(align_first),
    }


def _odom_to_tuple(msg):
    p = msg.pose.pose.position
    q = msg.pose.pose.orientation
    t = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
    return t, (p.x, p.y, p.z), (q.x, q.y, q.z, q.w)


# ---------------- ROS2 评测节点 ----------------

class EvalNode(Node):
    def __init__(self, output_json, rpe_dt=1.0, max_dt=0.05, align_first=True):
        super().__init__('slam_eval_baseline')
        self.declare_parameter('truth_topic', '/sim/ground_truth')
        self.declare_parameter('est_topics', ['/Odometry', '/localization/fused_odom'])
        self.declare_parameter('quality_topic', '/slam/quality')
        self.declare_parameter('status_topic', '/localization/status')
        self.output_json = output_json
        self.rpe_dt = rpe_dt
        self.max_dt = max_dt
        self.align_first = align_first
        self.counts = {}

        self.truth = []
        self.est = {}
        self.quality = {
            'samples': 0,
            'states': {},
            'verdicts': {},
            'holding_count': 0,
            'degenerate_count': 0,
            'features_sum': 0,
            'features_min': None,
            'features_matched_samples': 0,
            'preprocess_frames': 0,
            'preprocess_invalid_frames': 0,
            'preprocess_valid_points': 0,
            'clock_lidar_jumps': 0,
            'clock_imu_jumps': 0,
        }
        self.status = {
            'samples': 0,
            'sources': {},
            'mapping_suspended_samples': 0,
            'mapping_scan_unusable_samples': 0,
        }

        self.create_subscription(
            Odometry, self.get_parameter('truth_topic').value,
            self._truth_cb, 50)
        self.est_topics = list(self.get_parameter('est_topics').value)
        for topic in self.est_topics:
            self.counts[topic] = 0
            self.create_subscription(
                Odometry, topic, lambda msg, tp=topic: self._est_cb(tp, msg), 50)
        self.create_subscription(
            String, self.get_parameter('quality_topic').value, self._quality_cb, 50)
        self.create_subscription(
            String, self.get_parameter('status_topic').value, self._status_cb, 50)
        self.create_timer(2.0, self._report)
        self.get_logger().info(
            f'slam_eval_baseline listening: truth={self.get_parameter("truth_topic").value}, '
            f'est={self.est_topics}')

    def _truth_cb(self, msg):
        t, p, q = _odom_to_tuple(msg)
        self.truth.append((t, p, q))
        if len(self.truth) > 20000:
            self.truth = self.truth[-20000:]

    def _est_cb(self, topic, msg):
        t, p, q = _odom_to_tuple(msg)
        self.counts[topic] = self.counts.get(topic, 0) + 1
        buf = self.est.setdefault(topic, [])
        buf.append((t, p, q))
        if len(buf) > 20000:
            self.est[topic] = buf[-20000:]

    def _quality_cb(self, msg):
        try:
            data = json.loads(msg.data)
        except Exception:
            return
        q = self.quality
        q['samples'] += 1
        state = data.get('relocalization_state', 'unknown')
        q['states'][state] = q['states'].get(state, 0) + 1
        verdict = data.get('verdict', 'OK')
        q['verdicts'][verdict] = q['verdicts'].get(verdict, 0) + 1
        if data.get('holding'):
            q['holding_count'] += 1
        if data.get('degenerate'):
            q['degenerate_count'] += 1
        if 'features_matched' in data:
            f = float(data['features_matched'])
            q['features_sum'] += f
            q['features_matched_samples'] += 1
            q['features_min'] = f if q['features_min'] is None else min(q['features_min'], f)
        pre = data.get('preprocess', {})
        if pre:
            q['preprocess_frames'] = pre.get('frames', q['preprocess_frames'])
            q['preprocess_invalid_frames'] = pre.get('invalid_frames', q['preprocess_invalid_frames'])
            q['preprocess_valid_points'] = pre.get('valid_points', q['preprocess_valid_points'])
        clk = data.get('clock', {})
        if clk:
            q['clock_lidar_jumps'] = clk.get('lidar_jumps', q['clock_lidar_jumps'])
            q['clock_imu_jumps'] = clk.get('imu_jumps', q['clock_imu_jumps'])

    def _status_cb(self, msg):
        try:
            data = json.loads(msg.data)
        except Exception:
            return
        st = self.status
        st['samples'] += 1
        src = str(data.get('source', data.get('active_source', 'unknown')))
        st['sources'][src] = st['sources'].get(src, 0) + 1
        mapping = data.get('mapping', {})
        if isinstance(mapping, dict):
            if mapping.get('suspended'):
                st['mapping_suspended_samples'] += 1
            if mapping.get('scan_usable') is False:
                st['mapping_scan_unusable_samples'] += 1

    def summarize(self):
        out = {
            'timestamp': time.strftime('%Y-%m-%d %H:%M:%S'),
            'estimates': {},
            'slam_quality': dict(self.quality),
            'fusion_status': dict(self.status),
        }
        q = out['slam_quality']
        if q['features_matched_samples'] > 0:
            q['features_mean'] = q['features_sum'] / q['features_matched_samples']
        else:
            q['features_mean'] = None
        q.pop('features_sum', None)
        if q['samples'] > 0:
            q['holding_ratio'] = q['holding_count'] / q['samples']
            q['degenerate_ratio'] = q['degenerate_count'] / q['samples']
        else:
            q['holding_ratio'] = 0.0
            q['degenerate_ratio'] = 0.0
        for topic in self.est_topics:
            metrics = compute_trajectory_metrics(
                self.truth, self.est.get(topic, []),
                max_dt=self.max_dt, rpe_dt=self.rpe_dt,
                align_first=self.align_first)
            metrics['messages'] = self.counts.get(topic, 0)
            out['estimates'][topic] = metrics
        return out

    def _report(self):
        s = self.summarize()
        parts = []
        for topic, m in s['estimates'].items():
            if m['ate_rmse'] is not None:
                parts.append(
                    f"{topic}: ATE={m['ate_rmse']:.3f}m RPE={m['rpe_rmse']:.3f}m "
                    f"n={m['matched_samples']}")
            else:
                parts.append(f"{topic}: waiting truth/est ({m['messages']} msgs)")
        self.get_logger().info(' | '.join(parts))

    def save(self):
        s = self.summarize()
        if self.output_json:
            with open(self.output_json, 'w', encoding='utf-8') as f:
                json.dump(s, f, ensure_ascii=False, indent=2)
            self.get_logger().info(f'baseline saved: {self.output_json}')
        print(json.dumps(s, ensure_ascii=False, indent=2))
        return s


def main():
    parser = argparse.ArgumentParser(description='SLAM simulation evaluation baseline')
    parser.add_argument('--output', default='', help='output JSON path')
    parser.add_argument('--duration', type=float, default=0.0,
                        help='stop after N seconds (0 = until Ctrl+C)')
    parser.add_argument('--rpe-dt', type=float, default=1.0,
                        help='RPE time interval in seconds')
    parser.add_argument('--max-dt', type=float, default=0.05,
                        help='max timestamp difference for matching')
    parser.add_argument('--no-align-first', action='store_true',
                        help='disable first-pose translation alignment (raw frame comparison)')
    args, _ = parser.parse_known_args()

    if ROS_IMPORT_ERROR is not None:
        print(f'ROS2 Python modules not available: {ROS_IMPORT_ERROR}', file=sys.stderr)
        return 2

    rclpy.init(args=[sys.argv[0]])
    node = EvalNode(args.output, rpe_dt=args.rpe_dt, max_dt=args.max_dt,
                    align_first=not args.no_align_first)
    deadline = time.monotonic() + args.duration if args.duration > 0.0 else None
    try:
        if deadline is None:
            rclpy.spin(node)
        else:
            while rclpy.ok() and time.monotonic() < deadline:
                rclpy.spin_once(node, timeout_sec=0.1)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    finally:
        try:
            node.save()
        except Exception as exc:  # pragma: no cover
            print(f'failed to save baseline: {exc}', file=sys.stderr)
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
    return 0


if __name__ == '__main__':
    sys.exit(main())
