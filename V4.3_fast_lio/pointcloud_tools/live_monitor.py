#!/usr/bin/env python3
"""
扫描中在线监控节点（M1–M4 端到端验证，也是 M5 C++ 节点的接口原型）

订阅 /cloud_registered（FAST_LIO 世界系配准点云，约 PUBFRAME_PERIOD 帧一次），
逐帧 add_frame + add_map（首访体素去重），周期做快照/粗分投票并输出预览 PCD；
结束时（Ctrl+C 或 --max-frames 达到）用累积点集跑完整 M3/M4：
精分评定 -> 自动精化 -> 人工确认清单 -> 输出 PCD/JSON。

用法:
    source /opt/ros/humble/setup.bash
    python3 live_monitor.py                 # 结束按 Ctrl+C 触发评定
    python3 live_monitor.py --out /tmp/live_run --max-frames 40
    # 单独终端: ros2 launch fast_lio mapping_simulation.launch.py

输出（--out 目录）:
    live_preview.pcd          投票级预览（周期覆盖写入，可边扫边看）
    live_refined_preview.pcd  精化后预览
    live_final_segmented.pcd  点级最终着色（结束精分 -> 4 类）
    live_review_list.json     人工确认清单
    live_stats.json           统计量/告警/评定摘要
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
from sensor_msgs.msg import PointCloud2

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from live_stats import (LiveStats, CoarseVoter, coarse_labels,
                        finalize_segmentation, assess_consistency,
                        format_assessment, refine_preview, build_review_list,
                        write_class_pcd, _fine_to_coarse, snapshot_status)
from ground_removal import ransac_ground_removal

BYTES_PER_POINT_MIN = 12


def cloud_to_xyz(msg):
    """PointCloud2 -> (N,3) float32，按字段偏移直接解析（兼容 intensity 等附加字段）。"""
    offs = {f.name: f.offset for f in msg.fields}
    if not all(k in offs for k in ('x', 'y', 'z')):
        return None
    bo = '>' if msg.is_bigendian else '<'
    dt = np.dtype({'names': ['x', 'y', 'z'],
                   'formats': [bo + 'f4'] * 3,
                   'offsets': [offs['x'], offs['y'], offs['z']],
                   'itemsize': msg.point_step})
    n = int(msg.width) * int(msg.height)
    if msg.point_step < BYTES_PER_POINT_MIN or n <= 0:
        return None
    arr = np.frombuffer(msg.data, dtype=dt, count=n)
    pts = np.column_stack([arr['x'], arr['y'], arr['z']]).astype(np.float32)
    return pts[np.all(np.isfinite(pts), axis=1)]


class LiveMonitor(Node):
    def __init__(self, args):
        super().__init__('live_monitor')
        self.args = args
        self.live = LiveStats()
        self.voter = CoarseVoter(voxel=args.vote_voxel)
        self.all_pts = []        # 全部输入点（含重复回访），结束时精分用
        self.pending = []        # 距上次投票的新点
        self.n_frames = 0        # 已收到的 /cloud_registered 帧数
        self.n_new = 0
        self.t0 = time.time()
        self.last_preview = 0.0
        self.last_snap = None
        self.done = False
        self.exit_ready = False
        self.blocked_frames = 0
        self.degraded_frames = 0
        os.makedirs(args.out, exist_ok=True)

        qos = QoSProfile(depth=args.qos_depth,
                         reliability=ReliabilityPolicy.BEST_EFFORT,
                         history=HistoryPolicy.KEEP_LAST)
        self.sub = self.create_subscription(
            PointCloud2, args.topic, self.on_cloud, qos)
        print(f'[live_monitor] 订阅 {args.topic} 输出 {args.out} '
              f'(快照每 {args.snapshot_every} 帧, 预览每 {args.preview_sec:.0f}s, '
              f'坐标过滤 {args.max_range:.0f}m)')

    # ---------- 输入 ----------
    def on_cloud(self, msg):
        if self.done:
            return
        pts = cloud_to_xyz(msg)
        if pts is None or len(pts) == 0:
            return
        if self.args.max_range > 0:
            # 过滤 FAST_LIO 发散/异常点：坐标绝对值超限即丢弃，避免精分网格爆量
            pts = pts[(np.abs(pts) <= self.args.max_range).all(axis=1)]
            if len(pts) == 0:
                return
        self.n_frames += 1
        self.live.add_frame(pts)
        added, _ = self.live.add_map(pts, return_new=True)
        self.n_new += added
        if added:
            # 结束精分用全部输入点（与离线保存的 PCD 同分布：首访去重点集
            # 在远距盖梁/主梁带过于稀疏，实测只识别出 2/5 个盖梁）
            self.all_pts.append(pts)
        # 投票必须喂"每帧全部观测"：同一体素在多帧被反复观测，argmax 才有去抖意义。
        # 只投首访点会让先看到的那一帧（远距/层界未收敛时）永久定死该体素的票：
        # 实测 90.5 万体素中 87% 被冻结为 other，评定一致率被拖到 0.505。
        self.pending.append(pts)
        if self.n_frames == 1:
            print(f'[live_monitor] 首帧到达 frame_id={msg.header.frame_id} '
                  f'点数={len(pts)}')
        if self.n_frames % self.args.snapshot_every == 0:
            self.tick()
        if self.args.max_frames and self.n_frames >= self.args.max_frames:
            print(f'[live_monitor] 达到 --max-frames={self.args.max_frames}，自动结束')
            self.finalize()
            self.exit_ready = True

    # ---------- 周期快照 + 投票 + 预览 ----------
    def tick(self):
        sn = self.live.snapshot()
        self.last_snap = sn
        status = snapshot_status(sn['warnings'])
        if status == 'blocked':
            self.blocked_frames += 1
        elif status == 'degraded':
            self.degraded_frames += 1
        if self.pending and status != 'blocked':
            new = np.concatenate(self.pending)
            self.voter.add(new, coarse_labels(new, sn))
        self.pending.clear()
        el = time.time() - self.t0
        vs = self.voter.snapshot()
        print(f'[帧 {self.n_frames:3d}] 新增 {self.n_new:8d} 唯一 {sn["n_points"]:8d} '
              f'体素 {sn["n_voxels"]:7d} | girder={sn["girder_bottom"]:.2f} '
              f'deck={sn["deck_floor"]:.2f} 墩={sn["pier_count"]} | '
              f'投票点 {vs["n_points"]:8d} | warn={",".join(sn["warnings"]) or "-"} | {el:.0f}s')
        if el - self.last_preview >= self.args.preview_sec and vs['n_voxels']:
            p = os.path.join(self.args.out, 'live_preview.pcd')
            self.voter.write_preview(p)
            self.last_preview = el
            print(f'[live_monitor] 预览 {vs["n_voxels"]} 体素 -> {p}')

    # ---------- 结束: M3 评定 + M4 精化/清单 ----------
    def finalize(self):
        if self.done:
            return
        self.done = True
        el = time.time() - self.t0
        points = (np.concatenate(self.all_pts).astype(np.float32)
                  if self.all_pts else np.zeros((0, 3), dtype=np.float32))
        sn = self.live.snapshot()
        if len(points) == 0:
            print('[live_monitor] 未收到有效点云，跳过结束评定')
            return
        n_input = len(points)
        # 离线保存模型在 C++ 端已做地面滤除（save_cloud=ground_removal），
        # 在线精分必须同样处理：否则大面积地面与墩底连通，整片地面会被精分
        # 并入 pier（实测 203 万点 pier、girder 碎成 24 段），粗分/精分口径也不一致
        keep = ransac_ground_removal(points)
        points = points[keep]
        vs = self.voter.snapshot()
        if vs['n_voxels']:
            self.voter.write_preview(os.path.join(self.args.out, 'live_preview.pcd'))
        print(f'\n[live_monitor] 结束: {self.n_frames} 帧 / '
              f'输入点 {n_input:,} / 地面滤除后 {len(points):,} / 耗时 {el:.1f}s')
        coarse_vote = self.voter.labels_for(points)
        fine_labels, fine_types = finalize_segmentation(points, sn)
        rep = assess_consistency(coarse_vote, fine_labels, fine_types,
                                 points, snap=sn)
        items = build_review_list(rep, points, coarse_vote, fine_labels,
                                  fine_types, snap=sn)
        ref = refine_preview(self.voter, points, fine_labels, fine_types)

        out = self.args.out
        write_class_pcd(os.path.join(out, 'live_refined_preview.pcd'),
                        ref['centers'], ref['labels'])
        write_class_pcd(os.path.join(out, 'live_final_segmented.pcd'),
                        points, _fine_to_coarse(fine_labels, fine_types))
        with open(os.path.join(out, 'live_review_list.json'), 'w') as f:
            json.dump(items, f, indent=2, ensure_ascii=False)
        stats = {
            'frames': self.n_frames,
            'input_points': int(n_input),
            'unique_points': int(len(points)),
            'elapsed_sec': round(el, 1),
            'snapshot': {
                'warnings': sn['warnings'],
                'girder_bottom': sn['girder_bottom'],
                'deck_floor': sn['deck_floor'],
                'cap_floor': sn['cap_floor'],
                'pier_count': sn['pier_count'],
                # 记录墩心，便于与离线模型/精分墩位对照（4 墩 vs 5 墩这类问题）
                'pier_centers': [[round(float(v), 1) for v in c]
                                 for c in sn['pier_centers']],
                'n_voxels': sn['n_voxels'],
                'n_points': sn['n_points'],
            },
            'vote': {'n_voxels': int(vs['n_voxels']),
                     'n_points': int(vs['n_points']),
                     'blocked_frames': self.blocked_frames,
                     'degraded_frames': self.degraded_frames},
            'assessment': {k: rep[k] for k in
                           ('n_points', 'n_disagree', 'agreement',
                            'boundary_ratio', 'uncovered_ratio',
                            'explained_ratio', 'n_clusters')},
            'refined': {k: int(ref[k]) for k in
                        ('n_voxels', 'n_covered', 'n_kept', 'n_changed')},
            'review_items': len(items),
            'fine_types': {int(k): v for k, v in fine_types.items()},
        }
        with open(os.path.join(out, 'live_stats.json'), 'w') as f:
            json.dump(stats, f, indent=2, ensure_ascii=False)

        print(format_assessment(rep))
        print(f'\n[live_monitor] 精化体素 {ref["n_voxels"]}，覆盖 {ref["n_covered"]}，'
              f'保留 {ref["n_kept"]}，修正 {ref["n_changed"]}')
        print(f'[live_monitor] 人工确认清单 {len(items)} 项 '
              f'(层界带/未覆盖/不可解释/未分类: '
              f'{sum(i["kind"] == "floor_band" for i in items)}/'
              f'{sum(i["kind"] == "uncovered" for i in items)}/'
              f'{sum(i["kind"] == "unexplained" for i in items)}/'
              f'{sum(i["kind"] == "unclassified" for i in items)})')
        print(f'[live_monitor] 输出目录 {out}')
        print(f'  精分构件: ' + ', '.join(f'{k}:{v}' for k, v in fine_types.items()))


def parse_args():
    p = argparse.ArgumentParser(description='M1–M4 在线监控（FAST_LIO /cloud_registered）')
    p.add_argument('--topic', default='/cloud_registered')
    p.add_argument('--out', default='/tmp/live_monitor_out')
    p.add_argument('--vote-voxel', type=float, default=0.3, dest='vote_voxel')
    p.add_argument('--snapshot-every', type=int, default=10, dest='snapshot_every')
    p.add_argument('--preview-sec', type=float, default=30.0, dest='preview_sec')
    p.add_argument('--qos-depth', type=int, default=1, dest='qos_depth',
                   help='订阅队列深度；1=只保留最新帧，避免监控自身处理慢时积压成批处理')
    p.add_argument('--max-frames', type=int, default=0, dest='max_frames')
    p.add_argument('--max-range', type=float, default=1000.0, dest='max_range',
                   help='坐标绝对值上限(m)，过滤 FAST_LIO 发散点；0=关闭')
    return p.parse_args()


def main():
    args = parse_args()
    rclpy.init()
    node = LiveMonitor(args)
    try:
        while rclpy.ok() and not node.exit_ready:
            rclpy.spin_once(node, timeout_sec=0.1)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.finalize()
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
