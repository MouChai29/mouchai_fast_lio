#!/usr/bin/env python3
"""
离线模型自检（cross_model_check）：对一份已保存的 FAST_LIO 地图做
"在线链路等价"的粗分/精分评定，用于复飞前回归检查。

判定口径:
  - 层界/墩位：把模型点云分成 N 个块（模拟流式累积），用 LiveStats 累积后出快照
  - 粗分：块内首访新点按快照层界投票；结束用 voter.labels_for 给全模型点查票
  - 精分：用快照层界初始化 segment_bridge；另跑一次默认层界作批量参考
  - 评定：assess_consistency（与 live_monitor.finalize 同一套）

注意: 模型已按位置顺序保存，"分块回放"不具备真实飞行的时间顺序，
层界/一致率只作回归对比；真实在线质量以 live_monitor 实飞输出为准。

用法:
    python3 cross_model_check.py model_1214_1.pcd           # 自动在 FAST_LIO/PCD 下找
    python3 cross_model_check.py --chunks 20 model_1214_1.pcd
"""
import argparse
import os
import glob
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from pcd_io import read_pcd, points_xyz
from segmentation import segment_bridge
from live_stats import (LiveStats, CoarseVoter, coarse_labels, snapshot_status,
                        finalize_segmentation, assess_consistency,
                        format_assessment, build_review_list, _fine_to_coarse)


def resolve_model(name):
    """模型名/路径解析：先按原样，再在 FAST_LIO/PCD 下找（含 bridgeN/ 运行文件夹）。"""
    if os.path.exists(name):
        return name
    root = os.path.expanduser('~/ws_ros2/src/FAST_LIO/PCD')
    base = os.path.basename(name)
    cand = os.path.join(root, base)
    if os.path.exists(cand):
        return cand
    hits = glob.glob(os.path.join(root, '**', base), recursive=True)
    if hits:
        return hits[0]
    raise SystemExit(f'找不到模型: {name}（也试过 {cand}）')


def type_counts(types):
    out = {}
    for t in types.values():
        out[t] = out.get(t, 0) + 1
    return ' '.join(f'{t}={n}' for t, n in sorted(out.items()))


def main():
    ap = argparse.ArgumentParser(description='离线模型自检（粗分/精分一致性）')
    ap.add_argument('model', help='PCD 模型路径或 FAST_LIO/PCD 下的文件名')
    ap.add_argument('--chunks', type=int, default=20, help='回放块数')
    ap.add_argument('--vote-voxel', type=float, default=0.3, dest='vote_voxel')
    args = ap.parse_args()

    path = resolve_model(args.model)
    t0 = time.time()
    arr, info = read_pcd(path)
    pts = points_xyz(arr)
    print(f'[模型] {path}')
    print(f'  点数 {len(pts):,}  字段 {" ".join(info["fields"])}')
    print(f'  bbox  {np.round(pts.min(0), 2)} .. {np.round(pts.max(0), 2)}')

    # ori 模型在 FAST_LIO（C++）侧已滤地面，此处不再二次滤地
    # （二次 ransac 会把墙式墩当垂直平面整块删除）

    # ---------- 1. 分块回放：快照 + 首访投票 ----------
    live = LiveStats()
    voter = CoarseVoter(voxel=args.vote_voxel)
    rng = np.random.default_rng(0)
    chunks = np.array_split(pts[rng.permutation(len(pts))], args.chunks)
    blocked = 0
    for i, ch in enumerate(chunks, 1):
        live.add_frame(ch)
        added, new = live.add_map(ch, return_new=True)
        sn = live.snapshot()
        st = snapshot_status(sn['warnings'])
        if st == 'blocked':
            blocked += 1
        else:
            voter.add(new, coarse_labels(new, sn))
        if i in (1, args.chunks // 2, args.chunks):
            print(f'  [块 {i:2d}/{args.chunks}] 新点 {added:6d}  '
                  f'girder={sn["girder_bottom"]:.2f} deck={sn["deck_floor"]:.2f} '
                  f'墩={sn["pier_count"]} warn={",".join(sn["warnings"]) or "-"}')

    sn = live.snapshot()
    print(f'\n[快照] girder={sn["girder_bottom"]:.2f} deck={sn["deck_floor"]:.2f} '
          f'cap={sn["cap_floor"]:.2f} 墩={sn["pier_count"]} '
          f'体素={sn["n_voxels"]} 首访点={sn["n_points"]} '
          f'warn={",".join(sn["warnings"]) or "-"} 阻断块={blocked}')
    if sn.get('pier_centers') is not None and len(sn['pier_centers']):
        for c, r in zip(sn['pier_centers'], sn['pier_radii']):
            print(f'  墩心 ({c[0]:6.1f},{c[1]:6.1f})  r={r:.1f}')
    vs = voter.snapshot()
    print(f'[投票] 体素={vs["n_voxels"]} 点位={vs["n_points"]} '
          f'置信度中位数={np.median(vs["confidence"]) if vs["n_voxels"] else 0:.2f}')

    # ---------- 2. 精分（快照层界）+ 评定 ----------
    fine_labels, fine_types = finalize_segmentation(pts, sn)
    print(f'[精分] 构件 {len(fine_types)} 个: {type_counts(fine_types)}')

    coarse_vote = voter.labels_for(pts)
    rep_vote = assess_consistency(coarse_vote, fine_labels, fine_types, pts, snap=sn)
    print('\n[评定-在线投票粗分]')
    print(format_assessment(rep_vote))
    hit = float((coarse_vote != -1).mean()) if len(pts) else 0.0
    print(f'  投票命中率 {hit:.3f}')

    # 规则粗分（用最终快照直接计算）作为对照：剔除冻结票/命中率影响
    coarse_rule = coarse_labels(pts, sn)
    rep_rule = assess_consistency(coarse_rule, fine_labels, fine_types, pts, snap=sn)
    br = rep_rule['boundary_ratio']
    ur = rep_rule['uncovered_ratio']
    print(f'\n[评定-最终快照规则粗分] 一致性 {rep_rule["agreement"]:.3f} '
          f'(层界带 {"-" if br is None else f"{br:.1%}"} / 未覆盖 '
          f'{"-" if ur is None else f"{ur:.1%}"})')

    # ---------- 3. 默认批量分割参考（不做层界注入） ----------
    t1 = time.time()
    labels_def, types_def = segment_bridge(pts)
    agree_def = float((_fine_to_coarse(labels_def, types_def)
                       == _fine_to_coarse(fine_labels, fine_types)).mean())
    print(f'\n[参考-默认层界批量] 构件 {len(types_def)} 个: {type_counts(types_def)}'
          f'  与快照层界精分一致 {agree_def:.3f}')

    items = build_review_list(rep_vote, pts, coarse_vote, fine_labels,
                              fine_types, snap=sn)
    print(f'\n[清单] {len(items)} 项 (层界带/未覆盖/不可解释/未分类: '
          f'{sum(i["kind"] == "floor_band" for i in items)}/'
          f'{sum(i["kind"] == "uncovered" for i in items)}/'
          f'{sum(i["kind"] == "unexplained" for i in items)}/'
          f'{sum(i["kind"] == "unclassified" for i in items)})')
    print(f'耗时 {time.time() - t0:.1f}s（默认批量 {time.time() - t1:.1f}s）')


if __name__ == '__main__':
    main()
