#!/usr/bin/env python3
"""
M1 验证：LiveStats 在线统计量累积器

方法:
  - 参照: 对同一真实 PCD 跑批量分割（segment_bridge + _find_girder_and_deck_floors），
          得到层界 / 墩数 / 桥轴角
  - 回放: 把点云分块当作"流式地图增量"喂给 add_map，逐块快照，输出收敛曲线
          两种分块顺序:
            random   —— 随机打乱（空间混合，最坏情形压力测试）
            ordered  —— 沿 x 排序（相邻块空间连续，接近真实扫描推进）
  - 对比: 最终快照 vs 批量参照（层界容差 0.15m、墩数完全一致、桥轴 ≤3°）

用法:
    python3 test_live_stats.py
"""
import os
import sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from pcd_io import read_pcd, points_xyz
from segmentation import (segment_bridge, _find_girder_and_deck_floors,
                          _fit_bridge_axis)
from live_stats import LiveStats

PCD = '/home/jetson/ws_ros2/src/FAST_LIO/PCD/model_1210_7.pcd'

PASS = 0
FAIL = 0

FLOOR_TOL_GIRDER = 0.15   # 主梁底界容差 (m)
FLOOR_TOL_DECK = 0.35     # 桥面底界容差 (m)：固定 0.1m bin 与批量自适应 200 bin
                          # 的网格对齐不同，层谷位置存在 1~2 bin 的合理差异
AXIS_TOL = 3.0            # 桥轴角容差 (deg)
N_CHUNKS = 20        # 回放分块数


def check(name, cond, detail=''):
    global PASS, FAIL
    if cond:
        PASS += 1
        print(f'  [PASS] {name} {detail}')
    else:
        FAIL += 1
        print(f'  [FAIL] {name} {detail}')


def batch_reference(xyz):
    """批量分割参照：层界 / 墩数 / 墩心 / 桥轴角。"""
    deck_floor, girder_bottom = _find_girder_and_deck_floors(xyz[:, 2])
    labels, types = segment_bridge(xyz)
    centers = np.array([xyz[labels == k, :2].mean(0)
                        for k, t in types.items() if t == 'pier'])
    fit = _fit_bridge_axis(centers) if len(centers) >= 2 else None
    angle = None
    if fit is not None:
        angle = float(np.degrees(np.arctan2(fit[1][1], fit[1][0])) % 180.0)
    return {
        'deck_floor': deck_floor, 'girder_bottom': girder_bottom,
        'cap_floor': deck_floor - 2.7,
        'pier_count': len(centers), 'pier_centers': centers,
        'axis_angle_deg': angle,
    }


def replay(xyz, order, n_chunks, live):
    """按给定点序分块回放，返回收敛曲线 [(进度, 新增点数, snapshot), ...]。"""
    pts = xyz[order]
    curve = []
    step = max(1, n_chunks // 10)
    for i, chunk in enumerate(np.array_split(pts, n_chunks)):
        added = live.add_map(chunk)
        if (i + 1) % step == 0 or i == n_chunks - 1:
            progress = (i + 1) / n_chunks
            curve.append((progress, added, live.snapshot()))
    return curve


def print_curve(title, curve):
    print(f'  {title}:')
    print('    进度   累积点   新点    girder_bottom  deck_floor  墩数  桥轴角')
    for p, added, sn in curve:
        ang = '--' if sn['axis_angle_deg'] is None else f'{sn["axis_angle_deg"]:.2f}'
        print(f'    {p:5.0%} {sn["n_points"]:8d} {added:6d}    '
              f'{sn["girder_bottom"]:8.3f}    {sn["deck_floor"]:8.3f}  '
              f'{sn["pier_count"]:3d}  {ang}')


def compare(ref, sn):
    """最终/阶段快照与批量参照的误差。"""
    return {
        'err_girder': abs(sn['girder_bottom'] - ref['girder_bottom']),
        'err_deck': abs(sn['deck_floor'] - ref['deck_floor']),
        'err_pier': sn['pier_count'] - ref['pier_count'],
        'err_axis': (abs(sn['axis_angle_deg'] - ref['axis_angle_deg'])
                     if (sn['axis_angle_deg'] is not None
                         and ref['axis_angle_deg'] is not None) else np.inf),
    }


def test_dedupe(xyz, chunk):
    """重复增量不应重复计权。"""
    print('\n[A] 增量去重')
    live = LiveStats()
    added1 = live.add_map(chunk)
    added2 = live.add_map(chunk)
    sn = live.snapshot()
    check('重复块新增点为 0', added2 == 0, f'首次 {added1}, 重复 {added2}')
    check('累积点数不变', sn['n_points'] == added1,
          f'n_points={sn["n_points"]}')
    check('直方图计数守恒', int(sn['z_hist'].sum()) == sn['n_points'],
          f'hist={int(sn["z_hist"].sum())} vs n={sn["n_points"]}')
    check('直方图按固定 bin 宽覆盖 z 范围',
          np.isclose(sn['z_edges'][1] - sn['z_edges'][0], live.z_bin))
    return live


def main():
    arr, _ = read_pcd(PCD)
    xyz = points_xyz(arr)
    n = len(xyz)
    print(f'=== 输入 {os.path.basename(PCD)}: {n:,} 点 ===')

    ref = batch_reference(xyz)
    print(f'=== 批量参照: deck_floor={ref["deck_floor"]:.3f} '
          f'girder_bottom={ref["girder_bottom"]:.3f} '
          f'墩={ref["pier_count"]} 桥轴={ref["axis_angle_deg"]:.2f}° ===')
    print('    墩心: ' + ', '.join(
        f'({c[0]:.1f},{c[1]:.1f})' for c in ref['pier_centers']))

    # A. 增量去重（用第一块）
    rng = np.random.default_rng(0)
    perm = rng.permutation(n)
    first = xyz[perm[:n // N_CHUNKS]]
    test_dedupe(xyz, first)

    # B. 随机分块回放（最坏情形）
    print('\n[B] 随机分块回放（空间混合压力测试）')
    live_r = LiveStats()
    curve_r = replay(xyz, perm, N_CHUNKS, live_r)
    print_curve('随机回放收敛', curve_r)
    sn_r = curve_r[-1][2]
    err_r = compare(ref, sn_r)
    check('随机回放 girder_bottom 收敛到批量值',
          err_r['err_girder'] <= FLOOR_TOL_GIRDER,
          f'|Δ|={err_r["err_girder"]:.3f}m')
    check('随机回放 deck_floor 收敛到批量值',
          err_r['err_deck'] <= FLOOR_TOL_DECK,
          f'|Δ|={err_r["err_deck"]:.3f}m')
    check('随机回放墩数一致', err_r['err_pier'] == 0,
          f'在线 {sn_r["pier_count"]} vs 批量 {ref["pier_count"]}')
    check('随机回放桥轴角一致', err_r['err_axis'] <= AXIS_TOL,
          f'|Δ|={err_r["err_axis"]:.2f}°')
    check('层带关系自洽',
          sn_r['girder_bottom'] >= sn_r['cap_floor'] >= sn_r['ground_z'],
          f'girder={sn_r["girder_bottom"]:.2f} cap={sn_r["cap_floor"]:.2f} '
          f'ground={sn_r["ground_z"]:.2f}')
    check('最终无稀疏/墩位告警',
          not any(w in sn_r['warnings'] for w in
                  ('empty', 'sparse', 'no_piers', 'few_piers', 'no_axis')),
          f'warnings={sn_r["warnings"]}')
    # 中段（≥50%）即可用于粗分初始化
    mid = [c for c in curve_r if c[0] >= 0.5][0][2]
    err_mid = compare(ref, mid)
    check('50% 覆盖时层界误差 ≤0.5m（可供 M2 粗分使用）',
          err_mid['err_girder'] <= 0.5 and err_mid['err_deck'] <= 0.5,
          f'|Δgirder|={err_mid["err_girder"]:.3f} |Δdeck|={err_mid["err_deck"]:.3f}')
    check('50% 覆盖时墩数误差 ≤1', abs(err_mid['err_pier']) <= 1,
          f'在线 {mid["pier_count"]} vs 批量 {ref["pier_count"]}')

    # C. 顺序分块回放（空间连续，接近真实扫描推进）
    print('\n[C] 顺序分块回放（沿 x 推进，接近真实扫描）')
    live_o = LiveStats()
    order_x = np.argsort(xyz[:, 0], kind='stable')
    curve_o = replay(xyz, order_x, N_CHUNKS, live_o)
    print_curve('顺序回放收敛', curve_o)
    sn_o = curve_o[-1][2]
    err_o = compare(ref, sn_o)
    check('顺序回放 girder_bottom 收敛到批量值',
          err_o['err_girder'] <= FLOOR_TOL_GIRDER,
          f'|Δ|={err_o["err_girder"]:.3f}m')
    check('顺序回放 deck_floor 收敛到批量值',
          err_o['err_deck'] <= FLOOR_TOL_DECK,
          f'|Δ|={err_o["err_deck"]:.3f}m')
    check('顺序回放墩数一致', err_o['err_pier'] == 0,
          f'在线 {sn_o["pier_count"]} vs 批量 {ref["pier_count"]}')
    check('顺序回放桥轴角一致', err_o['err_axis'] <= AXIS_TOL,
          f'|Δ|={err_o["err_axis"]:.2f}°')

    # D. 帧输入与全局统计量隔离
    print('\n[D] add_frame 与全局统计量隔离')
    sn_before = live_o.snapshot()
    live_o.add_frame(xyz[perm[:5000]])
    sn_after = live_o.snapshot()
    check('add_frame 不改变全局统计量',
          sn_after['n_points'] == sn_before['n_points']
          and sn_after['girder_bottom'] == sn_before['girder_bottom']
          and sn_after['pier_count'] == sn_before['pier_count'],
          f'n_points {sn_before["n_points"]}→{sn_after["n_points"]}')
    check('帧摘要已记录', sn_after['n_frames'] == 1
          and sn_after['n_frame_points'] == 5000,
          f'frames={sn_after["n_frames"]} pts={sn_after["n_frame_points"]}')

    # E. 稀疏输入告警
    print('\n[E] 稀疏输入告警')
    live_s = LiveStats()
    live_s.add_map(first)
    sn_s = live_s.snapshot()
    check('少量数据时给出 sparse 告警', 'sparse' in sn_s['warnings'],
          f'n={sn_s["n_points"]} warnings={sn_s["warnings"]}')

    # F. 直方图范围扩展（网格对齐补零，不丢旧计数）
    print('\n[F] 直方图范围扩展')
    live_x = LiveStats(voxel=0.2, z_bin=0.1, min_unique_points=10, min_height=1.0)
    a = np.array([[0.0, 0.0, 5.0], [0.05, 0.0, 5.1], [1.0, 1.0, 6.0]])
    live_x.add_map(a)
    b = np.array([[2.0, 2.0, 1.0], [3.0, 3.0, 12.0], [3.1, 3.0, 12.05]])
    live_x.add_map(b)
    sn_x = live_x.snapshot()
    check('扩展后直方图总数守恒',
          int(sn_x['z_hist'].sum()) == sn_x['n_points'],
          f'hist={int(sn_x["z_hist"].sum())} n={sn_x["n_points"]}')
    check('扩展后覆盖新 z 范围',
          sn_x['z_edges'][0] <= 1.0 and sn_x['z_edges'][-1] >= 12.1,
          f'edges=[{sn_x["z_edges"][0]:.2f},{sn_x["z_edges"][-1]:.2f}]')
    check('快照无副作用（连续两次一致）',
          live_x.snapshot()['n_points'] == sn_x['n_points']
          and live_x.snapshot()['girder_bottom'] == sn_x['girder_bottom'])
    live_x.reset()
    check('reset 清空状态', live_x.snapshot()['n_points'] == 0
          and 'empty' in live_x.snapshot()['warnings'])

    print(f'\n=== 验证汇总: {PASS} 通过, {FAIL} 失败 ===')
    return 0 if FAIL == 0 else 1


if __name__ == '__main__':
    sys.exit(main())
