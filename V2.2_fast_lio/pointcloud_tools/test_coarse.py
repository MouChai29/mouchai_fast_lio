#!/usr/bin/env python3
"""
M2 验证：在线 4 类粗分 + 体素投票预览

方法:
  - 参照: 对同一真实 PCD 跑批量分割（segment_bridge），点级标签作为真值
  - 回放: 分块流式输入（每块 = add_frame 帧摘要 + add_map 地图增量），
          无层界阻塞告警（BLOCKING_WARNINGS）即做粗分投票；
          sparse/few_piers 等弱统计量告警降级为低置信度，照常投票
  - 规则级: 最终快照层界 + coarse_labels(全量点) vs 批量标签
  - 投票级: CoarseVoter.labels_for(全量点) vs 批量标签（仅统计已投票体素内点）
  - 预览:  write_preview 写 RGB PCD 并回读校验点数/字段/颜色
  - 收敛:  50% 与 100% 进度的规则级精度对比
  - 交叉:  正桥 model_1210_5 快速回放（验证非斜桥泛化）

用法:
    python3 test_coarse.py
"""
import os
import sys
import time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from pcd_io import read_pcd, points_xyz
from segmentation import segment_bridge, _find_girder_and_deck_floors
from colorize import TYPE_COLORS, NOISE_COLOR
from live_stats import (LiveStats, CoarseVoter, coarse_labels,
                        COARSE_TYPES, COARSE_OTHER, BLOCKING_WARNINGS)

PCD_DIR = '/home/jetson/ws_ros2/src/FAST_LIO/PCD'
PCD_SKEW = os.path.join(PCD_DIR, 'model_1210_7.pcd')   # 斜桥
PCD_STRAIGHT = os.path.join(PCD_DIR, 'model_1210_5.pcd')          # 正桥
PREVIEW = '/tmp/live_coarse_preview.pcd'

TYPE_TO_CLS = {'pier': 0, 'cap': 1, 'girder': 2, 'deck': 3}

PASS = 0
FAIL = 0

N_CHUNKS = 20      # 斜桥回放分块数
N_CHUNKS_STRAIGHT = 10  # 正桥回放分块数

# 精度阈值（扫描覆盖完整时的粗分下限；粗分只用于预览/评定，不追最终精度）
ACC_MIN = 0.88          # 整体 accuracy（仅统计批量有效标签点）
REC_MIN = {0: 0.70, 1: 0.65, 2: 0.85, 3: 0.92}   # pier/cap/girder/deck recall
# 投票级阈值放宽：0.3m 体素跨层界混合 + 在线/批量层界 ~0.04m 差异，
# 边界体素按多数票必然产生少量类间混判（粗分仅用于预览/评定）
REC_MIN_VOTE = {0: 0.90, 1: 0.80, 2: 0.90, 3: 0.85}
ACC_MIN_MID = 0.80      # 50% 进度规则级整体 accuracy
ACC_VOTE_MARGIN = 0.03  # 投票级可比规则级略低（体素中心 vs 点级层带）


def check(name, cond, detail=''):
    global PASS, FAIL
    if cond:
        PASS += 1
        print(f'  [PASS] {name} {detail}')
    else:
        FAIL += 1
        print(f'  [FAIL] {name} {detail}')


def batch_reference(xyz):
    """批量分割参照：点级类别（-1=批量未分配）+ 墩数。"""
    deck_floor, girder_bottom = _find_girder_and_deck_floors(xyz[:, 2])
    labels, types = segment_bridge(xyz)
    cls = np.full(len(xyz), COARSE_OTHER, dtype=int)
    for k, t in types.items():
        if t in TYPE_TO_CLS:
            cls[labels == k] = TYPE_TO_CLS[t]
    return {
        'deck_floor': deck_floor,
        'girder_bottom': girder_bottom,
        'cap_floor': deck_floor - 2.7,
        'cls': cls,
        'pier_count': sum(1 for t in types.values() if t == 'pier'),
        'labels': labels, 'types': types,
    }


def replay(xyz, n_chunks, seed=0):
    """分块随机回放：稳定快照才投票。返回 (live, voter, 记录)。"""
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(xyz))
    chunks = np.array_split(xyz[order], n_chunks)
    live = LiveStats()
    voter = CoarseVoter(voxel=0.3)
    first_snap = None
    mid_snap = None
    skipped = []
    voted_blocks = 0
    t0 = time.time()
    for i, ch in enumerate(chunks):
        live.add_frame(ch)
        added = live.add_map(ch)
        sn = live.snapshot()
        if first_snap is None:
            first_snap = sn
        if i == max(1, n_chunks // 2) - 1:
            mid_snap = sn
        blocked = BLOCKING_WARNINGS & set(sn['warnings'])
        if blocked:
            skipped.append((i + 1, sorted(sn['warnings'])))
            continue
        voted_blocks += 1
        voted = voter.add(ch, coarse_labels(ch, sn))
        print(f'  [块 {i + 1:2d}/{n_chunks}] 新增 {added:6d} 点  '
              f'girder={sn["girder_bottom"]:.3f} deck={sn["deck_floor"]:.3f} '
              f'墩={sn["pier_count"]}  投票点 {voted:6d}  '
              f'体素累计 {voter.snapshot()["n_voxels"]:d}')
    elapsed = time.time() - t0
    return live, voter, {
        'first_snap': first_snap, 'mid_snap': mid_snap,
        'skipped': skipped, 'voted_blocks': voted_blocks,
        'elapsed': elapsed, 'n_chunks': n_chunks,
    }


def eval_cls(pred, ref, tag):
    """pred/ref 均为 -1..3 点级类别；只统计 ref>=0（批量有效标签）点。"""
    m = ref >= 0
    if not m.any():
        print(f'  {tag}: 无批量有效标签点')
        return 0.0, {}
    p, r = pred[m], ref[m]
    acc = float((p == r).mean())
    rows = {}
    for k in range(4):
        rk = r == k
        rec = float((p[rk] == k).mean()) if rk.any() else float('nan')
        prc = float(((p == k) & rk).sum()) / max(int((p == k).sum()), 1)
        rows[k] = (rec, prc, int(rk.sum()))
    print(f'  {tag}: overall acc={acc:.3f}  ({int(m.sum()):,} 点)')
    for k in range(4):
        rec, prc, n = rows[k]
        print(f'    {COARSE_TYPES[k]:6s} recall={rec:.3f} precision={prc:.3f} '
              f'真值点数={n:,}')
    print('    混淆矩阵(行=预测, 列=真值):')
    print('      pred\\ref ' + ' '.join(f'{COARSE_TYPES[k]:>7s}' for k in range(4)) + '    other')
    cm = np.zeros((4, 4), dtype=np.int64)
    for a in range(4):
        for b in range(4):
            cm[a, b] = int(((p == a) & (r == b)).sum())
    for a in range(4):
        print(f'      {COARSE_TYPES[a]:7s} ' +
              ' '.join(f'{cm[a, b]:7d}' for b in range(4)) +
              f' {int(((p == a) & (r < 0)).sum()):7d}')
    print(f'      other   ' + ' '.join(
        f'{int(((p < 0) & (r == b)).sum()):7d}' for b in range(4)))
    return acc, rows


def quant_color(c01):
    return tuple(int(v) for v in (np.asarray(c01) * 255).astype(int))


def test_preview(voter, path):
    print('\n[D] 预览 PCD')
    snap = voter.snapshot()
    n = snap['n_voxels']
    written = voter.write_preview(path)
    check('预览写入点数 = 体素数', written == n, f'written={written} voxels={n}')
    if written == 0:
        return
    arr, info = read_pcd(path)
    check('回读点数一致', len(arr) == n, f'{len(arr)} vs {n}')
    check('字段 x y z rgb', info['fields'] == ['x', 'y', 'z', 'rgb'],
          str(info['fields']))
    packed = arr['rgb'].view(np.uint32)
    code = (((packed >> 16) & 255) * 65536 +
            ((packed >> 8) & 255) * 256 + (packed & 255))
    exp = {quant_color(NOISE_COLOR)}
    for t in COARSE_TYPES.values():
        exp.add(quant_color(TYPE_COLORS[t]))
    exp_codes = np.array([c[0] * 65536 + c[1] * 256 + c[2] for c in exp],
                         dtype=np.uint32)
    check('颜色全部来自 5 个量化色', bool(np.isin(code, exp_codes).all()),
          f'唯一颜色 {len(np.unique(code))}')
    # 按体素键顺序对齐：抽查第一个 deck 体素
    labs = snap['labels']
    if (labs == 3).any():
        i0 = int(np.flatnonzero(labs == 3)[0])
        want = quant_color(TYPE_COLORS['deck'])
        got = (int((packed[i0] >> 16) & 255), int((packed[i0] >> 8) & 255),
               int(packed[i0] & 255))
        check('deck 体素颜色对齐', got == want, f'{got} vs {want}')
    counts = {COARSE_TYPES[k]: int((labs == k).sum()) for k in range(4)}
    print(f'  体素类别分布: {counts}  other={int((labs < 0).sum())}')
    print(f'  预览文件: {path}')


def main():
    global PASS, FAIL
    print('=== M2 在线 4 类粗分 + 体素投票预览验证 ===')

    # ---------- 斜桥 ----------
    arr, _ = read_pcd(PCD_SKEW)
    xyz = points_xyz(arr)
    print(f'\n[输入] {PCD_SKEW}: {len(xyz):,} 点')

    t0 = time.time()
    ref = batch_reference(xyz)
    print(f'[批量参照] {time.time() - t0:.1f}s  girder={ref["girder_bottom"]:.3f} '
          f'deck={ref["deck_floor"]:.3f} 墩={ref["pier_count"]}  '
          f'有效标签点={int((ref["cls"] >= 0).sum()):,}')

    print(f'\n[A] 流式回放（{N_CHUNKS} 块随机顺序，阻塞才跳过、降级仍投票）')
    live, voter, rec = replay(xyz, N_CHUNKS, seed=0)
    print(f'  回放耗时 {rec["elapsed"]:.1f}s  投票块 {rec["voted_blocks"]}/'
          f'{rec["n_chunks"]}  跳过阻塞块 {rec["skipped"]}')
    sn = live.snapshot()
    check('每块帧摘要计数', live.n_frames == N_CHUNKS, f'n_frames={live.n_frames}')
    check('首块稀疏告警', 'sparse' in rec['first_snap']['warnings'],
          str(rec['first_snap']['warnings']))
    check('降级告警不阻断投票',
          not (BLOCKING_WARNINGS & set(rec['first_snap']['warnings']))
          and rec['voted_blocks'] > 0,
          f'首块告警={sorted(rec["first_snap"]["warnings"])} '
          f'投票块={rec["voted_blocks"]}/{rec["n_chunks"]}')
    check('最终墩数一致', sn['pier_count'] == ref['pier_count'],
          f'{sn["pier_count"]} vs {ref["pier_count"]}')
    check('最终层界 girder 误差 <0.15m',
          abs(sn['girder_bottom'] - ref['girder_bottom']) < 0.15,
          f'{sn["girder_bottom"]:.3f} vs {ref["girder_bottom"]:.3f}')
    check('最终层界 deck 误差 <0.35m',
          abs(sn['deck_floor'] - ref['deck_floor']) < 0.35,
          f'{sn["deck_floor"]:.3f} vs {ref["deck_floor"]:.3f}')
    check('投票体素非空', voter.snapshot()['n_voxels'] > 0,
          f'n_voxels={voter.snapshot()["n_voxels"]}')

    # ---------- B. 规则级 ----------
    print('\n[B] 规则级：最终快照 + coarse_labels(全量点) vs 批量标签')
    lab_rule = coarse_labels(xyz, sn)
    acc_rule, rows_rule = eval_cls(lab_rule, ref['cls'], '规则级(100%)')
    check('规则级整体 accuracy', acc_rule >= ACC_MIN, f'{acc_rule:.3f} >= {ACC_MIN}')
    for k, rmin in REC_MIN.items():
        rec_k = rows_rule[k][0]
        check(f'{COARSE_TYPES[k]} recall', rec_k >= rmin,
              f'{rec_k:.3f} >= {rmin}')

    # ---------- C. 投票级 ----------
    print('\n[C] 投票级：CoarseVoter.labels_for(全量点) vs 批量标签')
    lab_vote = voter.labels_for(xyz)
    covered = lab_vote != COARSE_OTHER
    print(f'  投票覆盖点 {int(covered.sum()):,}/{len(xyz):,} '
          f'({covered.mean():.1%})')
    acc_vote, rows_vote = eval_cls(lab_vote, ref['cls'], '投票级(100%)')
    check('投票级整体 accuracy', acc_vote >= ACC_MIN - ACC_VOTE_MARGIN,
          f'{acc_vote:.3f} >= {ACC_MIN - ACC_VOTE_MARGIN:.3f}')
    for k, rmin in REC_MIN_VOTE.items():
        rec_k = rows_vote[k][0]
        check(f'{COARSE_TYPES[k]} 投票 recall', rec_k >= rmin,
              f'{rec_k:.3f} >= {rmin}')

    # ---------- D. 预览 ----------
    test_preview(voter, PREVIEW)

    # ---------- E. 50% vs 100% ----------
    print('\n[E] 收敛：50% 进度规则级 vs 100%')
    if rec['mid_snap'] is None:
        check('50% 快照存在', False)
    else:
        mid = rec['mid_snap']
        print(f'  50% 快照: n={mid["n_points"]:,} girder={mid["girder_bottom"]:.3f} '
              f'deck={mid["deck_floor"]:.3f} 墩={mid["pier_count"]} '
              f'告警={mid["warnings"]}')
        lab_mid = coarse_labels(xyz, mid)
        acc_mid, _ = eval_cls(lab_mid, ref['cls'], '规则级(50%)')
        check('50% 规则级 accuracy', acc_mid >= ACC_MIN_MID,
              f'{acc_mid:.3f} >= {ACC_MIN_MID}')
        check('100% 不劣于 50%（容差 0.02）', acc_rule >= acc_mid - 0.02,
              f'{acc_rule:.3f} vs {acc_mid:.3f}')

    # ---------- F. 正桥交叉 ----------
    print(f'\n[F] 正桥交叉验证 {PCD_STRAIGHT}（{N_CHUNKS_STRAIGHT} 块）')
    arr2, _ = read_pcd(PCD_STRAIGHT)
    xyz2 = points_xyz(arr2)
    ref2 = batch_reference(xyz2)
    print(f'  输入 {len(xyz2):,} 点  批量 girder={ref2["girder_bottom"]:.3f} '
          f'deck={ref2["deck_floor"]:.3f} 墩={ref2["pier_count"]}')
    live2, voter2, rec2 = replay(xyz2, N_CHUNKS_STRAIGHT, seed=1)
    sn2 = live2.snapshot()
    check('正桥墩数一致', sn2['pier_count'] == ref2['pier_count'],
          f'{sn2["pier_count"]} vs {ref2["pier_count"]}')
    check('正桥 girder 误差 <0.15m',
          abs(sn2['girder_bottom'] - ref2['girder_bottom']) < 0.15,
          f'{sn2["girder_bottom"]:.3f} vs {ref2["girder_bottom"]:.3f}')
    lab2 = coarse_labels(xyz2, sn2)
    acc2, rows2 = eval_cls(lab2, ref2['cls'], '正桥规则级(100%)')
    check('正桥规则级 accuracy', acc2 >= ACC_MIN, f'{acc2:.3f} >= {ACC_MIN}')
    for k, rmin in REC_MIN.items():
        rec_k = rows2[k][0]
        check(f'正桥 {COARSE_TYPES[k]} recall', rec_k >= rmin,
              f'{rec_k:.3f} >= {rmin}')
    lab2v = voter2.labels_for(xyz2)
    acc2v, rows2v = eval_cls(lab2v, ref2['cls'], '正桥投票级(100%)')
    check('正桥投票级 accuracy', acc2v >= ACC_MIN - ACC_VOTE_MARGIN,
          f'{acc2v:.3f} >= {ACC_MIN - ACC_VOTE_MARGIN:.3f}')
    for k, rmin in REC_MIN_VOTE.items():
        rec_k = rows2v[k][0]
        check(f'正桥 {COARSE_TYPES[k]} 投票 recall', rec_k >= rmin,
              f'{rec_k:.3f} >= {rmin}')

    print(f'\n=== 结果: PASS={PASS} FAIL={FAIL} ===')
    return 0 if FAIL == 0 else 1


if __name__ == '__main__':
    sys.exit(main())
