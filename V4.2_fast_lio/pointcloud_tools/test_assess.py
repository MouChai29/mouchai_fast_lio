#!/usr/bin/env python3
"""
M3 验证：扫描结束评定

方法:
  - 精分初始化: 用 M2 最终快照层界调用 finalize_segmentation，
                 与默认 segment_bridge 对比（同层界注入路径一致性）
  - 一致性评定: 在线粗分（投票级/规则级） vs 结束精分，
                 assess_consistency 输出一致率、混淆矩阵、分歧簇
  - 分歧定位:   校验分歧是否集中在层界带 / 粗分未覆盖区
  - 交叉:       正桥 model_1210_5 结束精分 + 评定

用法:
    python3 test_assess.py
"""
import os
import sys
import json
import time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from pcd_io import read_pcd, points_xyz
from live_stats import (LiveStats, CoarseVoter, coarse_labels,
                        finalize_segmentation, assess_consistency,
                        format_assessment, _fine_to_coarse,
                        COARSE_OTHER, COARSE_TYPES, BLOCKING_WARNINGS)
from segmentation import segment_bridge

PCD_DIR = '/home/jetson/ws_ros2/src/FAST_LIO/PCD'
PCD_SKEW = os.path.join(PCD_DIR, 'model_1210_7.pcd')
PCD_STRAIGHT = os.path.join(PCD_DIR, 'model_1210_5.pcd')

PASS = 0
FAIL = 0

N_CHUNKS = 20
N_CHUNKS_STRAIGHT = 10

FINALIZE_CONSIST = 0.97   # finalize(快照层界) vs 默认批量 点级一致率
ACC_VOTE = 0.95           # 投票级粗分 vs 结束精分 点级一致率
ACC_RULE = 0.98           # 规则级粗分 vs 结束精分 点级一致率
ACC_STRAIGHT = 0.97       # 正桥投票级一致率
EXPLAINED_MIN = 0.85      # 分歧可解释占比（层界带 ∪ 粗分未覆盖）


def check(name, cond, detail=''):
    global PASS, FAIL
    if cond:
        PASS += 1
        print(f'  [PASS] {name} {detail}')
    else:
        FAIL += 1
        print(f'  [FAIL] {name} {detail}')


def replay(xyz, n_chunks, seed=0):
    """分块随机回放，仅层界阻塞告警跳过；返回最终快照 + 投票器。"""
    rng = np.random.default_rng(seed)
    chunks = np.array_split(xyz[rng.permutation(len(xyz))], n_chunks)
    live = LiveStats()
    voter = CoarseVoter(voxel=0.3)
    skipped = 0
    for ch in chunks:
        live.add_frame(ch)
        live.add_map(ch)
        sn = live.snapshot()
        if BLOCKING_WARNINGS & set(sn['warnings']):
            skipped += 1
            continue
        voter.add(ch, coarse_labels(ch, sn))
    return live.snapshot(), voter, skipped


def type_counts(types):
    out = {}
    for t in types.values():
        out[t] = out.get(t, 0) + 1
    return out


def main():
    global PASS, FAIL
    print('=== M3 扫描结束评定验证 ===')

    arr, _ = read_pcd(PCD_SKEW)
    xyz = points_xyz(arr)
    print(f'\n[输入] {PCD_SKEW}: {len(xyz):,} 点')

    sn, voter, skipped = replay(xyz, N_CHUNKS, seed=0)
    print(f'[快照] n={sn["n_points"]:,} girder={sn["girder_bottom"]:.3f} '
          f'deck={sn["deck_floor"]:.3f} cap={sn["cap_floor"]:.3f} '
          f'墩={sn["pier_count"]} 跳过块={skipped}')

    # ---------- A. 快照层界初始化精分 ----------
    print('\n[A] 结束精分（快照层界初始化）')
    t0 = time.time()
    labels, types = finalize_segmentation(xyz, sn)
    t_fin = time.time() - t0
    print(f'  finalize {t_fin:.1f}s  构件数 {len(types)} {type_counts(types)}')
    check('精分构件类型齐全',
          set(types.values()) == {'pier', 'cap', 'girder', 'deck'},
          str(type_counts(types)))
    check('精分墩数 = 快照墩数',
          type_counts(types).get('pier', 0) == sn['pier_count'],
          f'{type_counts(types).get("pier", 0)} vs {sn["pier_count"]}')
    # 层界注入生效：与显式 floors 调用完全一致
    lab_chk, typ_chk = segment_bridge(
        xyz, floors=(sn['deck_floor'], sn['girder_bottom']))
    check('floors 注入路径一致',
          np.array_equal(labels, lab_chk) and types == typ_chk)
    # 与默认批量（重新检测层界）对比：比较点级类别（构件 id 编号顺序可能不同）
    t0 = time.time()
    labels_def, types_def = segment_bridge(xyz)
    t_def = time.time() - t0
    cls_fin = _fine_to_coarse(labels, types)
    cls_def = _fine_to_coarse(labels_def, types_def)
    agree_def = float((cls_fin == cls_def).mean())
    print(f'  默认批量 {t_def:.1f}s  与 finalize 点级类别一致率 {agree_def:.3f}')
    check('finalize vs 默认批量一致率', agree_def >= FINALIZE_CONSIST,
          f'{agree_def:.3f} >= {FINALIZE_CONSIST}')

    # ---------- B. 投票级粗分 vs 结束精分 ----------
    print('\n[B] 一致性评定：在线投票级粗分 vs 结束精分')
    coarse_vote = voter.labels_for(xyz)
    rep_vote = assess_consistency(coarse_vote, labels, types, xyz, snap=sn)
    print(format_assessment(rep_vote))
    check('投票级一致率', rep_vote['agreement'] >= ACC_VOTE,
          f'{rep_vote["agreement"]:.3f} >= {ACC_VOTE}')
    for t, pc in rep_vote['per_class'].items():
        check(f'{t} 一致率', pc['rate'] >= 0.85, f'{pc["rate"]:.3f} >= 0.85')
    cm_sum = int(sum(sum(row) for row in rep_vote['confusion']))
    check('混淆矩阵总和 = 精分有效点',
          cm_sum == int((labels >= 0).sum()),
          f'{cm_sum} vs {int((labels >= 0).sum())}')
    rep_path = '/tmp/live_assessment_bridge4.json'
    with open(rep_path, 'w', encoding='utf-8') as f:
        json.dump(rep_vote, f, indent=2, ensure_ascii=False)
    print(f'  评定报告(JSON): {rep_path}')

    # ---------- C. 分歧区定位 ----------
    print('\n[C] 分歧原因分组与定位')
    check('层界带分歧按层界分组', len(rep_vote['groups']['floor']) >= 2,
          f'分组={list(rep_vote["groups"]["floor"])}')
    g_unc = rep_vote['groups']['uncovered']
    check('粗分未覆盖区已定位',
          g_unc is not None and g_unc['n'] > 0 and g_unc['bbox'] is not None,
          f'n={g_unc["n"] if g_unc else 0}')
    g_unx = rep_vote['groups']['unexplained']
    ratio_unx = (g_unx['n'] / max(rep_vote['n_disagree'], 1)) if g_unx else 0.0
    check('不可解释分歧占比 <1%', ratio_unx < 0.01,
          f'{ratio_unx:.1%}')
    check('分歧可解释占比（层界带∪未覆盖）',
          rep_vote['explained_ratio'] >= EXPLAINED_MIN,
          f'{rep_vote["explained_ratio"]:.1%} >= {EXPLAINED_MIN:.0%}')

    # ---------- D. 规则级粗分评定（上限参照） ----------
    print('\n[D] 规则级粗分 vs 结束精分（对照）')
    rep_rule = assess_consistency(coarse_labels(xyz, sn), labels, types, xyz,
                                  snap=sn)
    print(f'  规则级一致率 {rep_rule["agreement"]:.3f}  '
          f'分歧 {rep_rule["n_disagree"]:,} 点  '
          f'可解释 {rep_rule["explained_ratio"]:.1%}')
    check('规则级一致率', rep_rule['agreement'] >= ACC_RULE,
          f'{rep_rule["agreement"]:.3f} >= {ACC_RULE}')
    check('规则级不低于投票级（粒度更细）',
          rep_rule['agreement'] >= rep_vote['agreement'] - 0.01,
          f'{rep_rule["agreement"]:.3f} vs {rep_vote["agreement"]:.3f}')

    # ---------- E. 正桥交叉 ----------
    print(f'\n[E] 正桥 {PCD_STRAIGHT}')
    arr2, _ = read_pcd(PCD_STRAIGHT)
    xyz2 = points_xyz(arr2)
    sn2, voter2, skipped2 = replay(xyz2, N_CHUNKS_STRAIGHT, seed=1)
    labels2, types2 = finalize_segmentation(xyz2, sn2)
    rep2 = assess_consistency(voter2.labels_for(xyz2), labels2, types2, xyz2,
                              snap=sn2)
    print(f'  输入 {len(xyz2):,} 点  快照墩={sn2["pier_count"]} '
          f'跳过块={skipped2}  精分 {type_counts(types2)}')
    print(f'  投票级一致率 {rep2["agreement"]:.3f}  '
          f'可解释 {rep2["explained_ratio"]:.1%}  分歧簇 {rep2["n_clusters"]}')
    check('正桥一致率', rep2['agreement'] >= ACC_STRAIGHT,
          f'{rep2["agreement"]:.3f} >= {ACC_STRAIGHT}')
    check('正桥精分墩数 = 快照', type_counts(types2).get('pier', 0) == sn2['pier_count'],
          f'{type_counts(types2).get("pier", 0)} vs {sn2["pier_count"]}')

    print(f'\n=== 结果: PASS={PASS} FAIL={FAIL} ===')
    return 0 if FAIL == 0 else 1


if __name__ == '__main__':
    sys.exit(main())
