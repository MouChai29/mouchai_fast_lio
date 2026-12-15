#!/usr/bin/env python3
"""
M4 验证：自动精化 + 分歧区人工确认

方法:
  - 精化: 结束精分结果回灌在线投票体素（refine_preview），
          点级一致率应高于投票级，覆盖率接近全量
  - 清单: build_review_list 生成层界带/未覆盖区/不可解释区区域项，
          默认决策不改变精分结果
  - 确认: 模拟人工决策 set:<type> / reject，校验区域标签/构件表/变更点数；
          合成用例验证"新建构件 id"与非法决策报错
  - 输出: 精化预览 PCD + 点级最终着色 PCD 回读校验（点数/字段/颜色）
  - 交叉: 正桥 model_1210_5 精化覆盖率与确认清单

用法:
    python3 test_refine.py
"""
import os
import sys
import copy
import json
import time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from pcd_io import read_pcd, points_xyz
from colorize import TYPE_COLORS, NOISE_COLOR
from live_stats import (LiveStats, CoarseVoter, coarse_labels,
                        finalize_segmentation, assess_consistency,
                        format_assessment, build_review_list,
                        apply_confirmations, refine_preview,
                        write_class_pcd, _fine_to_coarse, _voxel_keys3,
                        COARSE_TYPES, COARSE_OTHER, BLOCKING_WARNINGS)

PCD_DIR = '/home/jetson/ws_ros2/src/FAST_LIO/PCD'
PCD_SKEW = os.path.join(PCD_DIR, 'model_1210_7.pcd')   # 斜桥
PCD_STRAIGHT = os.path.join(PCD_DIR, 'model_1210_5.pcd')          # 正桥

PREVIEW = '/tmp/live_refined_preview.pcd'
FINAL = '/tmp/live_final_segmented.pcd'
REVIEW_JSON = '/tmp/live_review_list.json'

PASS = 0
FAIL = 0

N_CHUNKS = 20
N_CHUNKS_STRAIGHT = 10

ACC_VOTE = 0.95        # 投票级粗分 vs 结束精分 点级一致率（评定基线）
COVERAGE_MIN = 0.95    # 精化体素覆盖率下限
REFINED_ACC_MIN = 0.98  # 精化后点级一致率
REFINED_GAIN = 0.002   # 精化一致率应高于投票级的最小增量
                       # （降级门控使投票满覆盖，投票基线提升后增量收窄）
REGION_KEEP_MIN = 0.5  # 未覆盖区聚簇保留点数占该组总点数的比例下限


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


def voxel_point_labels(voter, labels, pts):
    """把体素类别映射到点（未命中体素为 other）。"""
    keys = _voxel_keys3(pts, voter.voxel)
    pos = np.searchsorted(voter._keys, keys)
    pos_c = np.clip(pos, 0, len(voter._keys) - 1)
    hit = (pos < len(voter._keys)) & (voter._keys[pos_c] == keys)
    out = np.full(len(pts), COARSE_OTHER, dtype=int)
    out[hit] = labels[pos[hit]]
    return out, hit


def quant_color(c01):
    return tuple(int(v) for v in (np.asarray(c01) * 255).astype(int))


def code_of(c):
    return c[0] * 65536 + c[1] * 256 + c[2]


def read_colors(path, n):
    arr, info = read_pcd(path)
    check('回读点数一致', len(arr) == n, f'{len(arr)} vs {n}')
    check('字段 x y z rgb', info['fields'] == ['x', 'y', 'z', 'rgb'],
          str(info['fields']))
    packed = arr['rgb'].view(np.uint32)
    code = (((packed >> 16) & 255) * 65536 +
            ((packed >> 8) & 255) * 256 + (packed & 255))
    return code


def palette_codes():
    codes = {COARSE_OTHER: code_of(quant_color(NOISE_COLOR))}
    for k, t in COARSE_TYPES.items():
        codes[k] = code_of(quant_color(TYPE_COLORS[t]))
    return codes


def main():
    global PASS, FAIL
    print('=== M4 自动精化 + 分歧区人工确认验证 ===')

    arr, _ = read_pcd(PCD_SKEW)
    xyz = points_xyz(arr)
    print(f'\n[输入] {PCD_SKEW}: {len(xyz):,} 点')

    sn, voter, skipped = replay(xyz, N_CHUNKS, seed=0)
    print(f'[快照] n={sn["n_points"]:,} girder={sn["girder_bottom"]:.3f} '
          f'deck={sn["deck_floor"]:.3f} 墩={sn["pier_count"]} 跳过块={skipped}')
    t0 = time.time()
    labels, types = finalize_segmentation(xyz, sn)
    print(f'[精分] {time.time() - t0:.1f}s 构件数 {len(types)}')
    fine_pt = _fine_to_coarse(labels, types)
    coarse_vote = voter.labels_for(xyz)
    rep = assess_consistency(coarse_vote, labels, types, xyz, snap=sn)
    print(format_assessment(rep))
    check('评定一致率（基线）', rep['agreement'] >= ACC_VOTE,
          f'{rep["agreement"]:.3f} >= {ACC_VOTE}')

    # ---------- A. 自动精化预览 ----------
    print('\n[A] 自动精化预览（精分回灌投票体素）')
    t0 = time.time()
    ref = refine_preview(voter, xyz, labels, types)
    print(f'  refine {time.time() - t0:.1f}s  体素 {ref["n_voxels"]:,} '
          f'覆盖 {ref["n_covered"]:,} 保留 {ref["n_kept"]} '
          f'修正 {ref["n_changed"]:,}')
    check('体素覆盖率', ref['n_covered'] >= COVERAGE_MIN * ref['n_voxels'],
          f'{ref["n_covered"] / max(ref["n_voxels"], 1):.1%} >= {COVERAGE_MIN:.0%}')
    check('精化修正体素数 > 0', ref['n_changed'] > 0, f'{ref["n_changed"]}')
    check('精化标签取值合法',
          set(np.unique(ref['labels']).tolist()) <= {-1, 0, 1, 2, 3},
          str(np.unique(ref['labels']).tolist()))
    ref_pt, hit = voxel_point_labels(voter, ref['labels'], xyz)
    agree_ref = float((ref_pt[hit] == fine_pt[hit]).mean()) if hit.any() else 0.0
    agree_vote = rep['agreement']
    print(f'  点级一致率 投票 {agree_vote:.3f} -> 精化 {agree_ref:.3f}'
          f'（命中 {hit.mean():.1%}）')
    check('精化一致率不低于投票级 + 增量',
          agree_ref >= agree_vote + REFINED_GAIN,
          f'{agree_ref:.3f} >= {agree_vote:.3f} + {REFINED_GAIN}')
    check('精化一致率', agree_ref >= REFINED_ACC_MIN,
          f'{agree_ref:.3f} >= {REFINED_ACC_MIN}')
    written = write_class_pcd(PREVIEW, ref['centers'], ref['labels'])
    check('精化预览写入点数 = 体素数', written == ref['n_voxels'],
          f'written={written} voxels={ref["n_voxels"]}')
    code = read_colors(PREVIEW, written)
    pal = palette_codes()
    check('预览颜色全部来自量化调色板',
          bool(np.isin(code, np.array(sorted(pal.values()), dtype=np.uint32)).all()),
          f'唯一颜色 {len(np.unique(code))}')
    print(f'  精化预览文件: {PREVIEW}')

    # ---------- B. 人工确认清单 ----------
    print('\n[B] 分歧区人工确认清单')
    t0 = time.time()
    items = build_review_list(rep, xyz, coarse_vote, labels, types, snap=sn)
    print(f'  build {time.time() - t0:.1f}s  清单 {len(items)} 项')
    kinds = {it['kind'] for it in items}
    check('清单包含层界带', 'floor_band' in kinds, str(sorted(kinds)))
    check('清单包含粗分未覆盖区', 'uncovered' in kinds, str(sorted(kinds)))
    need = {'id', 'kind', 'n', 'pairs', 'bbox', 'center', 'suggest', 'decision'}
    check('清单项字段完整', all(need <= set(it) for it in items))
    check('清单编号连续升序',
          [it['id'] for it in items] == list(range(1, len(items) + 1)))
    check('清单按点数降序',
          all(items[i]['n'] >= items[i + 1]['n'] for i in range(len(items) - 1)))
    floor_items = [it for it in items if it['kind'] == 'floor_band']
    check('层界带整带一项且与评定一致',
          len(floor_items) == len(rep['groups']['floor'])
          and all(it['n'] == rep['groups']['floor'][it['floor']]['n']
                  for it in floor_items),
          f'{len(floor_items)} 项')
    unc_items = [it for it in items if it['kind'] == 'uncovered']
    unc_total = rep['groups']['uncovered']['n'] if rep['groups']['uncovered'] else 0
    unc_kept = sum(it['n'] for it in unc_items)
    check('未覆盖区聚簇保留占比',
          unc_kept >= REGION_KEEP_MIN * unc_total,
          f'{unc_kept}/{unc_total}')
    check('未覆盖区默认决策 accept',
          all(it['decision'] == 'accept' for it in unc_items))
    check('层界带默认决策 accept',
          all(it['decision'] == 'accept' for it in floor_items))
    unx_items = [it for it in items if it['kind'] == 'unexplained']
    check('不可解释区默认 keep / 建议复核',
          all(it['decision'] == 'keep' and it['suggest'] == 'review'
              for it in unx_items),
          f'{len(unx_items)} 项')
    with open(REVIEW_JSON, 'w', encoding='utf-8') as f:
        json.dump(items, f, indent=2, ensure_ascii=False)
    print(f'  清单(JSON): {REVIEW_JSON}')
    for it in items[:8]:
        x, y, z = it['center']
        extra = f" 层界={it['floor']}" if 'floor' in it else ''
        print(f'    #{it["id"]} {it["kind"]:12s} n={it["n"]:6d} '
              f'({x:7.1f}, {y:7.1f}, {z:5.2f}) {it["suggest"]:6s}'
              f'/{it["decision"]}{extra}')

    # ---------- C. 应用人工确认 ----------
    print('\n[C] 应用人工确认决策')
    lab_copy = labels.copy()
    lab0, typ0, ch0 = apply_confirmations(labels, types, xyz, items,
                                          coarse=coarse_vote, snap=sn)
    check('默认决策不改变结果',
          ch0 == 0 and np.array_equal(lab0, labels) and typ0 == types,
          f'changed={ch0}')
    check('输入标签未被修改', np.array_equal(labels, lab_copy))

    # 确认作用限定为分歧点：未覆盖区 bbox 贯穿全桥，仅按 bbox 会过度作用
    dis = coarse_vote != fine_pt
    floods = np.array([sn[k] for k in ('cap_floor', 'girder_bottom', 'deck_floor')])
    near = np.abs(xyz[:, 2][:, None] - floods[None, :]).min(1) <= 0.5
    unc_msk = dis & (coarse_vote == COARSE_OTHER) & (fine_pt >= 0)

    def region_mask(item):
        lo = np.asarray(item['bbox'][0])
        hi = np.asarray(item['bbox'][1])
        return np.all((xyz >= lo) & (xyz <= hi), axis=1) & unc_msk

    confirm = copy.deepcopy(items)
    c_unc = [it for it in confirm if it['kind'] == 'uncovered']
    set_item = max(c_unc, key=lambda it: it['n']) if c_unc else None
    if set_item is not None:
        set_item['decision'] = 'set:girder'
        lab1, typ1, ch1 = apply_confirmations(labels, types, xyz, confirm,
                                              coarse=coarse_vote, snap=sn)
        mask = region_mask(set_item)
        ids = np.unique(lab1[mask])
        check('set 后区域内分歧点均为 girder 构件',
              ids.size == 1 and typ1[int(ids[0])] == 'girder',
              f'ids={ids.tolist()} types={ {int(k): typ1[int(k)] for k in ids} }')
        check('set 变更点数 > 0', ch1 > 0, f'{ch1}')
        check('set 复用既有构件 id（不新建）',
              len(typ1) == len(types), f'{len(typ1)} vs {len(types)}')
        check('set 未波及区域外点',
              bool((lab1[~mask] == labels[~mask]).all()))
        # reject 同一区域（独立应用）
        rej = copy.deepcopy(c_unc)
        rej[0]['decision'] = 'reject'
        lab2, typ2, ch2 = apply_confirmations(labels, types, xyz, rej,
                                              coarse=coarse_vote, snap=sn)
        mask2 = region_mask(rej[0])
        check('reject 后区域内分歧点均为未分配',
              bool((lab2[mask2] == -1).all()), f'n={int(mask2.sum())}')
        check('reject 变更点数 > 0', ch2 > 0, f'{ch2}')
        check('reject 不改变构件表', typ2 == types)
        check('reject 未波及区域外点',
              bool((lab2[~mask2] == labels[~mask2]).all()))
    check('多决策顺序应用后输入仍未被修改',
          np.array_equal(labels, lab_copy))

    # 合成用例：无同类构件时新建 id
    spts = np.array([[0.0, 0, 0], [1.0, 0, 0], [10.0, 0, 0]], dtype=np.float32)
    slab = np.array([0, 0, -1], dtype=int)
    styp = {0: 'pier'}
    sitems = [{'bbox': [[9.0, -1.0, -1.0], [11.0, 1.0, 1.0]],
               'decision': 'set:cap'}]
    sl, st, sc = apply_confirmations(slab, styp, spts, sitems)
    check('set 无同类构件时新建 id',
          st.get(1) == 'cap' and sl[2] == 1 and sc == 1,
          f'types={st} labels={sl.tolist()} changed={sc}')
    try:
        apply_confirmations(slab, styp, spts,
                            [{'bbox': sitems[0]['bbox'], 'decision': 'set:bad'}])
        check('非法类型报错', False)
    except ValueError:
        check('非法类型报错', True)
    try:
        apply_confirmations(slab, styp, spts,
                            [{'bbox': sitems[0]['bbox'], 'decision': 'bogus'}])
        check('非法决策报错', False)
    except ValueError:
        check('非法决策报错', True)

    # ---------- D. 点级最终着色输出 ----------
    print('\n[D] 点级最终着色输出')
    final_pts, _hit2 = voxel_point_labels(voter, ref['labels'], xyz)
    written = write_class_pcd(FINAL, xyz, final_pts)
    check('最终着色写入点数 = 点云点数', written == len(xyz),
          f'{written} vs {len(xyz)}')
    code = read_colors(FINAL, written)
    pal = palette_codes()
    check('最终颜色全部来自量化调色板',
          bool(np.isin(code, np.array(sorted(pal.values()), dtype=np.uint32)).all()),
          f'唯一颜色 {len(np.unique(code))}')
    for k in range(4):
        nk = int((final_pts == k).sum())
        n_color = int((code == pal[k]).sum())
        check(f'{COARSE_TYPES[k]} 颜色点数与标签一致', nk == n_color,
              f'{nk} vs {n_color}')
    n_other = int((final_pts == COARSE_OTHER).sum())
    check('other 颜色点数与标签一致',
          n_other == int((code == pal[COARSE_OTHER]).sum()),
          f'{n_other}')
    print(f'  标签分布: ' + '，'.join(
        f'{COARSE_TYPES[k]} {int((final_pts == k).sum()):,}' for k in range(4)) +
        f'，other {n_other:,}')
    print(f'  最终着色文件: {FINAL}')

    # ---------- E. 正桥交叉 ----------
    print(f'\n[E] 正桥交叉 {PCD_STRAIGHT}')
    arr2, _ = read_pcd(PCD_STRAIGHT)
    xyz2 = points_xyz(arr2)
    sn2, voter2, skipped2 = replay(xyz2, N_CHUNKS_STRAIGHT, seed=1)
    labels2, types2 = finalize_segmentation(xyz2, sn2)
    coarse2 = voter2.labels_for(xyz2)
    rep2 = assess_consistency(coarse2, labels2, types2, xyz2, snap=sn2)
    ref2 = refine_preview(voter2, xyz2, labels2, types2)
    items2 = build_review_list(rep2, xyz2, coarse2, labels2, types2, snap=sn2)
    print(f'  输入 {len(xyz2):,} 点  投票一致率 {rep2["agreement"]:.3f}  '
          f'精化修正 {ref2["n_changed"]:,} 体素  清单 {len(items2)} 项')
    check('正桥精化覆盖率',
          ref2['n_covered'] >= COVERAGE_MIN * ref2['n_voxels'],
          f'{ref2["n_covered"] / max(ref2["n_voxels"], 1):.1%}')
    check('正桥精化有修正', ref2['n_changed'] > 0, f'{ref2["n_changed"]}')
    check('正桥确认清单非空', len(items2) >= 3, f'{len(items2)} 项')

    print(f'\n=== 结果: PASS={PASS} FAIL={FAIL} ===')
    return 0 if FAIL == 0 else 1


if __name__ == '__main__':
    sys.exit(main())
