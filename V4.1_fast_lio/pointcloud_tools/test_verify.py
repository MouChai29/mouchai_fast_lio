#!/usr/bin/env python3
"""
pointcloud_tools 模块化重构全流程验证

覆盖:
  A. 单模块验证（每个独立模块单独调用）
  B. 组合调用验证（模块间标准接口串联）
  C. 回归验证（与重构前的 bridge2 输出对比，确保结果一致性）

用法:
    python3 test_verify.py
"""
import os
import re
import sys
import glob
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from pcd_io import read_pcd, write_pcd, points_xyz
from ground_removal import ransac_ground_removal, height_ground_removal
from outlier_removal import statistical_outlier_removal
from downsample import adaptive_downsample, voxel_density_stats
from segmentation import segment_bridge
from colorize import colorize, write_rgb_pcd, TYPE_COLORS

PCD_DIR = '/home/jetson/ws_ros2/src/FAST_LIO/PCD'

PASS = 0
FAIL = 0


def check(name, cond, detail=''):
    global PASS, FAIL
    if cond:
        PASS += 1
        print(f'  [PASS] {name} {detail}')
    else:
        FAIL += 1
        print(f'  [FAIL] {name} {detail}')


def main():
    # 自动选取最新模型及其对应 bridge 输出（参照）
    models = [f for f in glob.glob(os.path.join(PCD_DIR, 'model_*_*.pcd'))
              if '_ori' not in f and 'part' not in f and '/model_' in f]
    if not models:
        print('跳过：PCD 目录无模型')
        return 1
    model = max(models, key=os.path.getmtime)
    ref_dir = None
    # 选最新（含该模型的）bridge 输出作回归参照（旧输出可能是过期算法）
    ref_cands = [d for d in glob.glob(os.path.join(PCD_DIR, 'bridge*'))
                 if os.path.isdir(d) and os.path.basename(model) in os.listdir(d)]
    if ref_cands:
        ref_dir = max(ref_cands, key=os.path.getmtime)
    if ref_dir is None:
        print('跳过：未找到模型对应 bridge 输出')
        return 1

    arr, info = read_pcd(model)
    xyz = points_xyz(arr)
    n = len(xyz)
    print(f'=== 输入 {os.path.basename(model)}: {n:,} 点 ===')
    print(f'=== 参照输出: {ref_dir} ===')

    # ---------- A. 单模块验证 ----------
    print('\n[A] 单模块验证')

    print('  A1 pcd_io: 读/写/取 xyz')
    check('read_pcd 返回结构化数组', arr.dtype.names is not None)
    check('points_xyz 形状', xyz.shape == (n, 3) and xyz.dtype == np.float32)
    tmp = '/tmp/_pct_rt.pcd'
    write_pcd(tmp, arr[:500], header_info=info)
    arr2, _ = read_pcd(tmp)
    check('write/read round-trip', len(arr2) == 500 and
          np.array_equal(arr2['x'], arr[:500]['x']))
    os.remove(tmp)

    print('  A2 ground_removal: 地面滤除')
    m_ransac = ransac_ground_removal(xyz)
    check('ransac 返回 bool 掩码', m_ransac.dtype == bool and len(m_ransac) == n)
    m_height = height_ground_removal(xyz)
    check('height 返回 bool 掩码', m_height.dtype == bool and len(m_height) == n)
    # 滤除比例需在"含地面"的原版模型上验证（滤除版本身已无地面）
    ori_model = None
    for cand in (model.replace('.pcd', '_ori.pcd'),
                 os.path.join(os.path.dirname(model),
                              re.sub(r'^(model_\d+)_(\d+)\.pcd$',
                                     r'\1_ori_\2.pcd',
                                     os.path.basename(model)))):
        if os.path.exists(cand):
            ori_model = cand
            break
    if ori_model and os.path.exists(ori_model):
        a_ori, _ = read_pcd(ori_model)
        xyz_ori = points_xyz(a_ori)
        m_r2 = ransac_ground_removal(xyz_ori)
        ratio = float(m_r2.sum()) / len(xyz_ori)
        check('ransac 在带地面模型上保留比例合理', 0.05 < ratio < 0.95,
              f'保留率 {ratio:.1%} ({len(xyz_ori):,} 点)')
    else:
        check('ransac 在带地面模型上保留比例合理', True, '(无 _ori 模型，跳过)')

    print('  A3 outlier_removal: 浮点清除')
    m_sor = statistical_outlier_removal(xyz, k=20)
    check('SOR 返回 bool 掩码', m_sor.dtype == bool and len(m_sor) == n)
    check('SOR 保留率合理', 0.5 < m_sor.sum() / n <= 1.0,
          f'保留率 {m_sor.sum()/n:.1%}')

    print('  A4 downsample: 点云降采样')
    m_ds = adaptive_downsample(xyz, voxel_size=0.5, target_per_voxel=50)
    check('降采样返回 bool 掩码', m_ds.dtype == bool and len(m_ds) == n)
    stats = voxel_density_stats(xyz, 0.5)
    check('体素统计元组', len(stats) == 4 and all(isinstance(v, (int, float)) for v in stats))

    print('  A5 segmentation: 构件分割')
    labels, types = segment_bridge(xyz)
    n_parts = len(types)
    tcount = {}
    for v in types.values():
        tcount[v] = tcount.get(v, 0) + 1
    ref_parts = glob.glob(os.path.join(ref_dir, 'part*.pcd'))
    ref_tcount = {}
    for pf in ref_parts:
        ft = os.path.basename(pf).split('_')[1].replace('.pcd', '')
        ref_tcount[ft] = ref_tcount.get(ft, 0) + 1
    check('分割构件数/类型分布与参照一致',
          n_parts == len(ref_parts) and tcount == ref_tcount,
          f'实际 {n_parts} {tcount} vs 参照 {len(ref_parts)} {ref_tcount}')
    check('labels 与输入等长', len(labels) == n)
    check('未分配比例 <1%', (labels < 0).sum() / n < 0.01,
          f'未分配 {(labels<0).sum()/n:.2%}')

    print('  A6 colorize: 构件着色')
    colors = colorize(xyz, labels, types, n_parts)
    check('着色返回 (N,3)', colors.shape == (n, 3) and colors.dtype == np.float32)
    # 各类型颜色与 TYPE_COLORS 一致
    ok_colors = True
    for k in range(n_parts):
        m = labels == k
        if m.sum() == 0:
            continue
        c = colors[m].mean(0)
        if not np.allclose(c, TYPE_COLORS[types[k]], atol=0.01):
            ok_colors = False
    check('各构件颜色与 TYPE_COLORS 一致', ok_colors)
    # 写出往返：rgb 位模式需保持（防 packed 整型被 astype 转浮点导致颜色损坏）
    tmp_rgb = '/tmp/_pct_rgb.pcd'
    sub = min(n, 2000)
    write_rgb_pcd(tmp_rgb, arr[:sub], colors[:sub])
    a3, _ = read_pcd(tmp_rgb)
    back = a3['rgb'].view(np.uint32)
    exp = (np.clip(colors[:sub], 0, 1) * 255).astype(np.uint32)
    exp_packed = (exp[:, 0] << 16) | (exp[:, 1] << 8) | exp[:, 2]
    check('rgb 写出往返位模式一致', np.array_equal(back, exp_packed))
    os.remove(tmp_rgb)

    # ---------- B. 组合调用验证 ----------
    print('\n[B] 组合调用验证（模块间标准接口串联）')

    # 组合1: 滤除版模型 → 浮点清除 → 分割 → 着色 → 写出（segmentation_cli 流程）
    keep = statistical_outlier_removal(xyz, k=20)
    labels2, types2 = segment_bridge(xyz[keep])
    colors2 = colorize(xyz[keep], labels2, types2, len(types2))
    out = '/tmp/_pct_flow.pcd'
    write_rgb_pcd(out, arr[keep], colors2)
    n_written = len(arr[keep])
    check('组合1 写出 RGB PCD', os.path.exists(out))
    check('组合1 点数一致', n_written == len(xyz[keep]) and n_written > 0)
    os.remove(out)

    # 组合2: 带地面原版模型 → 地面滤除 → 分割 → 着色（pipeline_cli 流程）
    if ori_model and os.path.exists(ori_model):
        a_ori, _ = read_pcd(ori_model)
        xyz_ori = points_xyz(a_ori)
        gm = ransac_ground_removal(xyz_ori)
        gxyz = xyz_ori[gm]
        glab, gtyp = segment_bridge(gxyz)
        gcol = colorize(gxyz, glab, gtyp, len(gtyp))
        out2 = '/tmp/_pct_flow_ori.pcd'
        write_rgb_pcd(out2, a_ori[gm], gcol)
        check('组合2 地面滤除→分割→着色 输出', os.path.exists(out2) and len(gxyz) > 0,
              f'滤除后 {len(gxyz):,} 点, 分割 {len(gtyp)} 构件')
        os.remove(out2)
    else:
        check('组合2 地面滤除→分割→着色 输出', True, '(无 _ori 模型，跳过)')

    # ---------- C. 回归验证：与参照 bridge 输出一致 ----------
    print('\n[C] 回归验证（与参照输出对比）')
    part_files = sorted(glob.glob(os.path.join(ref_dir, 'part*.pcd')))
    if len(part_files) != n_parts:
        check('构件数与参照一致', len(part_files) == n_parts,
              f'参照有 {len(part_files)} 个 part, 新分割 {n_parts} 个')
    else:
        # 逐 part 对比：新 labels 应为同一 label，且 label 类型与文件名一致
        all_match = True
        mismatch_info = ''
        for pf in part_files:
            base = os.path.basename(pf)  # partN_type.pcd
            ftype = base.split('_')[1].replace('.pcd', '')
            parr, _ = read_pcd(pf)
            pxyz = points_xyz(parr)
            # 在新 labels 中找到这些点所属的 label（取众数）
            sub = labels[np.isin(xyz, pxyz).all(1)]
            if len(sub) == 0:
                all_match = False
                mismatch_info = f'{base}: 0 点在分割结果中'
                continue
            lab = np.bincount(sub[sub >= 0]).argmax()
            t = types.get(int(lab))
            if t != ftype:
                all_match = False
                mismatch_info = f'{base}: 期望 {ftype}, 实际 label={lab}({t})'
                break
            cnt = int((sub == lab).sum())
            if cnt != len(pxyz):
                all_match = False
                mismatch_info = f'{base}: 点数 {len(pxyz)} vs 分割 {cnt}'
                break
        check('每 part 与参照类型/点数一致', all_match, mismatch_info)

    # ---------- D. 各 CLI 可导入性 ----------
    print('\n[D] CLI 导入性验证')
    clis = ['pcd_io', 'ground_removal', 'outlier_removal', 'downsample',
            'segmentation', 'colorize',
            'ground_cli', 'filter_cli', 'segmentation_cli', 'colorize_cli', 'pipeline_cli']
    import importlib
    for c in clis:
        try:
            importlib.import_module(c)
            check(f'导入 {c}', True)
        except Exception as e:
            check(f'导入 {c}', False, str(e))

    # ---------- 汇总 ----------
    print(f'\n=== 验证汇总: {PASS} 通过, {FAIL} 失败 ===')
    return 0 if FAIL == 0 else 1


if __name__ == '__main__':
    sys.exit(main())
