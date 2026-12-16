#!/usr/bin/env python3
"""
桥梁粗分割主流程（自动触发版）

流程:
  1. 扫描 PCD 目录，取最新保存的 model_MMDD_N.pcd（滤除地面版）为输入
  2. 找到下一个可用输出文件夹 bridgeN（N 递增）
  3. 执行分割 → 输出 part1.pcd、part2.pcd ... 到 bridgeN/
  4. 复制两个完整桥梁模型到 bridgeN/（原版 + 滤除地面版，保持原命名）
  5. 生成可视化（各构件不同颜色）
  6. 验证输出结构完整性、命名规范性

用法:
    python3 segmentation_cli.py                    # 自动找最新模型
    python3 segmentation_cli.py <model_base>       # 指定模型基名（如 model_1209_1）
"""
import os
import sys
import glob
import json
import re
import shutil
import time
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pcd_io import read_pcd, write_pcd, points_xyz
from segmentation import segment_bridge
from ground_removal import ransac_ground_removal
from colorize import colorize, write_rgb_pcd, colored_output_name
from live_stats import (CoarseVoter, finalize_segmentation, assess_consistency,
                        build_review_list, refine_preview,
                        format_assessment, write_class_pcd)

# 构件类型 → 颜色
TYPE_COLORS = {
    'deck':   np.array([0.85, 0.10, 0.10]),
    'pier':   np.array([0.10, 0.35, 0.90]),
    'girder': np.array([0.10, 0.70, 0.25]),
    'cap':    np.array([0.95, 0.60, 0.10]),
}

def _resolve_pcd_dir():
    """PCD 根目录：环境变量 FAST_LIO_PCD_DIR 优先，否则按仓库布局推导
    （pointcloud_tools 与 FAST_LIO/fast_lio 同级，其下 PCD/）"""
    env = os.environ.get('FAST_LIO_PCD_DIR')
    if env:
        return env
    here = os.path.dirname(os.path.abspath(__file__))
    parent = os.path.dirname(here)
    for pkg in ('fast_lio', 'FAST_LIO'):
        cand = os.path.join(parent, pkg, 'PCD')
        if os.path.isdir(cand):
            return cand
    return os.path.join(parent, 'FAST_LIO', 'PCD')


PCD_DIR = _resolve_pcd_dir()


def find_latest_model():
    """扫描 PCD 目录（含 bridgeN/ 运行文件夹）找最新 model_MMDD_N.pcd"""
    files = glob.glob(os.path.join(PCD_DIR, '**', 'model_*_*.pcd'), recursive=True)
    # 排除 _ori / part / 着色派生产物
    cands = [f for f in files
             if '_ori' not in os.path.basename(f) and 'part' not in f
             and '_segmented' not in f
             and re.match(r'^model_\d+_\d+\.pcd$', os.path.basename(f))]
    if not cands:
        return None
    # 按 mtime 最新
    cands.sort(key=os.path.getmtime, reverse=True)
    return cands[0]


def derive_ori_path(model_path):
    """model_MMDD_N.pcd → model_MMDD_ori_N.pcd（兼容 model_MMDD_N_ori.pcd）。"""
    base = model_path[:-4] if model_path.endswith('.pcd') else model_path
    p = base + '_ori.pcd'
    if os.path.exists(p):
        return p
    m = re.match(r'^(.*/)?(model_\d+)_(\d+)$', base)
    if m:
        alt = f'{m.group(1) or ""}{m.group(2)}_ori_{m.group(3)}.pcd'
        if os.path.exists(alt):
            return alt
    return None


def save_preview_png(path, xyz, labels, types):
    """三视图构件分色图 + 图例（同类统一色、异类区分）。"""
    n_parts = len(types)
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    views = [('XY top view', 0, 1), ('XZ side view', 0, 2), ('YZ side view', 1, 2)]
    for ax, (title, i, j) in zip(axes, views):
        for k in range(n_parts):
            mask = labels == k
            pts = xyz[mask]
            if len(pts) == 0:
                continue
            ax.scatter(pts[:, i], pts[:, j], s=0.5,
                       c=[TYPE_COLORS[types.get(k, 'cap')]],
                       label=f'part{k + 1}_{types.get(k, "cap")}')
        ax.set_xlabel('XYZ'[i]); ax.set_ylabel('XYZ'[j])
        ax.set_title(title)
        ax.set_aspect('equal', adjustable='box')
    handles, legend_labels = axes[0].get_legend_handles_labels()
    if n_parts <= 12:
        fig.legend(handles, legend_labels, loc='lower center', ncol=min(n_parts, 6),
                   fontsize=8, markerscale=6)
    plt.tight_layout(rect=[0, 0.08, 1, 1])
    plt.savefig(path, dpi=100)
    plt.close()


def next_output_dir():
    """找下一个 bridgeN 文件夹"""
    existing = [d for d in os.listdir(PCD_DIR)
                if re.match(r'^bridge\d+$', d) and os.path.isdir(os.path.join(PCD_DIR, d))]
    max_n = 0
    for d in existing:
        n = int(re.match(r'^bridge(\d+)$', d).group(1))
        max_n = max(max_n, n)
    return os.path.join(PCD_DIR, f'bridge{max_n + 1}')


def model_in_bridge_dir(model_path):
    """
    C++ 建图已按历史约定把模型直接存进 PCD/bridgeN/：
    模型位于该目录时返回目录路径（就地输出，不新建 bridgeN+1、不复制模型）
    """
    parent = os.path.dirname(os.path.abspath(model_path))
    if os.path.dirname(parent) == PCD_DIR and re.match(r'^bridge\d+$', os.path.basename(parent)):
        return parent
    return None


def emit_live(argv):
    """
    C++ live_seg 结束段（M5）：读 C++ sidecar → 精分 / 一致性评定 / 人工确认清单。
    不产出 bridgeN（避免与原自动流程重复）；两个完整模型就地覆盖为构件着色版。
    """
    import argparse
    ap = argparse.ArgumentParser(prog='segmentation_cli.py --emit-live')
    ap.add_argument('--emit-live', action='store_true')
    ap.add_argument('--model', required=True, help='已滤地的 model_*.pcd（= save_cloud）')
    ap.add_argument('--out-dir', required=True)
    ap.add_argument('--snapshot', required=True, help='live_snapshot.json')
    ap.add_argument('--coarse-labels', default='', help='live_coarse_labels.npy')
    ap.add_argument('--vote-keys', default='', help='live_vote_keys.npy')
    ap.add_argument('--vote-counts', default='', help='live_vote_counts.npy')
    ap.add_argument('--vote-voxel', type=float, default=0.3)
    a = ap.parse_args(argv)

    t0 = time.time()
    out = a.out_dir
    os.makedirs(out, exist_ok=True)
    with open(a.snapshot) as f:
        live = json.load(f)

    arr, info = read_pcd(a.model)
    points = points_xyz(arr).astype(np.float32)
    n0 = len(points)
    print(f'[live] 输入(已滤地) {n0:,} 点 | 帧 {live.get("n_frames", 0)} | '
          f'告警 {live.get("warnings") or "-"}')
    if n0 == 0:
        print('[live] 空模型，跳过精分')
        return

    # 投票器：复用 C++ 导出的体素键/票数（keys 已升序）
    voter = CoarseVoter(voxel=a.vote_voxel)
    if (a.vote_keys and a.vote_counts
            and os.path.exists(a.vote_keys) and os.path.exists(a.vote_counts)):
        voter._keys = np.load(a.vote_keys).astype(np.int64)
        voter._votes = np.load(a.vote_counts).astype(np.int32)
        vote_meta = live.get('vote') or {}
        voter.n_frames = int(vote_meta.get('n_frames', 0))
        voter.n_points = int(vote_meta.get('n_points', 0))

    # 点级粗标签：优先用 C++ sidecar（投票 argmax 同口径），缺失/长度不符时按投票查询
    if a.coarse_labels and os.path.exists(a.coarse_labels):
        coarse = np.load(a.coarse_labels).astype(int)
        if len(coarse) != n0:
            print(f'[live] 粗标签长度 {len(coarse)} != 点数 {n0}，改用投票查询')
            coarse = voter.labels_for(points)
    else:
        coarse = voter.labels_for(points)

    fine_labels, fine_types = finalize_segmentation(points, live)
    rep = assess_consistency(coarse, fine_labels, fine_types, points, snap=live)
    items = build_review_list(rep, points, coarse, fine_labels, fine_types, snap=live)
    ref = refine_preview(voter, points, fine_labels, fine_types)

    write_class_pcd(os.path.join(out, 'live_refined_preview.pcd'),
                    ref['centers'], ref['labels'])
    with open(os.path.join(out, 'live_review_list.json'), 'w') as f:
        json.dump(items, f, indent=2, ensure_ascii=False)

    # ---- 构件分割产物（与离线自动流程同口径：分件 + 类型着色 + 三视图）----
    part_ids = sorted(fine_types)
    n_parts = len(part_ids)
    for idx, k in enumerate(part_ids):
        mask = fine_labels == k
        if not mask.any():
            continue
        write_pcd(os.path.join(out, f'part{idx + 1}_{fine_types[k]}.pcd'),
                  arr[mask], header_info=info)
    # 两个完整模型按构件类型着色，沿用模型原命名覆盖（历史约定：
    # PCD/bridgeN/model_MMDD_N.pcd、model_MMDD_ori_N.pcd 本身就是 RGB 着色版）
    col = colorize(points, fine_labels, fine_types, n_parts)
    write_rgb_pcd(a.model, arr, col)
    print(f'  -> 着色 {os.path.basename(a.model)} ({n_parts} 构件)')

    # 原版地图（含地面）也着色：地面灰、构件按类型
    ori_path = derive_ori_path(a.model)
    if ori_path:
        arr_o, info_o = read_pcd(ori_path)
        xyz_o = points_xyz(arr_o).astype(np.float32)
        keep_o = ransac_ground_removal(xyz_o)
        lab_o, typ_o = segment_bridge(xyz_o[keep_o])
        col_o = np.zeros((len(xyz_o), 3), dtype=np.float32)
        col_o[~keep_o] = np.array([0.55, 0.55, 0.55])
        col_o[keep_o] = colorize(xyz_o[keep_o], lab_o, typ_o, len(typ_o))
        write_rgb_pcd(ori_path, arr_o, col_o)
        print(f'  -> 着色 {os.path.basename(ori_path)} (地面灰 + {len(typ_o)} 构件)')
    else:
        print('[live] 未找到原版地图，跳过原版着色')

    save_preview_png(os.path.join(out, 'segmentation_preview.png'),
                     points, fine_labels, fine_types)

    el = time.time() - t0
    vote_meta = live.get('vote') or {}
    stats = {
        'source': 'segmentation_cli.live_seg',
        'model': a.model,
        'frames': int(live.get('n_frames', 0)),
        'input_points': int(live.get('n_frame_points', 0)),
        'unique_points': int(n0),
        'elapsed_sec': round(el, 1),
        'live_elapsed_sec': live.get('elapsed_sec'),
        'capacity': live.get('capacity'),
        'snapshot': {
            'warnings': live.get('warnings') or [],
            'girder_bottom': live.get('girder_bottom'),
            'deck_floor': live.get('deck_floor'),
            'cap_floor': live.get('cap_floor'),
            'floor_trend': live.get('floor_trend'),
            'pier_count': live.get('pier_count'),
            'pier_centers': live.get('pier_centers') or [],
            'n_voxels': live.get('n_voxels'),
            'n_points': live.get('n_points'),
        },
        'vote': {'n_voxels': int(len(voter._keys)) if voter._keys is not None else 0,
                 'n_points': int(voter.n_points),
                 'blocked_frames': int(vote_meta.get('blocked_ticks', 0)),
                 'degraded_frames': int(vote_meta.get('degraded_ticks', 0))},
        'assessment': {k: rep[k] for k in
                       ('n_points', 'n_disagree', 'agreement',
                        'boundary_ratio', 'uncovered_ratio',
                        'explained_ratio', 'n_clusters')},
        'refined': {k: int(ref[k]) for k in
                    ('n_voxels', 'n_covered', 'n_kept', 'n_changed')},
        'review_items': len(items),
        'fine_types': {int(k): v for k, v in fine_types.items()},
        'parts': n_parts,
        'outputs': {'model': a.model,
                    'ori_model': ori_path or '',
                    'parts': [f'part{i + 1}_{fine_types[k]}.pcd' for i, k in enumerate(part_ids)],
                    'preview_png': os.path.join(out, 'segmentation_preview.png')},
    }
    with open(os.path.join(out, 'live_stats.json'), 'w') as f:
        json.dump(stats, f, indent=2, ensure_ascii=False)

    print(format_assessment(rep))
    print(f'[live] 精化体素 {ref["n_voxels"]}，覆盖 {ref["n_covered"]}，'
          f'保留 {ref["n_kept"]}，修正 {ref["n_changed"]}')
    print(f'[live] 人工确认清单 {len(items)} 项 '
          f'(层界带/未覆盖/不可解释/未分类: '
          f'{sum(i["kind"] == "floor_band" for i in items)}/'
          f'{sum(i["kind"] == "uncovered" for i in items)}/'
          f'{sum(i["kind"] == "unexplained" for i in items)}/'
          f'{sum(i["kind"] == "unclassified" for i in items)})')
    print(f'[live] 构件 {n_parts} 个 → ' +
          ' '.join(f'part{i + 1}_{fine_types[k]}' for i, k in enumerate(part_ids)))
    print(f'[live] 着色地图 {os.path.basename(a.model)}'
          + (f' + {os.path.basename(ori_path)}' if ori_path else '')
          + ' | 预览 segmentation_preview.png')
    print(f'[live] 输出目录 {out} | 耗时 {el:.1f}s')
    print('STATUS: COMPLETE')


def main(argv):
    if '--emit-live' in argv:
        emit_live(argv)
        return
    if len(argv) >= 1 and os.path.exists(argv[0]):
        model_path = argv[0]
    elif len(argv) >= 1:
        # 基名：先在 PCD 根目录找，再递归到运行文件夹（PCD/bridgeN/）
        p = os.path.join(PCD_DIR, os.path.basename(argv[0]) + '.pcd')
        if not os.path.exists(p):
            cands = glob.glob(os.path.join(PCD_DIR, '**', os.path.basename(argv[0]) + '.pcd'),
                              recursive=True)
            if cands:
                p = cands[0]
        if not os.path.exists(p):
            print(f'模型不存在: {p}')
            sys.exit(1)
        model_path = p
    else:
        model_path = find_latest_model()
        if model_path is None:
            print('未找到任何 model_*.pcd 模型')
            sys.exit(1)

    # 推导原版路径：model_MMDD_N.pcd → model_MMDD_ori_N.pcd
    base = model_path[:-4]  # 去掉 .pcd
    ori_path = derive_ori_path(model_path)
    if ori_path is None:
        ori_path = base + '_ori.pcd'
        print(f'[警告] 未找到原版文件: {ori_path}')

    print(f'[输入] 滤除地面版: {model_path}')
    print(f'[输入] 原版: {ori_path}')

    # ---- 1. 读取 ----
    t0 = time.time()
    arr, info = read_pcd(model_path)
    xyz = points_xyz(arr)
    n0 = len(xyz)
    print(f'  读取 {n0:,} 点')

    # ---- 2. 分割 ----
    print('[分割] 水平平面提取 + 垂直柱体识别 ...')
    labels, types = segment_bridge(xyz)
    n_parts = len(types)
    n_assigned = int((labels >= 0).sum())
    print(f'  分割完成: {n_parts} 个构件, 分配 {n_assigned:,}/{n0:,} 点')
    print(f'  类型分布: {[types.get(k, "?") for k in range(n_parts)]}')

    # ---- 3. 输出文件夹 ----
    # 模型已在 PCD/bridgeN/ 内时就地输出，不再新建 bridgeN+1、不再复制模型
    # （历史约定：每次运行一个 bridgeN，模型/分件/预览图都归档在其中）
    in_place = model_in_bridge_dir(model_path)
    if in_place:
        out_dir = in_place
        print(f'[输出] 就地输出到已有运行文件夹: {out_dir}')
    else:
        out_dir = next_output_dir()
        print(f'[输出] 文件夹: {out_dir}')
    os.makedirs(out_dir, exist_ok=True)

    # part 文件（含类型标签）
    part_paths = []
    for k in range(n_parts):
        mask = labels == k
        part_path = os.path.join(out_dir, f'part{k + 1}_{types.get(k, "cap")}.pcd')
        write_pcd(part_path, arr[mask], header_info=info)
        part_paths.append(part_path)
        print(f'  -> part{k + 1}_{types.get(k, "cap")}.pcd ({int(mask.sum()):,} 点)')

    # 复制两个完整桥梁模型（保持原命名）；就地输出时模型已在该目录，跳过复制
    if not in_place:
        model_dst = os.path.join(out_dir, os.path.basename(model_path))
        shutil.copy2(model_path, model_dst)
        print(f'  -> 复制 {os.path.basename(model_path)}')
        if os.path.exists(ori_path):
            ori_dst = os.path.join(out_dir, os.path.basename(ori_path))
            shutil.copy2(ori_path, ori_dst)
            print(f'  -> 复制 {os.path.basename(ori_path)}')

    # ---- 4. 可视化（不同类型构件不同颜色，2D 多视角投影）----
    print('[可视化] 生成构件分色图 ...')
    viz_path = os.path.join(out_dir, 'segmentation_preview.png')

    save_preview_png(viz_path, xyz, labels, types)
    print(f'  -> {viz_path}')

    # ---- 4b. 批量着色：两个模型按构件类型着色（同类统一/异类区分）----
    print('[着色] 为两个桥梁模型批量着色 ...')
    for path, is_ori in ((model_path, False), (ori_path, True)):
        if not os.path.exists(path):
            print(f'  (跳过缺失: {path})')
            continue
        arr_c, info_c = read_pcd(path)
        xyz_c = points_xyz(arr_c)
        # 原版含地面：地面滤除仅用于分割定位构件；输出保留全量点（含地面）
        if is_ori:
            keep_c = ransac_ground_removal(xyz_c)
            seg_xyz = xyz_c[keep_c]
        else:
            seg_xyz = xyz_c
        labels_c, types_c = segment_bridge(seg_xyz)
        col_c = colorize(seg_xyz, labels_c, types_c, len(types_c))
        out_arr = arr_c
        if is_ori:
            # 地面点保留，着中性灰（非构件色）
            full_col = np.zeros((len(xyz_c), 3), dtype=np.float32)
            full_col[~keep_c] = np.array([0.55, 0.55, 0.55])
            full_col[keep_c] = col_c
            col_c = full_col
        # 着色模型沿用原命名（覆盖第 3 步复制的同名模型文件）
        colored_name = colored_output_name(path)
        color_pcd = os.path.join(out_dir, colored_name)
        write_rgb_pcd(color_pcd, out_arr, col_c)
        print(f'  -> {colored_name} (分割 {len(types_c)} 构件, 输出 {len(out_arr):,} 点)')

    # ---- 5. 验证 ----
    print('[验证] 检查输出结构 ...')
    issues = []
    files = sorted(os.listdir(out_dir))
    print(f'  文件夹内容 ({len(files)} 项):')
    for f in files:
        print(f'    - {f}')

    # 结构完整性: part 文件 + 两个模型 + 预览图
    part_names = [f for f in files if f.startswith('part') and f.endswith('.pcd')]
    if len(part_names) != n_parts:
        issues.append(f'part 文件数 {len(part_names)} != 构件数 {n_parts}')
    for req in (os.path.basename(model_path),
                os.path.basename(ori_path) if os.path.exists(ori_path) else None):
        if req and not os.path.exists(os.path.join(out_dir, req)):
            issues.append(f'缺少 {req}')
    if not os.path.exists(viz_path):
        issues.append('缺少 segmentation_preview.png')

    # 命名规范性: part{k}_{type}.pcd
    expected = [f'part{i}_{types.get(i - 1, "cap")}.pcd' for i in range(1, n_parts + 1)]
    if sorted(part_names) != sorted(expected):
        issues.append(f'part 命名不规范: {part_names}')

    # ---- 空间关系验证: 层级顺序 deck > girder > cap > pier, 盖梁与桥墩对齐 ----
    print('  [空间关系]')
    zinfo = {}
    xinfo = {}
    for k in range(n_parts):
        pts = xyz[labels == k]
        t = types.get(k, 'cap')
        zinfo.setdefault(t, []).append((pts[:, 2].min(), pts[:, 2].max()))
        xinfo.setdefault(t, []).append(round(float(pts[:, 0].mean()), 1))
        print(f'    part{k + 1}_{t}: n={len(pts):6d} '
              f'z∈[{pts[:, 2].min():6.2f},{pts[:, 2].max():6.2f}] '
              f'x∈[{pts[:, 0].min():7.1f},{pts[:, 0].max():7.1f}] '
              f'x中心={pts[:, 0].mean():6.1f}')

    order = ['deck', 'girder', 'cap', 'pier']
    for a, b in zip(order[:-1], order[1:]):
        if a in zinfo and b in zinfo:
            a_top = max(zinfo[a], key=lambda r: r[1])[1]  # a 顶部
            b_bot = min(zinfo[b], key=lambda r: r[0])[0]  # b 底部
            if a_top < b_bot - 0.2:
                issues.append(f'层级错误: {a} 顶部({a_top:.2f}) 低于 {b} 底部({b_bot:.2f})')

    if 'cap' in xinfo and 'pier' in xinfo:
        caps_x = sorted(xinfo['cap'])
        piers_x = sorted(xinfo['pier'])
        print(f'    盖梁 x 中心: {caps_x}')
        print(f'    桥墩 x 中心: {piers_x}')
        if len(caps_x) != len(piers_x):
            issues.append(f'盖梁数({len(caps_x)}) 与桥墩数({len(piers_x)}) 不一致')
        else:
            for c, p in zip(caps_x, piers_x):
                if abs(c - p) > 5.0:
                    issues.append(f'盖梁({c}) 与桥墩({p}) x 位置未对齐')

    # 未分配点（远离主体的噪声）
    n_unassigned = int((labels < 0).sum())
    if n_unassigned:
        print(f'  [注意] 未分配噪声点 {n_unassigned:,} 个（远离桥梁主体，占比 '
              f'{n_unassigned / n0 * 100:.2f}%）')

    if issues:
        print('[验证] 发现问题:')
        for i in issues:
            print(f'  - {i}')
        print('STATUS: FAILED')
        sys.exit(1)
    else:
        print(f'[验证] 全部通过: {n_parts} 个构件, 结构完整, 命名规范')
        print(f'[完成] 耗时 {time.time() - t0:.2f}s | 输出: {out_dir}')
        print('STATUS: COMPLETE')


if __name__ == '__main__':
    main(sys.argv[1:])
