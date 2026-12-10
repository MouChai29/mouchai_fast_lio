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
from colorize_cli import colorize, write_rgb_pcd, colored_output_name

# 构件类型 → 颜色
TYPE_COLORS = {
    'deck':   np.array([0.85, 0.10, 0.10]),
    'pier':   np.array([0.10, 0.35, 0.90]),
    'girder': np.array([0.10, 0.70, 0.25]),
    'cap':    np.array([0.95, 0.60, 0.10]),
}

PCD_DIR = '/home/jetson/ws_ros2/src/FAST_LIO/PCD'


def find_latest_model():
    """扫描 PCD 目录找最新 model_MMDD_N.pcd（滤除地面版，无 _ori）"""
    files = glob.glob(os.path.join(PCD_DIR, 'model_*_*.pcd'))
    # 排除 _ori 和 part
    cands = [f for f in files
             if '_ori' not in f and 'part' not in f and '/model_' in f]
    if not cands:
        return None
    # 按 mtime 最新
    cands.sort(key=os.path.getmtime, reverse=True)
    return cands[0]


def next_output_dir():
    """找下一个 bridgeN 文件夹"""
    existing = [d for d in os.listdir(PCD_DIR)
                if re.match(r'^bridge\d+$', d) and os.path.isdir(os.path.join(PCD_DIR, d))]
    max_n = 0
    for d in existing:
        n = int(re.match(r'^bridge(\d+)$', d).group(1))
        max_n = max(max_n, n)
    return os.path.join(PCD_DIR, f'bridge{max_n + 1}')


def main(argv):
    if len(argv) >= 1 and os.path.exists(argv[0]):
        model_path = argv[0]
    elif len(argv) >= 1:
        # 基名
        p = os.path.join(PCD_DIR, argv[0] + '.pcd')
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
    ori_path = base + '_ori.pcd'
    # 修正: 原版命名是 model_MMDD_ori_N.pcd（ori 在序号前），
    # 而非 model_MMDD_N_ori.pcd。若推导文件不存在则按 ori 规则查找。
    if not os.path.exists(ori_path):
        m = re.match(r'^(.*/)?(model_\d+)_(\d+)$', base)
        if m:
            alt = f'{m.group(1) or ""}{m.group(2)}_ori_{m.group(3)}.pcd'
            if os.path.exists(alt):
                ori_path = alt
            else:
                print(f'[警告] 未找到原版文件: {ori_path} 或 {alt}')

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
    out_dir = next_output_dir()
    os.makedirs(out_dir, exist_ok=True)
    print(f'[输出] 文件夹: {out_dir}')

    # part 文件（含类型标签）
    part_paths = []
    for k in range(n_parts):
        mask = labels == k
        part_path = os.path.join(out_dir, f'part{k + 1}_{types.get(k, "cap")}.pcd')
        write_pcd(part_path, arr[mask], header_info=info)
        part_paths.append(part_path)
        print(f'  -> part{k + 1}_{types.get(k, "cap")}.pcd ({int(mask.sum()):,} 点)')

    # 复制两个完整桥梁模型（保持原命名）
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

    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    views = [('XY top view', 0, 1), ('XZ side view', 0, 2), ('YZ side view', 1, 2)]
    for ax, (title, i, j) in zip(axes, views):
        for k in range(n_parts):
            mask = labels == k
            pts = xyz[mask]
            if len(pts) == 0:
                continue
            # 同类型构件统一颜色（deck/pier/girder/cap），异类区分
            ax.scatter(pts[:, i], pts[:, j], s=0.5,
                       c=[TYPE_COLORS[types.get(k, 'cap')]],
                       label=f'part{k + 1}_{types.get(k, "cap")}')
        ax.set_xlabel('XYZ'[i]); ax.set_ylabel('XYZ'[j])
        ax.set_title(title)
        ax.set_aspect('equal', adjustable='box')
    # 图例放到最右侧图外
    handles, legend_labels = axes[0].get_legend_handles_labels()
    if n_parts <= 12:
        fig.legend(handles, legend_labels, loc='lower center', ncol=min(n_parts, 6),
                   fontsize=8, markerscale=6)
    plt.tight_layout(rect=[0, 0.08, 1, 1])
    plt.savefig(viz_path, dpi=100)
    plt.close()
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
