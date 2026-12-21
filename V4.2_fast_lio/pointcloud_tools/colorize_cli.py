#!/usr/bin/env python3
"""
桥梁模型批量着色 CLI（入口）
为两个桥梁模型（滤除地面版 + 原版）按分割构件着色。
着色核心逻辑见 colorize 模块。

用法:
    python3 colorize_cli.py                     # 自动找最新模型
    python3 colorize_cli.py <model_base>        # 指定模型基名

输出（到 bridgeN 文件夹，着色模型沿用原命名）:
    model_MMDD_N.pcd       (带 RGB 着色的滤除地面版模型)
    model_MMDD_ori_N.pcd   (带 RGB 着色的原版模型)
    model_MMDD_N_preview.png
"""
import os
import sys
import glob
import re
import time
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pcd_io import read_pcd, points_xyz
from segmentation import segment_bridge
from ground_removal import ransac_ground_removal
from colorize import colorize, write_rgb_pcd, colored_output_name, TYPE_COLORS

def _resolve_pcd_dir():
    """PCD 根目录：环境变量 FAST_LIO_PCD_DIR 优先，否则按仓库布局推导"""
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
    files = glob.glob(os.path.join(PCD_DIR, 'model_*_*.pcd'))
    cands = [f for f in files
             if '_ori' not in f and 'part' not in f and '/model_' in f]
    if not cands:
        return None
    cands.sort(key=os.path.getmtime, reverse=True)
    return cands[0]


def main(argv):
    if len(argv) >= 1 and os.path.exists(argv[0]):
        model_path = argv[0]
    elif len(argv) >= 1:
        p = os.path.join(PCD_DIR, argv[0] + '.pcd')
        if not os.path.exists(p):
            print(f'模型不存在: {p}')
            sys.exit(1)
        model_path = p
    else:
        model_path = find_latest_model()
        if model_path is None:
            print('未找到模型')
            sys.exit(1)

    base = model_path[:-4]
    ori_path = base + '_ori.pcd'
    # 兼容 ori 命名规则 model_MMDD_ori_N
    if not os.path.exists(ori_path):
        m = re.match(r'^(.*/)?(model_\d+)_(\d+)$', base)
        if m:
            alt = f'{m.group(1) or ""}{m.group(2)}_ori_{m.group(3)}.pcd'
            if os.path.exists(alt):
                ori_path = alt

    # 找到对应 bridge 文件夹
    out_dir = None
    for d in sorted(glob.glob(os.path.join(PCD_DIR, 'bridge*'))):
        if os.path.isdir(d) and os.path.basename(model_path) in os.listdir(d):
            out_dir = d
    if out_dir is None:
        # 新建
        existing = [int(re.match(r'^bridge(\d+)$', os.path.basename(x)).group(1))
                    for x in glob.glob(os.path.join(PCD_DIR, 'bridge*'))
                    if re.match(r'^bridge(\d+)$', os.path.basename(x))]
        out_dir = os.path.join(PCD_DIR, f'bridge{max(existing) + 1 if existing else 1}')
        os.makedirs(out_dir, exist_ok=True)
    print(f'[输出] 文件夹: {out_dir}')

    models = [(model_path, 'downsampled', False), (ori_path, 'original', True)]

    for path, tag, is_ori in models:
        if not os.path.exists(path):
            print(f'跳过缺失模型: {path}')
            continue
        t0 = time.time()
        print(f'[着色] {path}')
        arr, info = read_pcd(path)
        xyz = points_xyz(arr)

        # 原版含地面：地面滤除仅用于构件分割/着色定位；输出保留全量点（含地面）
        if is_ori:
            keep = ransac_ground_removal(xyz)
            seg_xyz = xyz[keep]
            print(f'  地面滤除(仅用于分割): {len(seg_xyz):,} 点, 输出保留全量 {len(xyz):,} 点')
        else:
            seg_xyz = xyz

        # 分割（用同一套参数保证两模型一致）
        labels, types = segment_bridge(seg_xyz)
        n_parts = len(types)
        print(f'  分割 {n_parts} 构件')

        colors = colorize(seg_xyz, labels, types, n_parts)
        out_arr = arr
        if is_ori:
            # 地面点保留，着中性灰（非构件色）
            full_colors = np.zeros((len(xyz), 3), dtype=np.float32)
            full_colors[~keep] = np.array([0.55, 0.55, 0.55])
            full_colors[keep] = colors
            colors = full_colors

        # 输出 RGB PCD：沿用模型原命名（不加前缀、不改版本号）
        colored_name = colored_output_name(path)
        color_pcd = os.path.join(out_dir, colored_name)
        write_rgb_pcd(color_pcd, out_arr, colors)
        print(f'  -> {color_pcd}')

        # 预览图（俯视/侧视 2D）
        viz_path = os.path.join(out_dir, f'{colored_name.replace(".pcd", "")}_preview.png')
        fig, axes = plt.subplots(1, 3, figsize=(18, 6))
        views = [('XY top view', 0, 1), ('XZ side view', 0, 2), ('YZ side view', 1, 2)]
        for ax, (title, i, j) in zip(axes, views):
            ax.scatter(xyz[:, i], xyz[:, j], s=0.5, c=colors, alpha=0.8)
            ax.set_xlabel('XYZ'[i]); ax.set_ylabel('XYZ'[j])
            ax.set_title(title)
            ax.set_aspect('equal', adjustable='box')
        # 类型图例
        handles = [plt.Line2D([0], [0], marker='o', color='w',
                              markerfacecolor=c, markersize=8, label=t)
                   for t, c in TYPE_COLORS.items()]
        fig.legend(handles, TYPE_COLORS.keys(), loc='lower center', ncol=4)
        plt.tight_layout(rect=[0, 0.08, 1, 1])
        plt.savefig(viz_path, dpi=100)
        plt.close()
        print(f'  -> {viz_path}  ({time.time() - t0:.2f}s)')


if __name__ == '__main__':
    main(sys.argv[1:])
