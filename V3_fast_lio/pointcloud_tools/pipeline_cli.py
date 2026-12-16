#!/usr/bin/env python3
"""
桥梁点云一键处理流程（FAST-LIO 双模型 → 桥梁专用模型）

输入: FAST-LIO 保存的双版本 PCD（无后缀 = 降采样版，_ori = 原版浮点）
处理规则:
  - 原版 (_ori.pcd)    : 原样保留，不做任何滤除（含地面，供后续重新处理）
  - 降采样版 (xxx.pcd) : SOR 去离散点 + 地面滤除 → 输出桥梁专用模型

用法:
    python3 pipeline_cli.py <map_file_path> [选项]

    其中 <map_file_path> 是 FAST-LIO 保存的基本路径（如
    .../simulation_map_20261208_164205），程序会自动处理
    .../simulation_map_20261208_164205.pcd 和 ..._ori.pcd

选项:
    --sor-k N          SOR 近邻数 (默认 20)
    --sor-std R        SOR 标准差倍数 (默认 2.0)
    --dist D           地面平面距离阈值/米 (默认 0.15)
    --z-offset Z       地面以上保留高度/米 (默认 0.5)
    --suffix S         输出文件名后缀 (默认 _bridge)
"""
import os
import sys
import time
import numpy as np
from pcd_io import read_pcd, write_pcd, points_xyz
from outlier_removal import statistical_outlier_removal
from ground_removal import ransac_ground_removal


def parse_args(argv):
    if len(argv) < 1:
        print(__doc__)
        sys.exit(1)
    args = {
        'base': argv[0],
        'sor_k': 20, 'sor_std': 2.0,
        'dist': 0.15, 'z_offset': 0.5,
        'suffix': '_bridge',
    }
    i = 1
    while i < len(argv):
        a = argv[i]
        if a == '--sor-k' and i + 1 < len(argv):
            args['sor_k'] = int(argv[i + 1]); i += 1
        elif a == '--sor-std' and i + 1 < len(argv):
            args['sor_std'] = float(argv[i + 1]); i += 1
        elif a == '--dist' and i + 1 < len(argv):
            args['dist'] = float(argv[i + 1]); i += 1
        elif a == '--z-offset' and i + 1 < len(argv):
            args['z_offset'] = float(argv[i + 1]); i += 1
        elif a == '--suffix' and i + 1 < len(argv):
            args['suffix'] = argv[i + 1]; i += 1
        else:
            print(f'未知参数: {a}')
            sys.exit(1)
        i += 1
    return args


def main(argv):
    args = parse_args(argv)
    base = args['base']
    # 去掉 .pcd 后缀
    if base.endswith('.pcd'):
        base = base[:-4]

    ds_path = base + '.pcd'          # 降采样版
    ori_path = base + '_ori.pcd'     # 原版浮点
    out_path = base + args['suffix'] + '.pcd'

    t0 = time.time()

    # ---- 1) 原版：确认存在，原样保留（不做任何处理）----
    if os.path.isfile(ori_path):
        print(f'[保留] 原版 {ori_path} 不动（含地面，供重新处理）')
    else:
        print(f'[提示] 未找到原版 {ori_path}，跳过原版保留')

    # ---- 2) 降采样版：SOR + 地面滤除 ----
    print(f'[处理] 降采样版 {ds_path} ...')
    arr, info = read_pcd(ds_path)
    xyz = points_xyz(arr)
    n0 = len(xyz)
    print(f'  输入 {n0:,} 点')

    # SOR 去离散点
    keep = statistical_outlier_removal(xyz, k=args['sor_k'], std_ratio=args['sor_std'])
    n_sor = int(keep.sum())
    print(f'  SOR 去除离散点 {n0 - n_sor:,} 个')

    # 地面滤除
    gnd_mask = ransac_ground_removal(xyz[keep], dist_threshold=args['dist'],
                                     z_offset=args['z_offset'])
    keep[keep] = gnd_mask
    n_final = int(keep.sum())
    print(f'  地面滤除后 {n_final:,} 点 (移除 {n0 - n_final:,} 点)')

    # 输出桥梁专用模型
    out_arr = arr[keep]
    write_pcd(out_path, out_arr, header_info=info)
    print(f'[输出] 桥梁模型 {out_path} ({n_final:,} 点)')
    print(f'总耗时 {time.time() - t0:.2f}s')


if __name__ == '__main__':
    main(sys.argv[1:])
