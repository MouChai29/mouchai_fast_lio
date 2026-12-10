#!/usr/bin/env python3
"""
点云预处理 CLI：
    去离散点（SOR） + 自适应降采样
用法:
    python3 filter_cli.py input.pcd output.pcd [选项]

选项:
    --sor-k N         SOR 近邻数 (默认 20)
    --sor-std R       SOR 标准差倍数 (默认 2.0)
    --voxel V         自适应降采样体素边长/米 (默认 0.2)
    --target T        每体素目标点数 (默认 20)
    --no-sor          跳过离群点去除
    --no-downsample   跳过自适应降采样
"""
import sys
import time
import numpy as np
from pcd_io import read_pcd, write_pcd, points_xyz
from outlier_removal import statistical_outlier_removal
from downsample import adaptive_downsample, voxel_density_stats


def parse_args(argv):
    if len(argv) < 2:
        print(__doc__)
        sys.exit(1)
    args = {
        'in': argv[0], 'out': argv[1],
        'sor_k': 20, 'sor_std': 2.0,
        'voxel': 0.2, 'target': 20,
        'sor': True, 'downsample': True,
    }
    i = 2
    while i < len(argv):
        a = argv[i]
        if a == '--no-sor':
            args['sor'] = False
        elif a == '--no-downsample':
            args['downsample'] = False
        elif a == '--sor-k' and i + 1 < len(argv):
            args['sor_k'] = int(argv[i + 1]); i += 1
        elif a == '--sor-std' and i + 1 < len(argv):
            args['sor_std'] = float(argv[i + 1]); i += 1
        elif a == '--voxel' and i + 1 < len(argv):
            args['voxel'] = float(argv[i + 1]); i += 1
        elif a == '--target' and i + 1 < len(argv):
            args['target'] = int(argv[i + 1]); i += 1
        else:
            print(f'未知参数: {a}')
            sys.exit(1)
        i += 1
    return args


def main(argv):
    args = parse_args(argv)
    print(f'读取 {args["in"]} ...')
    t0 = time.time()
    arr, info = read_pcd(args['in'])
    t1 = time.time()
    xyz = points_xyz(arr)
    n0 = len(xyz)
    print(f'  点数 {n0:,}  读取耗时 {t1 - t0:.2f}s')

    # 1) 离群点去除
    keep = np.ones(n0, dtype=bool)
    if args['sor']:
        print(f'SOR: k={args["sor_k"]} std_ratio={args["sor_std"]} ...')
        keep = statistical_outlier_removal(xyz, k=args['sor_k'],
                                           std_ratio=args['sor_std'])
        n_sor = int(keep.sum())
        print(f'  去除离散点 {n0 - n_sor:,} 个，剩余 {n_sor:,}')

    # 2) 自适应降采样
    if args['downsample']:
        print(f'自适应降采样: voxel={args["voxel"]}m target={args["target"]} pts/voxel ...')
        ds_mask = adaptive_downsample(xyz[keep], voxel_size=args['voxel'],
                                      target_per_voxel=args['target'])
        keep[keep] = ds_mask
        n_ds = int(keep.sum())
        total, dense, max_d, mean_d = voxel_density_stats(xyz, args['voxel'])
        print(f'  降采样后 {n_ds:,} 点 | 体素 {total:,} 个, '
              f'最大密度 {max_d}, 平均 {mean_d:.1f} pts/voxel')

    # 输出
    out_arr = arr[keep]
    n1 = len(out_arr)
    write_pcd(args['out'], out_arr, header_info=info)
    t2 = time.time()
    print(f'写入 {args["out"]} ({n1:,} 点, {t2 - t1:.2f}s)')
    print(f'总耗时 {t2 - t0:.2f}s | 压缩率 {n0 / max(n1, 1):.2f}x '
          f'({n0:,} → {n1:,})')


if __name__ == '__main__':
    main(sys.argv[1:])
