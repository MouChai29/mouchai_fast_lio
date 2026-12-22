#!/usr/bin/env python3
"""
地面滤除 CLI：移除点云中的地面，只保留桥梁等目标结构。
用法:
    python3 ground_cli.py input.pcd output.pcd [选项]

选项:
    --method M        ransac | height (默认 ransac)
    --dist D          RANSAC 平面距离阈值/米 (默认 0.15)
    --iter N          RANSAC 迭代次数 (默认 100)
    --low-ratio R     RANSAC 取最低点比例 (默认 0.2)
    --z-offset Z      RANSAC 平面高度以上保留高度/米 (默认 0.5)
    --z-threshold Z   高度法地面以上保留高度/米 (默认 1.0)
    --keep-original   同时输出原始点云（未滤除，加 _full 后缀）
"""
import sys
import time
from pcd_io import read_pcd, write_pcd, points_xyz
from ground_removal import ransac_ground_removal, height_ground_removal, plane_stats


def parse_args(argv):
    if len(argv) < 2:
        print(__doc__)
        sys.exit(1)
    args = {
        'in': argv[0], 'out': argv[1],
        'method': 'ransac', 'dist': 0.15, 'iter': 100,
        'low_ratio': 0.2, 'z_offset': 0.5, 'z_threshold': 1.0,
        'keep_original': False,
    }
    i = 2
    while i < len(argv):
        a = argv[i]
        if a == '--method' and i + 1 < len(argv):
            args['method'] = argv[i + 1]; i += 1
        elif a == '--dist' and i + 1 < len(argv):
            args['dist'] = float(argv[i + 1]); i += 1
        elif a == '--iter' and i + 1 < len(argv):
            args['iter'] = int(argv[i + 1]); i += 1
        elif a == '--low-ratio' and i + 1 < len(argv):
            args['low_ratio'] = float(argv[i + 1]); i += 1
        elif a == '--z-offset' and i + 1 < len(argv):
            args['z_offset'] = float(argv[i + 1]); i += 1
        elif a == '--z-threshold' and i + 1 < len(argv):
            args['z_threshold'] = float(argv[i + 1]); i += 1
        elif a == '--keep-original':
            args['keep_original'] = True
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
    xyz = points_xyz(arr)
    print(f'  点数 {len(xyz):,}  读取耗时 {time.time() - t0:.2f}s')

    t1 = time.time()
    if args['method'] == 'ransac':
        print(f'RANSAC 地面滤除: dist={args["dist"]}m z_offset={args["z_offset"]}m iter={args["iter"]} ...')
        keep = ransac_ground_removal(xyz, dist_threshold=args['dist'],
                                     n_iter=args['iter'],
                                     low_ratio=args['low_ratio'],
                                     z_offset=args['z_offset'])
    else:
        print(f'高度阈值滤除: z_threshold={args["z_threshold"]}m ...')
        keep = height_ground_removal(xyz, z_threshold=args['z_threshold'])

    n0, n1, n_gnd = plane_stats(xyz, keep)
    print(f'  移除地面 {n_gnd:,} 点，保留 {n1:,} 点  (耗时 {time.time() - t1:.2f}s)')

    # 原版浮点也滤除，与降采样版保持同一套处理
    out_arr = arr[keep]
    write_pcd(args['out'], out_arr, header_info=info)
    print(f'写入 {args["out"]} ({len(out_arr):,} 点)')
    print(f'总耗时 {time.time() - t0:.2f}s | 保留率 {n1 / max(n0, 1) * 100:.1f}%')


if __name__ == '__main__':
    main(sys.argv[1:])
