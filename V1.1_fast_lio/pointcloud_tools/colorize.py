#!/usr/bin/env python3
"""
构件着色模块（独立可替换）
按分割结果对点云构件着色：同类构件颜色统一，异类颜色区分。

标准接口:
    colorize(points, labels, types, n_parts) -> (N,3) RGB float32 (0~1)
    write_rgb_pcd(path, arr, rgb01, header_info=None) -> n
    colored_output_name(model_path) -> str
    TYPE_COLORS: dict[str, np.ndarray]  构件类型 → RGB 颜色

依赖: numpy / pcd_io
"""
import os
import numpy as np
from pcd_io import points_xyz

# 构件类型 → 颜色（同类统一、异类区分）
# deck=红, pier=蓝, girder=绿, cap=橙
TYPE_COLORS = {
    'deck':   np.array([0.85, 0.10, 0.10]),
    'pier':   np.array([0.10, 0.35, 0.90]),
    'girder': np.array([0.10, 0.70, 0.25]),
    'cap':    np.array([0.95, 0.60, 0.10]),
}

# 未分配/噪声点颜色（中性灰）
NOISE_COLOR = np.array([0.55, 0.55, 0.55])


def colorize(points, labels, types, n_parts):
    """按构件类型着色。返回 (N,3) RGB (0~1)。"""
    colors = np.zeros((len(points), 3), dtype=np.float32)
    # 未分配点（噪声）着浅灰色，避免黑色"漏着色"
    unassigned = labels < 0
    colors[unassigned] = NOISE_COLOR
    for k in range(n_parts):
        t = types.get(k, 'cap')
        # 同类型构件使用完全相同的颜色（统一），异类用不同颜色区分
        colors[labels == k] = TYPE_COLORS[t]
    return colors


def write_rgb_pcd(path, arr, rgb01, header_info=None):
    """写带 RGB 的 PCD：字段扩展为 x y z rgb（PCL 标准 float32 打包）。"""
    xyz = points_xyz(arr)
    rgb_int = (np.clip(rgb01, 0, 1) * 255).astype(np.uint32)
    packed = (rgb_int[:, 0] << 16) | (rgb_int[:, 1] << 8) | rgb_int[:, 2]
    n = len(xyz)
    # 构造结构化数组 x y z rgb
    dt = np.dtype([('x', '<f4'), ('y', '<f4'), ('z', '<f4'), ('rgb', '<f4')])
    out = np.zeros(n, dtype=dt)
    out['x'] = xyz[:, 0]
    out['y'] = xyz[:, 1]
    out['z'] = xyz[:, 2]
    out['rgb'] = packed.view(np.float32)  # PCL 用 float 存打包 RGB：保持 uint32 位模式
    header = ('# .PCD v0.7 - Point Cloud Data file format\n'
              'VERSION 0.7\n'
              'FIELDS x y z rgb\n'
              'SIZE 4 4 4 4\n'
              'TYPE F F F F\n'
              'COUNT 1 1 1 1\n'
              f'WIDTH {n}\n'
              'HEIGHT 1\n'
              'VIEWPOINT 0 0 0 1 0 0 0\n'
              f'POINTS {n}\n'
              'DATA binary\n')
    with open(path, 'wb') as f:
        f.write(header.encode())
        f.write(out.tobytes())
    return n


def colored_output_name(model_path):
    """
    着色输出命名：沿用模型原命名（不加前缀、不进模型版本序列）。
      model_1209_3.pcd      -> model_1209_3.pcd
      model_1209_ori_3.pcd  -> model_1209_ori_3.pcd
    """
    return os.path.basename(model_path)
