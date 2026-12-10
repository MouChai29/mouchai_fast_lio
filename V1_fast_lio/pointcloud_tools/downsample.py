#!/usr/bin/env python3
"""
点云降采样模块（独立可替换）
对稠密点云进行体素自适应降采样。

标准接口:
    adaptive_downsample(points, voxel_size, target_per_voxel) -> keep_mask
    voxel_density_stats(points, voxel_size) -> (total_voxels, dense_voxels, max_density, mean_density)

输入: (N,3) float32 点云
输出: (N,) bool 保留掩码（True=保留）
依赖: numpy
"""
import numpy as np


def adaptive_downsample(points, voxel_size=0.2, target_per_voxel=20):
    """
    自适应降采样：
    将空间划分为 voxel_size 立方体，统计每个体素内的点数。
    - 点数 > target_per_voxel 的稠密体素：按概率均匀采样到约 target 个点
    - 点数 <= target_per_voxel 的稀疏体素：全部保留，原样不动

    参数:
        points:            (N,3) float32 点云
        voxel_size:        体素边长（米）
        target_per_voxel:  每个体素的目标最大点数
    返回:
        keep_mask:         (N,) bool，True 表示保留
    """
    if voxel_size <= 0:
        raise ValueError('voxel_size 必须 > 0')
    if target_per_voxel < 1:
        raise ValueError('target_per_voxel 必须 >= 1')

    n = len(points)
    # 体素坐标索引
    voxel_idx = np.floor(points / voxel_size).astype(np.int64)

    # 每个体素的点数
    _, inverse, counts = np.unique(
        voxel_idx, axis=0, return_inverse=True, return_counts=True)
    count_per_point = counts[inverse]

    # 稀疏体素全部保留；稠密体素按概率保留
    prob = np.minimum(1.0, target_per_voxel / count_per_point)
    keep = np.random.random(n) < prob
    return keep


def voxel_density_stats(points, voxel_size):
    """
    统计体素密度分布（用于打印调试信息）。
    返回 (total_voxels, dense_voxels, max_density, mean_density)
    """
    voxel_idx = np.floor(points / voxel_size).astype(np.int64)
    _, counts = np.unique(voxel_idx, axis=0, return_counts=True)
    return len(counts), int((counts > 0).sum()), int(counts.max()), float(counts.mean())
