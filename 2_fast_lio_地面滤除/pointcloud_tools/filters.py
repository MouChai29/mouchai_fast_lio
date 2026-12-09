#!/usr/bin/env python3
"""
点云滤波算法：
1. statistical_outlier_removal  —— 统计离群点去除（基于 k 近邻平均距离）
2. adaptive_downsample          —— 自适应降采样（稠密区域降采样、稀疏区域不变）

全部基于 numpy / scipy，不依赖第三方点云库。
"""
import numpy as np
from scipy.spatial import cKDTree


def statistical_outlier_removal(points, k=20, std_ratio=2.0):
    """
    统计离群点去除（SOR）。
    对每个点计算其 k 个最近邻的平均距离 d_i，若 d_i 超过全局
    mean(d) + std_ratio * std(d)，则视为离群点剔除。

    参数:
        points:     (N,3) float32 点云
        k:          近邻数（默认 20）
        std_ratio:  标准差倍数（默认 2.0，越大保留越多）
    返回:
        keep_mask:  (N,) bool，True 表示保留
    """
    n = len(points)
    if n <= k + 1:
        return np.ones(n, dtype=bool)

    tree = cKDTree(points)
    d, _ = tree.query(points, k=k + 1)
    mean_dist = d[:, 1:].mean(axis=1)  # 不含自身，k 个近邻的平均距离

    global_mean = mean_dist.mean()
    global_std = mean_dist.std()
    threshold = global_mean + std_ratio * global_std
    keep = mean_dist <= threshold
    return keep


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
