#!/usr/bin/env python3
"""
浮点清除模块（独立可替换）
移除点云中的孤立浮点（离群噪声点）。

标准接口:
    statistical_outlier_removal(points, k, std_ratio) -> keep_mask

输入: (N,3) float32 点云
输出: (N,) bool 保留掩码（True=保留，False=剔除）
依赖: numpy / scipy.spatial.cKDTree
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
