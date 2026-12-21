#!/usr/bin/env python3
"""
地面滤除算法：
1. ransac_ground_removal —— RANSAC 平面拟合，移除地面平面（推荐，保留桥墩底部）
2. height_ground_removal —— 简单高度阈值，移除地面以下/近地面点

全部基于 numpy，不依赖第三方点云库。
"""
import numpy as np


def ransac_ground_removal(points, dist_threshold=0.15, n_iter=100,
                          low_ratio=0.2, z_offset=0.5, seed=42):
    """
    RANSAC 平面拟合移除地面。

    用点云中 z 最低的 low_ratio 比例点做 RANSAC 平面拟合
    （地面通常是点云最低区域的大平面，避免把桥面等高位大平面误判为地面），
    然后移除：
      1. 距离拟合平面 < dist_threshold 的点（平面内点）
      2. z 低于 拟合平面高度 + z_offset 的点（近地面残留，如带噪声/起伏的地面）

    参数:
        points:         (N,3) float32 点云
        dist_threshold: 平面距离阈值（米），小于该距离视为地面
        n_iter:         RANSAC 迭代次数
        low_ratio:      取 z 最低多少比例的点参与拟合（默认 20%）
        z_offset:       拟合平面高度以上的保留高度（米），彻底清掉地面噪声残留
    返回:
        keep_mask:      (N,) bool，True=保留（非地面点）
    """
    n = len(points)
    if n < 10:
        return np.ones(n, dtype=bool)

    # 取 z 最低 low_ratio 比例的点作为地面候选
    low_count = max(10, int(n * low_ratio))
    candidates = points[np.argpartition(points[:, 2], low_count)[:low_count]]

    rng = np.random.default_rng(seed)
    best_inliers = -1
    best_n = None
    best_d = None

    for _ in range(n_iter):
        idx = rng.choice(len(candidates), 3, replace=False)
        p1, p2, p3 = candidates[idx]
        v1 = p2 - p1
        v2 = p3 - p1
        n_vec = np.cross(v1, v2)
        norm = np.linalg.norm(n_vec)
        if norm < 1e-10:
            continue
        n_vec /= norm
        d = -float(np.dot(n_vec, p1))
        dist = np.abs(points @ n_vec + d)
        inliers = int((dist < dist_threshold).sum())
        if inliers > best_inliers:
            best_inliers = inliers
            best_n = n_vec
            best_d = d

    if best_n is None:
        return np.ones(n, dtype=bool)

    # 平面高度基准（法向量近似竖直时即地面平均高度）
    plane_h = -best_d / (best_n[2] + 1e-12)

    # 移除平面内点 + 近地面残留点
    dist = np.abs(points @ best_n + best_d)
    keep = (dist >= dist_threshold) & (points[:, 2] >= plane_h + z_offset)
    return keep


def height_ground_removal(points, z_threshold=1.0, ground_ratio=0.1):
    """
    高度阈值地面滤除。
    以 z 最低 ground_ratio 比例点的 z 均值作为地面高度基准，
    移除 z < ground_z + z_threshold 的点。

    参数:
        points:        (N,3) float32 点云
        z_threshold:   地面以上保留高度（米）
        ground_ratio:  用于估计地面 z 的最低点比例
    返回:
        keep_mask:     (N,) bool，True=保留
    """
    n = len(points)
    low_count = max(1, int(n * ground_ratio))
    ground_z = float(points[np.argpartition(points[:, 2], low_count)[:low_count], 2].mean())
    return points[:, 2] >= ground_z + z_threshold


def plane_stats(points, keep_mask):
    """打印地面/保留统计。"""
    n = len(points)
    n_keep = int(keep_mask.sum())
    return n, n_keep, n - n_keep
