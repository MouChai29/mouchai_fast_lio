#!/usr/bin/env python3
"""
pointcloud_tools —— 桥梁点云处理工具包（模块化架构）

独立功能模块（各自可独立修改/替换）:
    pcd_io            PCD 读写（read_pcd / write_pcd / points_xyz）
    ground_removal    地面滤除（ransac / height）
    outlier_removal   浮点清除（SOR 统计离群点去除）
    downsample        点云降采样（自适应体素降采样）
    segmentation      构件分割（桥墩 / 盖梁 / 主梁 / 桥面板）
    colorize          构件着色（按类型统一/区分颜色）
    live_stats        在线统计量累积器（扫描中增量累积层界/墩位/桥轴，M1）
                      在线 4 类粗分（层带 + 墩位足迹）与体素投票预览（M2）
                      扫描结束评定（快照层界初始化精分 + 粗/精分一致性评定，M3）
                      自动精化预览与分歧区人工确认清单（M4）

CLI 入口:
    ground_cli / filter_cli / segmentation_cli / colorize_cli / pipeline_cli

标准接口约定（详见 MODULE_GUIDE.md）:
    - 滤波类模块: (N,3) points + 参数 -> (N,) bool keep_mask
    - 分割模块:   (N,3) points + 参数 -> (labels, types)
    - 着色模块:   points + labels + types -> (N,3) RGB
"""
from pcd_io import read_pcd, write_pcd, points_xyz
from ground_removal import ransac_ground_removal, height_ground_removal
from outlier_removal import statistical_outlier_removal
from downsample import adaptive_downsample
from segmentation import segment_bridge
from colorize import colorize, write_rgb_pcd, TYPE_COLORS
from live_stats import (LiveStats, CoarseVoter, coarse_labels, COARSE_TYPES,
                        finalize_segmentation, assess_consistency,
                        format_assessment, write_class_pcd, build_review_list,
                        apply_confirmations, refine_preview,
                        BLOCKING_WARNINGS, DEGRADED_WARNINGS, snapshot_status)

__all__ = [
    'read_pcd', 'write_pcd', 'points_xyz',
    'ransac_ground_removal', 'height_ground_removal',
    'statistical_outlier_removal',
    'adaptive_downsample',
    'segment_bridge',
    'colorize', 'write_rgb_pcd', 'TYPE_COLORS',
    'LiveStats', 'CoarseVoter', 'coarse_labels', 'COARSE_TYPES',
    'finalize_segmentation', 'assess_consistency', 'format_assessment',
    'write_class_pcd', 'build_review_list', 'apply_confirmations',
    'refine_preview',
    'BLOCKING_WARNINGS', 'DEGRADED_WARNINGS', 'snapshot_status',
]
