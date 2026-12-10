# pointcloud_tools 模块化使用说明

## 一、架构总览

代码库按**单一职责**拆分为 6 个独立功能模块 + 5 个 CLI 入口。模块之间仅通过标准函数接口交互，
不共享内部实现，任意模块可独立修改或整体替换而不影响其他模块。

```
┌──────────────────────────────────────────────────────────────┐
│                    CLI 入口（组合编排层）                      │
│   ground_cli / filter_cli / segmentation_cli / colorize_cli / │
│   pipeline_cli                                                │
└──────────────┬──────────────┬──────────────┬──────────────────┘
               ▼              ▼              ▼
┌──────────────┐ ┌──────────────┐ ┌──────────────┐
│  pcd_io      │ │ ground_removal│ │ outlier_removal│   ┌──────────────┐
│  PCD 读写    │ │ 地面滤除      │ │ 浮点清除(SOR) │   │  colorize     │
└──────────────┘ └──────────────┘ └──────────────┘   │  构件着色      │
               ┌──────────────┐ ┌──────────────┐     └──────────────┘
               │  downsample  │ │ segmentation │       ┌──────────────┐
               │ 点云降采样    │ │ 构件分割      │       │  (依赖 pcd_io)│
               └──────────────┘ └──────────────┘       └──────────────┘
```

## 二、标准接口规范

所有模块遵循统一的**掩码/标签**数据交互约定，输入输出均为 numpy 数组：

| 类别 | 输入 | 输出 |
|---|---|---|
| 滤波类模块（地面滤除/浮点清除/降采样） | `points: (N,3) float32` + 参数 | `keep_mask: (N,) bool`（True=保留） |
| 分割模块 | `points: (N,3) float32` + 参数 | `(labels, types)`：`labels:(N,) int`（-1=未分配），`types:{part_id: 'deck'\|'girder'\|'cap'\|'pier'}` |
| 着色模块 | `points, labels, types, n_parts` | `(N,3) float32 RGB`（0~1） |
| IO 模块 | 路径 / 结构化数组 | `(arr, header_info)` / `(N,3)` / 写入点数 |

约定要点：
- 滤波模块返回 `keep_mask` 可直接对结构化点云数组做布尔索引（`arr[keep_mask]`）。
- `keep_mask` 与输入 `points` 等长，顺序一致。
- 分割的 `labels` 与输入 `points` 等长；`types` 以构件 id 为键，与 `labels` 配合使用。
- 所有模块不产生副作用（不读写全局状态），纯函数式接口。

## 三、模块明细

### 1. pcd_io —— PCD 读写
- **功能**：读取/写入 PCD v0.7 二进制点云，提取 xyz。
- **接口**：
  - `read_pcd(path) -> (points_array, header_info)`
  - `write_pcd(path, points_array, header_info=None) -> n`
  - `points_xyz(points_array) -> (N,3) float32`
- **依赖**：numpy, pathlib（无第三方点云库）
- **替换方式**：实现同样三个函数即可替换（如改为支持 ply/las）。

### 2. ground_removal —— 地面滤除
- **功能**：移除点云中的地面平面，保留桥梁等目标结构。
- **接口**：
  - `ransac_ground_removal(points, dist_threshold=0.15, n_iter=100, low_ratio=0.2, z_offset=0.5, seed=42) -> keep_mask`
  - `height_ground_removal(points, z_threshold=1.0, ground_ratio=0.1) -> keep_mask`
- **依赖**：numpy
- **替换方式**：替换成任意平面/地面识别算法，保持返回 `(N,) bool` 即可。

### 3. outlier_removal —— 浮点清除（离群点去除）
- **功能**：按 k 近邻平均距离剔除孤立浮点（SOR 统计离群点）。
- **接口**：
  - `statistical_outlier_removal(points, k=20, std_ratio=2.0) -> keep_mask`
- **依赖**：numpy, scipy.spatial.cKDTree
- **替换方式**：替换为半径滤波/密度滤波等其他离群点算法，保持接口不变。

### 4. downsample —— 点云降采样
- **功能**：体素自适应降采样（稠密区域稀疏化、稀疏区域原样保留）。
- **接口**：
  - `adaptive_downsample(points, voxel_size=0.2, target_per_voxel=20) -> keep_mask`
  - `voxel_density_stats(points, voxel_size) -> (total, dense, max_d, mean_d)`
- **依赖**：numpy
- **替换方式**：替换为随机/网格降采样等算法，保持接口不变。

### 5. segmentation —— 构件分割
- **功能**：按空间位置分割四类桥梁构件（桥墩/盖梁/主梁/桥面板）。
- **接口**：
  - `segment_bridge(points, z_bins=100, top_nudge=0.08, min_girder_xspan=5.0,
    cap_height=2.7, cap_max_xspan=25.0, cap_half_width=8.0,
    pier_neighbor_dist=10.0, cell=2.0, pier_min_span=5.0,
    min_cluster_points=300, pier_group_gap=10.0) -> (labels, types)`
- **依赖**：numpy, scipy.spatial.cKDTree
- **替换方式**：替换为深度学习/聚类等分割算法，保持返回 `(labels, types)` 约定。

### 6. colorize —— 构件着色
- **功能**：按分割标签为构件着色（同类统一、异类区分），输出 RGB PCD。
- **接口**：
  - `colorize(points, labels, types, n_parts) -> (N,3) float32 RGB`
  - `write_rgb_pcd(path, arr, rgb01, header_info=None) -> n`
  - `colored_output_name(model_path) -> str`
  - `TYPE_COLORS: {'deck':红, 'pier':蓝, 'girder':绿, 'cap':橙}`
- **依赖**：numpy, pcd_io
- **替换方式**：替换配色方案时仅修改 `TYPE_COLORS` 或 `colorize`，不影响其他模块。

## 四、CLI 入口

| CLI | 功能 | 调用示例 |
|---|---|---|
| `ground_cli.py` | 地面滤除 | `python3 ground_cli.py in.pcd out.pcd --method ransac --dist 0.15` |
| `filter_cli.py` | 浮点清除+降采样 | `python3 filter_cli.py in.pcd out.pcd --sor-k 20 --voxel 0.2` |
| `segmentation_cli.py` | 分割+着色+验证 | `python3 segmentation_cli.py`（自动选最新模型） |
| `colorize_cli.py` | 构件着色 | `python3 colorize_cli.py model_1209_5` |
| `pipeline_cli.py` | FAST-LIO 一键流程 | `python3 pipeline_cli.py <map_base_path>` |

## 五、组合调用示例（模块级）

```python
import numpy as np
import pointcloud_tools as pct  # 或直接 from pcd_io import ... 等

# 读入
arr, info = pct.read_pcd('model.pcd')
xyz = pct.points_xyz(arr)

# 预处理：浮点清除 → 降采样 → 地面滤除（掩码逐级叠加）
keep = pct.statistical_outlier_removal(xyz, k=20)          # 浮点清除
keep[keep] = pct.adaptive_downsample(xyz[keep], voxel_size=0.2)  # 降采样
keep[keep] = pct.ransac_ground_removal(xyz[keep])          # 地面滤除

# 分割
labels, types = pct.segment_bridge(xyz[keep])

# 着色 + 写出
colors = pct.colorize(xyz[keep], labels, types, len(types))
pct.write_rgb_pcd('color.pcd', arr[keep], colors)
```

## 六、依赖清单

- 运行环境：Python 3.10+，numpy，scipy（仅 outlier_removal / segmentation）
- matplotlib：仅 CLI 可视化（ground_cli/filter_cli 之外的分割/着色 CLI）
- 无第三方点云库（open3d / pcl 均不需要）
