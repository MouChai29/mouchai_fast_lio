#!/usr/bin/env python3
"""
在线统计量累积器（M1）—— 扫描过程中异步累积全局统计量，
扫描结束时可据此初始化 v10 完整分割（M3 评定）与 4 类粗分预览（M2）。

累积内容:
  - 增量 z 直方图：固定 bin 宽，范围扩展时按网格对齐补零（不重采样）
  - 地面 z 估计：z 直方图低分位
  - 层界（girder_bottom / deck_floor / cap_floor）：复用 segmentation._floors_from_hist
  - 墩位：2D 体素列 z 范围/点数 → 垂直跨度判墩 → 邻接聚类 → 同墩组合并
  - 桥轴：墩心 PCA（复用 segmentation._fit_bridge_axis）

M2 接入:
  - coarse_labels()：用快照层界 + 墩位足迹做 4 类粗分（pier/cap/girder/deck）
  - CoarseVoter：按帧累积逐体素类别票，argmax 去抖，write_preview() 输出着色 PCD
  - 告警分级（投票门控）: BLOCKING_WARNINGS → 跳过本块投票；
    DEGRADED_WARNINGS → 照常投票并标记低置信度（跨模型验证其一致率仍 0.97+）

M3 结束评定:
  - finalize_segmentation()：用快照层界初始化批量精分（不重检层界）
  - assess_consistency()：粗分 vs 精分点级/体素级一致性评定，输出混淆矩阵、
    分歧簇（供 M4 自动精化与人工确认）

M4 精化与确认:
  - refine_preview()：以结束精分为权威回灌投票体素，自动精化粗分预览
  - build_review_list()：层界带/未覆盖区/不可解释区/未分类区 → 区域级人工确认清单
  - apply_confirmations()：应用人工决策 accept/keep/reject/set:<type>
  - write_class_pcd()：点/体素中心按 4 类粗标签统一着色输出

设计约束:
  - add_map 按粗体素去重：只有"新体素"内的点进入点数/墩列统计量，
    避免重复扫描区域反复计权（统计量随覆盖增长而收敛）
  - 层界检测用"全部输入点"密度直方图：首访去重会稀释后期才覆盖到的桥面/主梁表面
    （实测同一架次首访点 69% 落在地面带、主梁带仅 7%，层界被拉到地面），
    故层界一律按观测密度加权
  - add_frame 仅记录帧级摘要，不进入全局统计量（帧级快速粗分在 M2 实现）
  - snapshot() 无副作用，可任意时刻调用；返回稀疏/不稳定告警供上层决策
"""
import numpy as np

from segmentation import (_floors_from_hist, _fit_bridge_axis, segment_bridge,
                          _grid_connected_clusters,
                          _fit_floor_trend, _floors_at_x, _TREND_SEG)
from colorize import TYPE_COLORS, NOISE_COLOR, write_rgb_pcd

_OFF = 1 << 20          # 体素索引偏移（支持负坐标），0.4m 体素下约 ±400km
_SHIFT2 = 32            # 2D 列键打包位移


def _voxel_keys3(points, voxel):
    """3D 粗体素键（int64，精确无哈希冲突，|坐标|< OFF*voxel 量程内）。"""
    gx = (np.floor(points[:, 0].astype(np.float64) / voxel) + _OFF).astype(np.int64)
    gy = (np.floor(points[:, 1].astype(np.float64) / voxel) + _OFF).astype(np.int64)
    gz = (np.floor(points[:, 2].astype(np.float64) / voxel) + _OFF).astype(np.int64)
    return (gx << 42) | (gy << 21) | gz


def _voxel_keys2(points, cell):
    """2D 体素列键（int64）。"""
    gx = (np.floor(points[:, 0].astype(np.float64) / cell) + _OFF).astype(np.int64)
    gy = (np.floor(points[:, 1].astype(np.float64) / cell) + _OFF).astype(np.int64)
    return (gx << _SHIFT2) | gy


def _grow_hist(hist, i0, z, bw):
    """增量 z 直方图：网格对齐扩展（补零），不重采样旧计数。返回 (hist, i0)。"""
    i0_new = int(np.floor(float(z.min()) / bw))
    i1 = int(np.floor(float(z.max()) / bw)) + 1
    if hist is None:
        return np.bincount(np.floor(z.astype(np.float64) / bw).astype(np.int64)
                           - i0_new, minlength=i1 - i0_new), i0_new
    cur1 = i0 + len(hist)
    new0, new1 = min(i0, i0_new), max(cur1, i1)
    left, right = i0 - new0, new1 - cur1
    if left or right:
        hist = np.concatenate([np.zeros(left, dtype=np.int64), hist,
                               np.zeros(right, dtype=np.int64)])
        i0 = new0
    idx = np.floor(z.astype(np.float64) / bw).astype(np.int64) - i0
    hist = hist + np.bincount(idx, minlength=len(hist))
    return hist, i0


class LiveStats:
    """流式全局统计量累积器（Python 原型，最终 C++ 固化）。"""

    def __init__(self, voxel=0.4, z_bin=0.1, ground_percentile=1.0,
                 pier_cell=2.0, pier_min_span=5.0, pier_cell_min_pts=10,
                 pier_min_cluster=300, pier_group_gap=10.0,
                 cap_height=2.7, top_nudge=0.05,
                 min_girder_band=1.5, fallback_girder_height=1.7,
                 floor_ratio=0.10, min_top_ratio=0.06, above_margin=0.5,
                 min_unique_points=20000, min_height=3.0):
        """
        参数:
            voxel:             add_map 去重粗体素边长
            z_bin:             z 直方图固定 bin 宽
            ground_percentile: 地面 z 估计分位（%）
            pier_cell:         墩位检测 xy 体素列边长
            pier_min_span:     墩列最小垂直跨度（墩区 z < cap_floor 内）
            pier_cell_min_pts: 单列最小点数
            pier_min_cluster:  邻接簇最小点数
            pier_group_gap:    同一墩组列簇 x 中心最大间距
            cap_height:        盖梁厚度（cap_floor = deck_floor - cap_height）
            top_nudge:         层界下移量（与批量分割一致）
            其余:              层界检测参数，透传 _floors_from_hist
            min_unique_points: 稀疏告警阈值
            min_height:        最小有效高差（z 跨度低于此值告警）
        """
        self.voxel = voxel
        self.z_bin = z_bin
        self.ground_percentile = ground_percentile
        self.pier_cell = pier_cell
        self.pier_min_span = pier_min_span
        self.pier_cell_min_pts = pier_cell_min_pts
        self.pier_min_cluster = pier_min_cluster
        self.pier_group_gap = pier_group_gap
        self.cap_height = cap_height
        self.top_nudge = top_nudge
        self.min_girder_band = min_girder_band
        self.fallback_girder_height = fallback_girder_height
        self.floor_ratio = floor_ratio
        self.min_top_ratio = min_top_ratio
        self.above_margin = above_margin
        self.min_unique_points = min_unique_points
        self.min_height = min_height
        self.reset()

    # ---------- 状态 ----------
    def reset(self):
        """清空累积状态。"""
        self.n_frames = 0
        self.n_frame_points = 0
        self.n_map_updates = 0
        self._n_points = 0
        self._keys = None          # 已入统计的粗体素键（有序 ndarray）
        self._i0 = 0               # 直方图起始 bin 索引（z/bw 的整数网格）
        self._hist = None          # 增量 z 直方图（int64，首访唯一点，输出/守恒用）
        self._dhist = None         # 全部输入点 z 直方图（层界检测用，密度加权）
        self._di0 = 0
        self._xhists = {}          # x 分段键 -> [z 直方图, i0]（纵向层界趋势用）
        self._cols = {}            # 2m 列键 -> [z 数组, ...]（仅新体素点）
        self._frame_zmin = None
        self._frame_zmax = None

    # ---------- 输入 ----------
    def add_frame(self, points):
        """
        帧级输入（/cloud_registered 单帧）：仅记录摘要，不进入全局统计量。
        返回帧内点数。
        """
        pts = np.asarray(points, dtype=np.float32)
        if pts.ndim != 2 or pts.shape[1] < 3 or len(pts) == 0:
            return 0
        self.n_frames += 1
        self.n_frame_points += int(len(pts))
        zmin = float(pts[:, 2].min())
        zmax = float(pts[:, 2].max())
        if self._frame_zmin is None or zmin < self._frame_zmin:
            self._frame_zmin = zmin
        if self._frame_zmax is None or zmax > self._frame_zmax:
            self._frame_zmax = zmax
        return int(len(pts))

    def add_map(self, points, return_new=False):
        """
        累积地图增量输入：按粗体素去重，仅新体素内的点进入全局统计量。
        return_new=True 时返回 (进入统计的点数, 新点数组)，供结束精分累积点集。
        """
        pts = np.asarray(points, dtype=np.float32)
        if pts.ndim != 2 or pts.shape[1] < 3 or len(pts) == 0:
            return (0, pts[:0]) if return_new else 0
        keys = _voxel_keys3(pts, self.voxel)
        # 层界直方图按全部输入点计权（含重复回访），避免首访去重稀释后期表面
        self._add_dz(pts[:, 2])
        self._add_dxz(pts[:, 0], pts[:, 2])
        if self._keys is None:
            mask = np.ones(len(pts), dtype=bool)
        else:
            pos = np.searchsorted(self._keys, keys)
            pos = np.clip(pos, 0, len(self._keys) - 1)
            mask = self._keys[pos] != keys
            if not mask.any():
                return (0, pts[:0]) if return_new else 0
        new_keys = np.unique(keys[mask])
        self._keys = new_keys if self._keys is None else \
            np.union1d(self._keys, new_keys)
        new_pts = pts[mask]
        self._add_z(new_pts[:, 2])
        self._add_columns(new_pts)
        self._n_points += int(len(new_pts))
        self.n_map_updates += 1
        return (int(len(new_pts)), new_pts) if return_new else int(len(new_pts))

    # ---------- 内部累积 ----------
    def _add_z(self, z):
        """首访唯一点 z 直方图（输出与计数守恒用）。"""
        self._hist, self._i0 = _grow_hist(self._hist, self._i0, z, self.z_bin)

    def _add_dz(self, z):
        """全部输入点 z 直方图（层界检测用，按观测密度加权）。"""
        self._dhist, self._di0 = _grow_hist(self._dhist, self._di0, z, self.z_bin)

    def _add_dxz(self, x, z):
        """按 x 分段（_TREND_SEG）的密度 z 直方图（纵向层界趋势用）。"""
        seg = np.floor(x.astype(np.float64) / _TREND_SEG).astype(np.int64)
        for kk in np.unique(seg):
            m = seg == kk
            h, i0 = self._xhists.get(int(kk), (None, 0))
            self._xhists[int(kk)] = _grow_hist(h, i0, z[m], self.z_bin)

    def _add_columns(self, pts):
        """把新点按 2m xy 列分组存 z 数组（供墩位统计）。"""
        cell = self.pier_cell
        ck = _voxel_keys2(pts, cell)
        z = pts[:, 2]
        uniq, inv = np.unique(ck, return_inverse=True)
        order = np.argsort(inv, kind='stable')
        inv_s = inv[order]
        z_s = z[order]
        bounds = np.flatnonzero(np.diff(inv_s)) + 1
        starts = np.concatenate(([0], bounds))
        ends = np.concatenate((bounds, [len(z_s)]))
        for a, b in zip(starts, ends):
            key = int(uniq[inv_s[a]])
            arrs = self._cols.get(key)
            if arrs is None:
                self._cols[key] = [z_s[a:b].copy()]
            else:
                arrs.append(z_s[a:b].copy())

    # ---------- 墩位 ----------
    def _pier_components(self, cap_floor):
        """
        由 2m 列的 z 数组识别桥墩列并做邻接聚类。
        返回 [{center(x,y), count, zmin, zmax, cells}]（未按墩组合并）。
        """
        cell = self.pier_cell
        act = {}
        for key, arrs in self._cols.items():
            if not arrs:
                continue
            z = np.concatenate(arrs)
            zb = z[z < cap_floor]
            if len(zb) < self.pier_cell_min_pts:
                continue
            if float(zb.max() - zb.min()) < self.pier_min_span:
                continue
            gx = key >> _SHIFT2
            gy = key & ((1 << _SHIFT2) - 1)
            act[(gx, gy)] = (int(len(zb)), float(zb.min()), float(zb.max()))

        comps = []
        visited = set()
        for c0 in act:
            if c0 in visited:
                continue
            visited.add(c0)
            stack = [c0]
            cells = []
            while stack:
                c = stack.pop()
                cells.append(c)
                for dx in (-1, 0, 1):
                    for dy in (-1, 0, 1):
                        nc = (c[0] + dx, c[1] + dy)
                        if nc in act and nc not in visited:
                            visited.add(nc)
                            stack.append(nc)
            tot = sum(act[c][0] for c in cells)
            if tot < self.pier_min_cluster:
                continue
            wsum = 0.0
            cx = cy = 0.0
            zmin, zmax = np.inf, -np.inf
            for c in cells:
                cnt, zmn, zmx = act[c]
                px = (c[0] - _OFF + 0.5) * cell
                py = (c[1] - _OFF + 0.5) * cell
                cx += cnt * px
                cy += cnt * py
                wsum += cnt
                zmin = min(zmin, zmn)
                zmax = max(zmax, zmx)
            comps.append({
                'center': (cx / wsum, cy / wsum),
                'radius': float(max(
                    np.hypot((c[0] - _OFF + 0.5) * cell - cx / wsum,
                             (c[1] - _OFF + 0.5) * cell - cy / wsum)
                    for c in cells) + cell * np.sqrt(2) / 2.0),
                'count': int(tot), 'zmin': float(zmin),
                'zmax': float(zmax), 'cells': len(cells),
            })
        return comps

    def _pier_groups(self, comps):
        """同一墩组的列簇按 x 中心间距合并（与批量分割 _group_pier_columns 一致）。"""
        if not comps:
            return []
        order = sorted(range(len(comps)), key=lambda i: comps[i]['center'][0])
        groups = []
        cur = [order[0]]
        for i in order[1:]:
            if comps[i]['center'][0] - comps[cur[-1]]['center'][0] <= self.pier_group_gap:
                cur.append(i)
            else:
                groups.append(cur)
                cur = [i]
        groups.append(cur)
        out = []
        for g in groups:
            wsum = sum(comps[i]['count'] for i in g)
            cx = sum(comps[i]['count'] * comps[i]['center'][0] for i in g) / wsum
            cy = sum(comps[i]['count'] * comps[i]['center'][1] for i in g) / wsum
            out.append({
                'center': (cx, cy),
                'radius': float(max(
                    np.hypot(comps[i]['center'][0] - cx,
                             comps[i]['center'][1] - cy) + comps[i]['radius']
                    for i in g)),
                'count': int(wsum),
                'zmin': min(comps[i]['zmin'] for i in g),
                'zmax': max(comps[i]['zmax'] for i in g),
                'cells': sum(comps[i]['cells'] for i in g),
            })
        return out

    # ---------- 快照 ----------
    def snapshot(self):
        """
        输出当前统计量快照（无副作用）。
        返回 dict: 累积点数/体素数、z 直方图、层界、地面 z、墩位、桥轴、告警。
        """
        warnings = []
        out = {
            'n_points': self._n_points,
            'n_frames': self.n_frames,
            'n_frame_points': self.n_frame_points,
            'n_map_updates': self.n_map_updates,
            'n_voxels': 0 if self._keys is None else int(len(self._keys)),
            'frame_z_range': None,
            'z_range': None,
            'z_hist': None,
            'z_edges': None,
            'girder_bottom': None,
            'deck_floor': None,
            'cap_floor': None,
            'floor_trend': None,
            'ground_z': None,
            'pier_count': 0,
            'pier_centers': np.zeros((0, 2), dtype=np.float64),
            'pier_spans': [],
            'pier_radii': [],
            'axis_origin': None,
            'axis_angle_deg': None,
            'warnings': warnings,
        }
        if self._frame_zmin is not None:
            out['frame_z_range'] = (self._frame_zmin, self._frame_zmax)
        if self._hist is None or self._n_points == 0:
            warnings.append('empty')
            return out

        bw = self.z_bin
        hist = self._hist.copy()
        edges = (self._i0 + np.arange(len(hist) + 1)) * bw
        total = int(hist.sum())
        lo, hi = float(edges[0]), float(edges[-1])
        out['z_range'] = (lo, hi)
        out['z_hist'] = hist
        out['z_edges'] = edges

        # 地面 z：直方图低分位 bin 下缘
        cum = np.cumsum(hist)
        gi = int(np.searchsorted(cum, self.ground_percentile / 100.0 * total))
        gi = min(max(gi, 0), len(hist) - 1)
        out['ground_z'] = float(edges[gi])

        # 层界：一律用"全部输入点"密度直方图。首访去重直方图会被近距表面主导：
        # 实测同一架次在线首访点 69% 落在地面带、主梁带仅 7%（首访时远距主梁
        # 每体素只有 1~2 点，而近距地面成片进入），层界被拉到 z≈0 且不再触发
        # 任何阻塞告警（deck 被钳制到 girder+1.5 时旧判定漏检），墩位/投票/精分
        # 随之整体错位。层界按观测密度加权，与批量分割标定一致。
        dhist = hist if self._dhist is None else self._dhist
        dedges = edges if self._dhist is None else \
            (self._di0 + np.arange(len(dhist) + 1)) * bw

        def _floors(h, e):
            return _floors_from_hist(
                h, e, top_nudge=self.top_nudge,
                min_top_ratio=self.min_top_ratio, above_margin=self.above_margin,
                min_girder_band=self.min_girder_band,
                fallback_girder_height=self.fallback_girder_height,
                floor_ratio=self.floor_ratio)

        deck_floor, girder_bottom = _floors(dhist, dedges)
        used_hist, used_edges = dhist, dedges
        cap_floor = deck_floor - self.cap_height
        if girder_bottom < cap_floor:
            girder_bottom = cap_floor  # 与 segment_bridge 一致，防止空带
        out['deck_floor'] = float(deck_floor)
        out['girder_bottom'] = float(girder_bottom)
        out['cap_floor'] = float(cap_floor)

        # 纵向层界趋势（T1）：x 分段密度直方图求段层界 → 稳健拟合 z=a*x+b
        if self._xhists:
            xs, ds, gs, ns = [], [], [], []
            for kk in sorted(self._xhists):
                h, i0 = self._xhists[kk]
                e = (i0 + np.arange(len(h) + 1)) * bw
                d, g = _floors(h, e)
                xs.append((kk + 0.5) * _TREND_SEG)
                ds.append(d)
                gs.append(g)
                ns.append(int(h.sum()))
            out['floor_trend'] = _fit_floor_trend(xs, ds, gs, ns, deck_floor,
                                                  girder_bottom)

        # 墩位 + 桥轴
        comps = self._pier_components(cap_floor)
        groups = self._pier_groups(comps)
        out['pier_count'] = len(groups)
        if groups:
            out['pier_centers'] = np.array([g['center'] for g in groups],
                                           dtype=np.float64)
            out['pier_spans'] = [(g['zmin'], g['zmax']) for g in groups]
            out['pier_radii'] = [g['radius'] for g in groups]
            if len(groups) >= 2:
                fit = _fit_bridge_axis(out['pier_centers'])
                if fit is not None:
                    origin, axis, _ = fit
                    out['axis_origin'] = origin
                    out['axis_angle_deg'] = float(
                        np.degrees(np.arctan2(axis[1], axis[0])) % 180.0)

        # 稀疏 / 不稳定告警
        if total < self.min_unique_points:
            warnings.append('sparse')
        if hi - lo < self.min_height:
            warnings.append('insufficient_height')
        if float(used_hist.max()) < 0.02 * float(used_hist.sum()):
            warnings.append('weak_dominant_floor')
        # 仅在主峰上方确无显著候选时告警；谷底恰好等于 girder+fallback 属误报
        dw = float(used_edges[1] - used_edges[0])
        peak_i = int(np.argmax(used_hist))
        above = used_edges[:-1] > float(used_edges[peak_i]) + dw / 2 + self.above_margin
        if (abs((deck_floor - girder_bottom) - self.fallback_girder_height) < 1e-6
                and not (used_hist[above] >= self.min_top_ratio * used_hist[peak_i]).any()):
            warnings.append('deck_floor_fallback')
        if not groups:
            warnings.append('no_piers')
        elif len(groups) < 2:
            warnings.append('few_piers')
        elif out['axis_angle_deg'] is None:
            warnings.append('no_axis')
        return out


# ================= M2: 4 类粗分 + 体素投票预览 =================
COARSE_TYPES = {0: 'pier', 1: 'cap', 2: 'girder', 3: 'deck'}
COARSE_OTHER = -1

# 快照告警分级（投票门控策略）:
#   BLOCKING —— 层界/几何不可靠（层界缺失或退化），跳过本块投票
#   DEGRADED —— 统计量偏弱/覆盖不全，分类仍可用：照常投票并标记低置信度
# 按分块回放验证: sparse/few_piers 若跳过投票，异常模型一致率仅 0.01~0.07；
# 降级投票后达 0.85~0.98，故不再阻断
BLOCKING_WARNINGS = {'insufficient_height', 'weak_dominant_floor',
                     'deck_floor_fallback'}
DEGRADED_WARNINGS = {'sparse', 'no_piers', 'few_piers', 'no_axis'}


def snapshot_status(warnings):
    """快照可用性分级：'ok' / 'degraded'（低置信度，可投票）/ 'blocked'（跳过）。"""
    w = set(warnings)
    if w & BLOCKING_WARNINGS:
        return 'blocked'
    if w & DEGRADED_WARNINGS:
        return 'degraded'
    return 'ok'


def coarse_labels(points, snap, pier_margin=1.5):
    """
    4 类在线粗分（层带 + 局部几何）:
      deck   : z >= deck_floor
      girder : girder_bottom <= z < deck_floor
      cap    : cap_floor <= z < girder_bottom
      pier   : z < cap_floor 且落在墩位足迹内（墩心距 <= 足迹半径 + pier_margin）
      other  : 其余（地面/离群/未定）
    有纵向趋势（快照 floor_trend）时层界按 x 逐点取值，用于长桥纵向落差。
    粗标签仅用于扫描中预览与一致性评定，不参与最终分割精度。
    """
    pts = np.asarray(points, dtype=np.float32)
    labs = np.full(len(pts), COARSE_OTHER, dtype=int)
    if pts.ndim != 2 or len(pts) == 0 or snap.get('deck_floor') is None:
        return labs
    z = pts[:, 2]
    trend = snap.get('floor_trend')
    if trend is not None:
        ch = float(snap['deck_floor']) - float(snap['cap_floor'])
        zd, zg, zc = _floors_at_x(pts[:, 0], trend, ch)
    else:
        zd = np.full(len(pts), float(snap['deck_floor']))
        zg = np.full(len(pts), float(snap['girder_bottom']))
        zc = np.full(len(pts), float(snap['cap_floor']))
    labs[z >= zd] = 3
    band = (z >= zg) & (z < zd)
    labs[band] = 2
    band = (z >= zc) & (z < zg)
    labs[band] = 1
    below = z < zc
    centers = snap.get('pier_centers')
    radii = snap.get('pier_radii')
    if below.any() and centers is not None and len(centers) > 0 and radii:
        inside = np.zeros(len(pts), dtype=bool)
        for c, r in zip(centers, radii):
            rr = (float(r) + pier_margin) ** 2
            inside |= ((pts[:, 0] - c[0]) ** 2 + (pts[:, 1] - c[1]) ** 2) <= rr
        labs[below & inside] = 0
    return labs


class CoarseVoter:
    """4 类粗分体素投票器：跨帧累积逐体素类别票，argmax 去抖后供预览/评定。"""

    N_CLASSES = 4

    def __init__(self, voxel=0.3):
        self.voxel = voxel
        self.reset()

    def reset(self):
        self._keys = None      # 有序 int64 体素键
        self._votes = None     # (N,5) int32：4 类 + other
        self.n_frames = 0
        self.n_points = 0

    def add(self, points, labels):
        """累积一帧粗分票。labels: 0..3 或 -1(other)。返回投票点数。"""
        pts = np.asarray(points, dtype=np.float32)
        labs = np.asarray(labels, dtype=int)
        if (pts.ndim != 2 or pts.shape[1] < 3 or len(pts) == 0
                or len(labs) != len(pts)):
            return 0
        keys = _voxel_keys3(pts, self.voxel)
        uni, inv = np.unique(keys, return_inverse=True)
        cls = np.where(labs < 0, self.N_CLASSES, labs)
        counts = np.zeros((len(uni), self.N_CLASSES + 1), dtype=np.int32)
        np.add.at(counts, (inv, cls), 1)
        if self._keys is None:
            self._keys = uni
            self._votes = counts
        else:
            pos = np.searchsorted(self._keys, uni)
            exist = self._keys[np.clip(pos, 0, len(self._keys) - 1)] == uni
            self._votes[pos[exist]] += counts[exist]
            if (~exist).any():
                allk = np.concatenate([self._keys, uni[~exist]])
                allv = np.concatenate([self._votes, counts[~exist]])
                order = np.argsort(allk)
                self._keys = allk[order]
                self._votes = allv[order]
        self.n_frames += 1
        self.n_points += int(len(pts))
        return int(len(pts))

    def snapshot(self):
        """投票结果快照：体素中心、argmax 类别(-1=other)、置信度、票数。"""
        out = {
            'n_voxels': 0, 'n_frames': self.n_frames,
            'n_points': self.n_points,
            'centers': np.zeros((0, 3), dtype=np.float32),
            'labels': np.zeros(0, dtype=int),
            'confidence': np.zeros(0, dtype=np.float32),
            'votes': np.zeros((0, self.N_CLASSES + 1), dtype=np.int32),
        }
        if self._keys is None or len(self._keys) == 0:
            return out
        votes = self._votes
        best = votes.argmax(1)
        conf = votes[np.arange(len(votes)), best] / np.maximum(votes.sum(1), 1)
        labels = np.where(best < self.N_CLASSES, best, COARSE_OTHER)
        gx = (self._keys >> 42)
        gy = ((self._keys >> 21) & ((1 << 21) - 1))
        gz = (self._keys & ((1 << 21) - 1))
        centers = ((np.column_stack([gx, gy, gz]).astype(np.float64) - _OFF)
                   + 0.5) * self.voxel
        out.update({
            'n_voxels': int(len(self._keys)),
            'centers': centers.astype(np.float32),
            'labels': labels,
            'confidence': conf.astype(np.float32),
            'votes': votes,
        })
        return out

    def labels_for(self, points):
        """按已投票体素给任意点查询粗标签（未命中体素为 -1）。"""
        pts = np.asarray(points, dtype=np.float32)
        out = np.full(len(pts), COARSE_OTHER, dtype=int)
        if self._keys is None or len(pts) == 0:
            return out
        keys = _voxel_keys3(pts, self.voxel)
        pos = np.searchsorted(self._keys, keys)
        pos_c = np.clip(pos, 0, len(self._keys) - 1)
        hit = (pos < len(self._keys)) & (self._keys[pos_c] == keys)
        best = self._votes.argmax(1)
        voted = np.where(best < self.N_CLASSES, best, COARSE_OTHER)
        out[hit] = voted[pos[hit]]
        return out

    def write_preview(self, path):
        """把投票后的体素中心按粗类着色写为 RGB PCD（预览）。返回点数。"""
        snap = self.snapshot()
        return write_class_pcd(path, snap['centers'], snap['labels'])


# ================= M3: 结束评定 =================
TYPE_TO_COARSE = {t: k for k, t in COARSE_TYPES.items()}


def finalize_segmentation(points, snap, **seg_kwargs):
    """
    扫描结束精分：用在线快照层界初始化批量分割（v10），
    免去结束时重新检测层界，保证与在线粗分的层带一致。
    返回 (labels, types)，语义同 segment_bridge。
    """
    pts = np.asarray(points, dtype=np.float32)
    if (snap.get('deck_floor') is not None
            and snap.get('girder_bottom') is not None):
        seg_kwargs.setdefault(
            'floors', (float(snap['deck_floor']), float(snap['girder_bottom'])))
    return segment_bridge(pts, **seg_kwargs)


def _fine_to_coarse(fine_labels, fine_types):
    """精分构件标签 -> 4 类粗分标签（未分配/噪声为 other=-1）。"""
    out = np.full(len(fine_labels), COARSE_OTHER, dtype=int)
    for k, t in fine_types.items():
        c = TYPE_TO_COARSE.get(t)
        if c is not None:
            out[fine_labels == k] = c
    return out


def _pair_counts(coarse, fine):
    """分歧点类别对统计：{'粗类->精类': 点数}。"""
    out = {}
    for c, f in zip(coarse.tolist(), fine.tolist()):
        key = f'{COARSE_TYPES.get(c, "other")}->{COARSE_TYPES.get(f, "other")}'
        out[key] = out.get(key, 0) + 1
    return out


def _bbox(pts):
    if len(pts) == 0:
        return None
    return [[float(v) for v in pts.min(0)], [float(v) for v in pts.max(0)]]


def assess_consistency(coarse, fine_labels, fine_types, points, snap=None,
                       boundary=0.5, cluster_voxel=2.0, min_cluster=10, top_n=10):
    """
    结束评定：在线粗分 vs 结束精分的一致性评定。

    参数:
        coarse:       点级粗分标签（-1..3，来自 coarse_labels 或 labels_for）
        fine_labels:  segment_bridge 输出的构件标签（-1=未分配）
        fine_types:   segment_bridge 输出的 {id: 'pier'|'cap'|'girder'|'deck'}
        points:       (N,3) 点云
        snap:         可选快照，提供层界以定位"层界带"分歧
        boundary:     层界判定带宽（m）
        cluster_voxel: 不可解释分歧的聚簇体素边长（2m，避免薄带碎簇）
        min_cluster:  不可解释分歧簇最小点数
        top_n:        返回的最大分歧簇数
    返回 dict（可 JSON 序列化）:
        n_points / n_disagree / agreement
        confusion: 5x4（行=粗分 [-1,0,1,2,3]，列=精分四类）
        per_class: {type: {n, agree, rate}}（以精分为参照）
        groups: {'floor': {层界名: {n, pairs, bbox}},
                 'uncovered': {n, pairs, bbox} | None,
                 'unexplained': {n, pairs, bbox} | None}
            层界带分歧按层界分组；uncovered = 粗分未覆盖(other)但精分有效；
            unexplained = 既非层界带也非未覆盖（M4 需重点人工确认的部分）
        clusters / n_clusters: unexplained 分歧的体素簇（局部错分才成簇）
        boundary_ratio / uncovered_ratio / explained_ratio: 分歧原因占比
    """
    pts = np.asarray(points, dtype=np.float32)
    coarse = np.asarray(coarse, dtype=int)
    fine = _fine_to_coarse(fine_labels, fine_types)
    n = len(pts)
    agree = coarse == fine
    dis = ~agree
    rep = {
        'n_points': int(n),
        'n_disagree': int(dis.sum()),
        'agreement': float(agree.mean()) if n else 0.0,
        'confusion': [[0] * 4 for _ in range(5)],
        'per_class': {},
        'groups': {'floor': {}, 'uncovered': None, 'unexplained': None},
        'clusters': [],
        'n_clusters': 0,
        'boundary_ratio': None,
        'uncovered_ratio': None,
        'explained_ratio': None,
    }
    if n == 0:
        return rep
    # 混淆矩阵（仅精分有效标签列）
    m = fine >= 0
    if m.any():
        cm = np.bincount((coarse[m] + 1) * 4 + fine[m],
                         minlength=20).reshape(5, 4)
        rep['confusion'] = cm.tolist()
    for k, t in COARSE_TYPES.items():
        rk = fine == k
        rep['per_class'][t] = {
            'n': int(rk.sum()),
            'agree': int((agree & rk).sum()),
            'rate': float(agree[rk].mean()) if rk.any() else float('nan'),
        }
    if not dis.any():
        return rep
    dpts = pts[dis]
    dcoarse = coarse[dis]
    dfine = fine[dis]
    floors = []
    if snap is not None:
        floors = [(k, float(snap[k]))
                  for k in ('cap_floor', 'girder_bottom', 'deck_floor')
                  if snap.get(k) is not None]
    near = np.zeros(len(dpts), dtype=bool)
    nearest = np.full(len(dpts), -1, dtype=int)
    if floors:
        fz = np.array([v for _, v in floors])
        dmat = np.abs(dpts[:, 2][:, None] - fz[None, :])
        nearest = dmat.argmin(1)
        near = dmat[np.arange(len(dpts)), nearest] <= boundary
    unc = (dcoarse == COARSE_OTHER) & (dfine >= 0)
    unexplained = ~(near | unc)
    # 按分歧原因分组（薄带分歧宁可按层界聚合，不做碎簇）
    for j, (name, _fz) in enumerate(floors):
        mj = near & (nearest == j)
        if mj.any():
            rep['groups']['floor'][name] = {
                'n': int(mj.sum()),
                'pairs': _pair_counts(dcoarse[mj], dfine[mj]),
                'bbox': _bbox(dpts[mj]),
            }
    if unc.any():
        rep['groups']['uncovered'] = {
            'n': int(unc.sum()),
            'pairs': _pair_counts(dcoarse[unc], dfine[unc]),
            'bbox': _bbox(dpts[unc]),
        }
    if unexplained.any():
        rep['groups']['unexplained'] = {
            'n': int(unexplained.sum()),
            'pairs': _pair_counts(dcoarse[unexplained], dfine[unexplained]),
            'bbox': _bbox(dpts[unexplained]),
        }
    rep['boundary_ratio'] = float(near.mean()) if floors else None
    rep['uncovered_ratio'] = float(unc.mean())
    rep['explained_ratio'] = float((near | unc).mean())
    # 不可解释分歧：2m 体素聚簇（局部块状错分才成簇）
    if unexplained.any():
        upts = dpts[unexplained]
        ucoarse = dcoarse[unexplained]
        ufine = dfine[unexplained]
        keys = _voxel_keys3(upts, cluster_voxel)
        _uniq, inv = np.unique(keys, return_inverse=True)
        order = np.argsort(inv, kind='stable')
        bounds = np.flatnonzero(np.diff(inv[order])) + 1
        starts = np.concatenate(([0], bounds))
        ends = np.concatenate((bounds, [len(order)]))
        sizes = ends - starts
        rep['n_clusters'] = int((sizes >= min_cluster).sum())
        sel = np.flatnonzero(sizes >= min_cluster)
        recs = []
        for a, b in zip(starts[sel], ends[sel]):
            idx = order[a:b]
            c_best = int(np.bincount(ucoarse[idx] + 1, minlength=5).argmax()) - 1
            f_best = int(np.bincount(ufine[idx] + 1, minlength=5).argmax()) - 1
            rec = {
                'n': int(b - a),
                'center': [float(v) for v in upts[idx].mean(0)],
                'z_range': [float(upts[idx, 2].min()), float(upts[idx, 2].max())],
                'coarse': COARSE_TYPES.get(c_best, 'other'),
                'fine': COARSE_TYPES.get(f_best, 'other'),
            }
            if floors:
                dd = [(abs(rec['center'][2] - fz_), name)
                      for name, fz_ in floors]
                rec['floor_dist'], rec['nearest_floor'] = min(dd)[0], min(dd)[1]
            recs.append(rec)
        recs.sort(key=lambda r: -r['n'])
        rep['clusters'] = recs[:top_n]
    return rep


def _top_pairs(pairs, k=3):
    items = sorted(pairs.items(), key=lambda kv: -kv[1])[:k]
    return '，'.join(f'{name} {cnt:,}' for name, cnt in items)


def format_assessment(rep, max_clusters=6):
    """把评定报告格式化为可读文本（供日志/控制台）。"""
    lines = [f"一致性 {rep['agreement']:.3f}"
             f"（分歧 {rep['n_disagree']:,}/{rep['n_points']:,} 点）"]
    for t in COARSE_TYPES.values():
        pc = rep['per_class'].get(t)
        if pc and pc['n']:
            lines.append(f"  {t:6s} 精分 {pc['n']:7d} 点，粗分一致率 {pc['rate']:.3f}")
    if rep['boundary_ratio'] is not None:
        lines.append(f"  分歧位于层界带 {rep['boundary_ratio']:.1%}，"
                     f"粗分未覆盖 {rep['uncovered_ratio']:.1%}，"
                     f"合计可解释 {rep['explained_ratio']:.1%}")
    for name, g in rep['groups']['floor'].items():
        lines.append(f"  层界 {name} 带分歧 {g['n']:,} 点：{_top_pairs(g['pairs'])}")
    g = rep['groups']['uncovered']
    if g:
        lines.append(f"  粗分未覆盖 {g['n']:,} 点：{_top_pairs(g['pairs'])}")
    g = rep['groups']['unexplained']
    if g:
        x0, y0, z0 = g['bbox'][0]
        x1, y1, z1 = g['bbox'][1]
        lines.append(f"  不可解释分歧 {g['n']:,} 点：{_top_pairs(g['pairs'])}  "
                     f"包围盒 x[{x0:.1f},{x1:.1f}] y[{y0:.1f},{y1:.1f}] "
                     f"z[{z0:.2f},{z1:.2f}]")
    if rep['n_clusters']:
        lines.append(f"  不可解释分歧簇 {rep['n_clusters']} 个（局部块状错分）")
    for i, c in enumerate(rep['clusters'][:max_clusters], 1):
        x, y, z = c['center']
        extra = ''
        if 'nearest_floor' in c:
            extra = f"  近{c['nearest_floor']} {c['floor_dist']:.2f}m"
        lines.append(f"    #{i} n={c['n']:5d} ({x:7.1f}, {y:7.1f}, {z:5.2f}) "
                     f"{c['coarse']:>6s}->{c['fine']:<6s}{extra}")
    return '\n'.join(lines)


# ================= M4: 自动精化 + 分歧区人工确认 =================
def write_class_pcd(path, centers, labels):
    """把点/体素中心按 4 类粗标签着色写为 RGB PCD。返回点数。"""
    pts = np.asarray(centers, dtype=np.float32)
    labs = np.asarray(labels, dtype=int)
    n = len(pts)
    if n == 0 or len(labs) != n:
        return 0
    dt = np.dtype([('x', '<f4'), ('y', '<f4'), ('z', '<f4')])
    arr = np.zeros(n, dtype=dt)
    arr['x'], arr['y'], arr['z'] = pts.T
    colors = np.tile(NOISE_COLOR, (n, 1)).astype(np.float32)
    for k, t in COARSE_TYPES.items():
        colors[labs == k] = TYPE_COLORS[t]
    return write_rgb_pcd(path, arr, colors)


def build_review_list(rep, points, coarse, fine_labels, fine_types, snap=None,
                      boundary=0.5, voxel=2.0, min_cluster=20, max_items=50):
    """
    由评定报告生成区域级人工确认清单（M4）。

    清单项:
      - 层界带（floor_band）: 每层界整带一项。分歧来自层界体素化薄带，
        精分应以在线层界为准，默认 decision='accept'
      - 粗分未覆盖区（uncovered）: 粗分 other 但精分有效，按连通体素聚成
        局部区域，默认 decision='accept'（采纳精分填充结果）
      - 不可解释区（unexplained）: 既非层界带也非未覆盖的局部块状错分，
        建议人工复核（suggest='review'），默认 decision='keep'（保持现状）
      - 未分类区（unclassified）: 精分保持未分类（主梁带及以上残留无近邻构件
        可归，不再兜底归盖梁），建议人工复核（suggest='review'），
        默认 decision='keep'（保持未分类）

    参数:
        rep:         assess_consistency 的输出
        points:      (N,3) 点云
        coarse:      (N,) 点级粗分标签（-1..3，投票级或规则级）
        fine_labels: 精分构件标签
        fine_types:  精分 {id: type}
        snap:        快照（提供层界 z，用于定位层界带）
        boundary:    层界判定带宽（m）
        voxel:       区域聚簇体素边长（m）
        min_cluster: 区域项最小点数（小于此值不列入清单）
        max_items:   清单最大项数（按点数降序截断）
    返回 list[dict]（可 JSON 序列化），按点数降序编号:
        {id, kind, n, pairs, bbox, center, suggest, decision, floor?}
        decision 取值: 'accept' | 'keep' | 'reject' | 'set:<type>'
    """
    pts = np.asarray(points, dtype=np.float32)
    coarse = np.asarray(coarse, dtype=int)
    fine = _fine_to_coarse(fine_labels, fine_types)
    n = len(pts)
    items = []
    if n == 0 or len(coarse) != n or len(fine) != n:
        return items
    dis = coarse != fine
    floors = []
    if snap is not None:
        floors = [(k, float(snap[k]))
                  for k in ('cap_floor', 'girder_bottom', 'deck_floor')
                  if snap.get(k) is not None]
    near = np.zeros(n, dtype=bool)
    nearest = np.full(n, -1, dtype=int)
    if floors:
        fz = np.array([v for _, v in floors])
        dmat = np.abs(pts[:, 2][:, None] - fz[None, :])
        nearest = dmat.argmin(1)
        near = dmat[np.arange(n), nearest] <= boundary
    unc = dis & (coarse == COARSE_OTHER) & (fine >= 0)
    unexplained = dis & ~near & ~unc
    # 1) 层界带：整带一项（pairs/bbox 直接取评定报告，保证与 M3 一致）
    for j, (name, _fz) in enumerate(floors):
        m = dis & near & (nearest == j)
        if not m.any():
            continue
        g = rep.get('groups', {}).get('floor', {}).get(name)
        items.append({
            'kind': 'floor_band', 'floor': name,
            'n': int(m.sum()),
            'pairs': g['pairs'] if g else _pair_counts(coarse[m], fine[m]),
            'bbox': g['bbox'] if g else _bbox(pts[m]),
            'center': [float(v) for v in pts[m].mean(0)],
            'suggest': 'accept', 'decision': 'accept',
        })
    # 2) 未覆盖 / 不可解释：连通体素聚簇 → 局部区域项
    for kind, m, suggest, decision in (
            ('uncovered', unc, 'accept', 'accept'),
            ('unexplained', unexplained, 'review', 'keep')):
        if int(m.sum()) < min_cluster:
            continue
        sub_pts = pts[m]
        sub_coarse = coarse[m]
        sub_fine = fine[m]
        cl, ncl = _grid_connected_clusters(sub_pts, cell=voxel,
                                           min_size=min_cluster)
        for cid in range(ncl):
            cm = cl == cid
            if int(cm.sum()) < min_cluster:
                continue
            cpts = sub_pts[cm]
            items.append({
                'kind': kind,
                'n': int(cm.sum()),
                'pairs': _pair_counts(sub_coarse[cm], sub_fine[cm]),
                'bbox': _bbox(cpts),
                'center': [float(v) for v in cpts.mean(0)],
                'suggest': suggest, 'decision': decision,
            })
    # 3) 未分类（主梁带及以上残留无近邻构件）：不再兜底归盖梁，保持未分类
    fine_raw = np.asarray(fine_labels, dtype=int)
    zg = None
    if snap is not None and snap.get('deck_floor') is not None:
        trend = snap.get('floor_trend')
        if trend is not None:
            ch = float(snap['deck_floor']) - float(snap['cap_floor'])
            _, zg, _ = _floors_at_x(pts[:, 0], trend, ch)
        else:
            zg = np.full(n, float(snap['girder_bottom']))
    uncls = fine_raw < 0
    if zg is not None:
        uncls &= pts[:, 2] >= zg
    if int(uncls.sum()) >= min_cluster:
        sub_pts = pts[uncls]
        sub_coarse = coarse[uncls]
        cl, ncl = _grid_connected_clusters(sub_pts, cell=voxel,
                                           min_size=min_cluster)
        for cid in range(ncl):
            cm = cl == cid
            if int(cm.sum()) < min_cluster:
                continue
            cpts = sub_pts[cm]
            items.append({
                'kind': 'unclassified',
                'n': int(cm.sum()),
                'pairs': _pair_counts(sub_coarse[cm],
                                      np.full(int(cm.sum()), COARSE_OTHER)),
                'bbox': _bbox(cpts),
                'center': [float(v) for v in cpts.mean(0)],
                'suggest': 'review', 'decision': 'keep',
            })
    items.sort(key=lambda it: -it['n'])
    items = items[:max_items]
    for i, it in enumerate(items, 1):
        it['id'] = i
    return items


def apply_confirmations(fine_labels, fine_types, points, items, coarse=None,
                        snap=None):
    """
    应用人工确认清单的决策（M4）。

    决策语义（按区域作用）:
        'accept' / 'keep' / 空 → 保持精分结果不变
        'reject'              → 区域内点置为未分配(-1)
        'set:<type>'          → 区域内点归入同类构件（区域内点数最多者）；
                                 无同类构件时新建构件 id 并写入 types
    区域范围:
        items 的 bbox；提供 coarse（点级粗分标签）时限定为粗/精分分歧点，
        避免区域内正常邻居点被一并误改（未覆盖区常呈贯穿全桥的稀疏壳层）；
        同时提供 snap 时按清单项类型进一步精确限定：
        层界带→层界带分歧点，uncovered→粗分未覆盖点，unexplained→不可解释点。
    参数:
        fine_labels: 精分构件标签（不被修改）
        fine_types:  精分 {id: type}（不被修改）
        points:      (N,3) 点云
        items:       确认清单（build_review_list 输出，可含人工修改后的 decision）
        coarse:      可选 (N,) 点级粗分标签
        snap:        可选快照（提供层界，用于精确定位层界带项）
    返回 (new_labels, new_types, n_changed)
    """
    pts = np.asarray(points, dtype=np.float32)
    labels = np.asarray(fine_labels, dtype=int).copy()
    types = dict(fine_types)
    if len(labels) != len(pts):
        raise ValueError('fine_labels 与 points 点数不一致')
    dis = unc = unx = near = nearest = None
    floors = []
    if coarse is not None:
        coarse = np.asarray(coarse, dtype=int)
        if len(coarse) != len(pts):
            raise ValueError('coarse 与 points 点数不一致')
        fine = _fine_to_coarse(fine_labels, fine_types)
        dis = coarse != fine
        unc = dis & (coarse == COARSE_OTHER) & (fine >= 0)
        if snap is not None:
            floors = [(k, float(snap[k]))
                      for k in ('cap_floor', 'girder_bottom', 'deck_floor')
                      if snap.get(k) is not None]
        if floors:
            fz = np.array([v for _, v in floors])
            dmat = np.abs(pts[:, 2][:, None] - fz[None, :])
            nearest = dmat.argmin(1)
            near = dmat[np.arange(len(pts)), nearest] <= 0.5
            unx = dis & ~near & ~unc
    n_changed = 0
    for it in items or []:
        dec = str(it.get('decision') or '').strip()
        if dec in ('', 'accept', 'keep'):
            continue
        bbox = it.get('bbox')
        if bbox is None:
            continue
        lo = np.asarray(bbox[0], dtype=np.float64)
        hi = np.asarray(bbox[1], dtype=np.float64)
        mask = np.all((pts >= lo) & (pts <= hi), axis=1)
        if dis is not None:
            mask &= dis
            kind = it.get('kind')
            if kind == 'uncovered' and unc is not None:
                mask &= unc
            elif kind == 'unexplained' and unx is not None:
                mask &= unx
            elif kind == 'floor_band' and near is not None:
                idx = next((j for j, (nm, _fz) in enumerate(floors)
                            if nm == it.get('floor')), None)
                if idx is not None:
                    mask &= near & (nearest == idx)
        if not mask.any():
            continue
        if dec == 'reject':
            changed = mask & (labels != -1)
            labels[mask] = -1
            n_changed += int(changed.sum())
        elif dec.startswith('set:'):
            target = dec[4:].strip()
            if target not in TYPE_TO_COARSE:
                raise ValueError(f'未知构件类型: {target}')
            cand = [k for k, t in types.items()
                    if t == target and bool((labels == k).any())]
            if cand:
                cnts = [int((labels[mask] == k).sum()) for k in cand]
                target_id = cand[int(np.argmax(cnts))]
            else:
                target_id = (max(types) + 1) if types else 0
                types[target_id] = target
            changed = mask & (labels != target_id)
            labels[mask] = target_id
            n_changed += int(changed.sum())
        else:
            raise ValueError(f'未知决策: {dec}')
    return labels, types, n_changed


def refine_preview(voter, points, fine_labels, fine_types):
    """
    自动精化预览（M4）：以结束精分为权威回灌在线投票结果。

    对每个已投票体素取落入其内的点，统计精分类别（含 other=-1）众数，
    以众数覆盖该体素的投票类别；无点落入的体素保留投票结果。
    返回 dict:
        centers / labels（精化后）/ coarse_labels（原投票）/
        confidence（精化后体素置信度）/ n_voxels / n_covered /
        n_kept（未覆盖保留数）/ n_changed（类别被修正的体素数）
    """
    pts = np.asarray(points, dtype=np.float32)
    snap = voter.snapshot()
    n = snap['n_voxels']
    out = {
        'n_voxels': 0, 'n_covered': 0, 'n_kept': 0, 'n_changed': 0,
        'centers': np.zeros((0, 3), dtype=np.float32),
        'labels': np.zeros(0, dtype=int),
        'coarse_labels': np.zeros(0, dtype=int),
        'confidence': np.zeros(0, dtype=np.float32),
    }
    if n == 0 or len(pts) == 0 or voter._keys is None:
        return out
    fine = _fine_to_coarse(fine_labels, fine_types)
    keys = _voxel_keys3(pts, voter.voxel)
    pos = np.searchsorted(voter._keys, keys)
    pos_c = np.clip(pos, 0, n - 1)
    hit = (pos < n) & (voter._keys[pos_c] == keys)
    labels = snap['labels'].copy()
    conf = snap['confidence'].copy()
    if hit.any():
        vox, inv = np.unique(pos[hit], return_inverse=True)
        cls = np.where(fine[hit] < 0, voter.N_CLASSES, fine[hit])
        counts = np.bincount(inv * (voter.N_CLASSES + 1) + cls,
                             minlength=len(vox) * (voter.N_CLASSES + 1)
                             ).reshape(len(vox), voter.N_CLASSES + 1)
        best = counts.argmax(1)
        tot = np.maximum(counts.sum(1), 1)
        labels[vox] = np.where(best < voter.N_CLASSES, best, COARSE_OTHER)
        conf[vox] = counts[np.arange(len(vox)), best] / tot
    out.update({
        'n_voxels': int(n),
        'n_covered': int(len(vox)) if hit.any() else 0,
        'n_kept': int(n - (len(vox) if hit.any() else 0)),
        'n_changed': int((labels != snap['labels']).sum()),
        'centers': snap['centers'],
        'labels': labels,
        'coarse_labels': snap['labels'],
        'confidence': conf.astype(np.float32),
    })
    return out
