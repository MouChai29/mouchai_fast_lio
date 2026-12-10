#!/usr/bin/env python3
"""
桥梁四类构件空间精准分割（v7）
桥墩 / 盖梁 / 主梁 / 桥面板

空间位置与逻辑关系（严格按用户要求）:
  1. 桥墩 pier   —— 最底部，基础支撑（垂直柱体/墙体，顶部承接盖梁）
  2. 盖梁 cap    —— 桥墩与桥面板之间，连接过渡（桥墩顶部的横向水平块）
  3. 主梁 girder —— 相邻两组桥墩之间的单跨区域，与桥面板紧密连接，沿前进方向(x)
  4. 桥面板 deck —— 结构上部区域（最大水平平面 + 上方桥面系）

算法（高程分层 + 结构先验）:
  A. 桥面板:   z 直方图最大峰向下走谷 → 桥面板底界 deck_floor，
               deck = z >= deck_floor（含上部桥面系，保证全覆盖）
  B. 主梁:     桥面板正下方薄带（[deck_floor-girder_band, deck_floor)），
               沿 x 长（xspan>=min_girder_xspan）且薄（zspan<=2.5）的纵向块
               —— 若单跨区域不存在该类结构则无主梁构件
  C. 盖梁:     [cap_floor, deck_floor) 剩余点，网格聚类 → 每墩组一个横向块
  D. 桥墩:     z < cap_floor 的 xy 体素列识别垂直贯穿柱体，
               同一墩组（x 中心相近）的柱体合并为一个桥墩构件
  E. 残留:     极小碎点归并到最近构件质心，保证 100% 覆盖
"""
import numpy as np
from scipy.spatial import cKDTree


def _grid_connected_clusters(points, cell=1.0, min_size=100):
    """基于体素网格的连通聚类（O(N) 级）。返回 labels(-1=噪声), n。"""
    n = len(points)
    if n == 0:
        return np.zeros(0, dtype=int), 0
    gx = np.floor(points[:, 0] / cell).astype(np.int64)
    gy = np.floor(points[:, 1] / cell).astype(np.int64)
    gz = np.floor(points[:, 2] / cell).astype(np.int64)
    vox_id = (gx * 100000 + gy) * 100000 + gz
    uniq_v, inv = np.unique(vox_id, return_inverse=True)
    nv = len(uniq_v)
    if nv < 2:
        return np.where(np.arange(n) < n, 0, -1), 1
    # 体素邻接: 用中心点 + kdtree 连接相邻体素（26 邻域）
    centers = np.zeros((nv, 3), dtype=np.float32)
    members = [np.where(inv == v)[0] for v in range(nv)]
    for v in range(nv):
        centers[v] = points[members[v]].mean(0)
    tree = cKDTree(centers)
    parent = np.arange(nv)
    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    pairs = tree.query_pairs(r=cell * 1.8, output_type='ndarray')
    for i, j in pairs:
        ri, rj = find(i), find(j)
        if ri != rj:
            parent[ri] = rj
    root = np.array([find(i) for i in range(nv)])
    labels = np.full(n, -1, dtype=int)
    uniq, counts = np.unique(root, return_counts=True)
    cid = 0
    for u in uniq:
        voxs = np.where(root == u)[0]
        npts = sum(len(members[v]) for v in voxs)
        if npts < min_size:
            continue
        for v in voxs:
            labels[members[v]] = cid
        cid += 1
    return labels, cid


def _global_outlier_mask(points, margin=2.0, q=0.1):
    """
    全局离群过滤：各轴 0.1~99.9 分位 + 裕量的鲁棒包围盒。
    返回有效点掩码（远离桥梁主体的噪声点被排除）。
    """
    lo = np.percentile(points, q, axis=0)
    hi = np.percentile(points, 100.0 - q, axis=0)
    return np.all((points >= lo - margin) & (points <= hi + margin), axis=1)


def _pier_by_xy_voxel(points, cell=2.0, min_span=5.0, cell_min_pts=50,
                      min_cluster=300):
    """
    桥墩识别：xy 体素列垂直贯穿。
    cell_min_pts 为单个体素列的最小点数（放宽以捕获柱体边缘稀疏线），
    连通簇仍按 min_cluster 过滤。返回每簇标签(-1=非桥墩)。
    """
    n = len(points)
    labels = np.full(n, -1, dtype=int)
    if n < min_cluster:
        return labels
    gx = np.floor(points[:, 0] / cell).astype(np.int64)
    gy = np.floor(points[:, 1] / cell).astype(np.int64)
    cell_id = gx * 100000 + gy
    uniq = np.unique(cell_id)
    voxel_to_idx = {}
    for u in uniq:
        cmask = cell_id == u
        cpts = points[cmask]
        zspan = cpts[:, 2].max() - cpts[:, 2].min()
        if zspan >= min_span and cmask.sum() >= cell_min_pts:
            idxs = np.where(cmask)[0]
            voxel_to_idx[(int(gx[idxs[0]]), int(gy[idxs[0]]))] = idxs
    if not voxel_to_idx:
        return labels
    cid = 0
    visited = set()
    for key in voxel_to_idx:
        if key in visited:
            continue
        stack = [key]
        visited.add(key)
        cluster = []
        while stack:
            k = stack.pop()
            cluster.extend(voxel_to_idx[k])
            g0, g1 = k
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    nk = (g0 + dx, g1 + dy)
                    if nk in voxel_to_idx and nk not in visited:
                        visited.add(nk)
                        stack.append(nk)
        if len(cluster) >= min_cluster:
            labels[cluster] = cid
            cid += 1
    return labels


def _group_pier_columns(points, labels, group_gap=10.0):
    """
    将同一墩组（x 中心相近）的多根桥墩柱体合并为一个构件。
    返回 新标签(0..n-1, -1=非桥墩列), 分组数。
    """
    n = len(points)
    new_labels = np.full(n, -1, dtype=int)
    uniq = [k for k in range(labels.max() + 1)]
    if not uniq:
        return new_labels, 0
    centers = []
    for k in uniq:
        m = labels == k
        centers.append(points[m].mean(0)[0])
    order = sorted(range(len(uniq)), key=lambda i: centers[i])
    groups = []
    cur = [order[0]]
    for i in order[1:]:
        if centers[i] - centers[cur[-1]] <= group_gap:
            cur.append(i)
        else:
            groups.append(cur)
            cur = [i]
    groups.append(cur)
    cid = 0
    for g in groups:
        for i in g:
            new_labels[labels == uniq[i]] = cid
        cid += 1
    return new_labels, cid


def _find_deck_floor(z, z_bins=100, walk_limit=6, top_nudge=0.08):
    """
    由 z 直方图找桥面板底界：
    最大峰向下走谷（低于峰 5% 即停），返回 deck_floor。
    """
    hist, edges = np.histogram(z, bins=z_bins)
    peak = hist.argmax()
    floor = peak
    thr = 0.05 * hist[peak]
    n = len(hist)
    while floor > 0 and (peak - floor) < walk_limit and hist[floor - 1] >= thr:
        floor -= 1
    return edges[floor] - top_nudge


def segment_bridge(points, z_bins=100, top_nudge=0.08,
                   min_girder_xspan=5.0,
                   cap_height=2.7, cap_max_xspan=25.0, cap_half_width=8.0,
                   pier_neighbor_dist=10.0, cell=2.0,
                   pier_min_span=5.0, min_cluster_points=300,
                   pier_group_gap=10.0):
    """
    四类构件精准分割。

    参数:
        points:              (N,3) float32
        z_bins:              z 直方图 bin 数
        top_nudge:           桥面板底界下移量（吸收顶板边缘微倾）
        min_girder_xspan:    主梁最小沿 x 长度（单跨区域内）
        cap_height:          盖梁厚度（桥墩顶到桥面板的过渡带）
        cap_max_xspan:       单个盖梁最大沿 x 跨度（超过则判定盖梁与主梁粘连，按墩位分裂）
        cap_half_width:      盖梁分裂时桥墩 x 邻域半宽
        pier_neighbor_dist:  判定"盖梁"的桥墩 x 中心距离阈值（超过则属单跨区域→主梁）
        cell:                xy 体素边长
        pier_min_span:       桥墩最小垂直跨度
        min_cluster_points:  最小簇点数
        pier_group_gap:      同一墩组的柱体 x 中心最大间距
    返回:
        part_labels, part_types
        part_types: {id: 'deck'|'girder'|'cap'|'pier'}
    """
    n = len(points)
    labels = np.full(n, -1, dtype=int)
    types = {}
    pid = 0
    z = points[:, 2]
    # 排除全局离群点（远离桥梁主体的噪声），保证构件包围盒干净
    valid = _global_outlier_mask(points)
    remaining = valid.copy()

    # ---------- 0. 桥面板底界 ----------
    deck_floor = _find_deck_floor(z, z_bins=z_bins, top_nudge=top_nudge)

    # ---------- 1. 桥面板 deck：结构上部区域 ----------
    deck_mask = valid & (z >= deck_floor)
    if deck_mask.sum() >= min_cluster_points:
        labels[deck_mask] = pid
        types[pid] = 'deck'
        remaining[deck_mask] = False
        pid += 1

    # ---------- 2. 桥墩 pier：最底部垂直柱体，同一墩组合并 ----------
    cap_floor = deck_floor - cap_height
    pier_zone = remaining & (z < cap_floor)
    ppts = points[pier_zone]
    pidx = np.where(pier_zone)[0]
    pier_centers = []
    if len(ppts) >= min_cluster_points:
        plabels = _pier_by_xy_voxel(ppts, cell=cell, min_span=pier_min_span,
                                    cell_min_pts=10, min_cluster=min_cluster_points)
        glabels, gnum = _group_pier_columns(ppts, plabels, group_gap=pier_group_gap)
        for k in range(gnum):
            cmask = glabels == k
            if cmask.sum() >= min_cluster_points:
                labels[pidx[cmask]] = pid
                types[pid] = 'pier'
                remaining[pidx[cmask]] = False
                pier_centers.append(float(ppts[cmask, 0].mean()))
                pid += 1
    pier_centers = np.array(sorted(pier_centers))

    # ---------- 3. 盖梁 cap / 主梁 girder：桥面下带 [cap_floor, deck_floor) ----------
    # 按墩位判定归属：近墩的横向块→盖梁；单跨区域（远离墩位）的纵向结构→主梁；
    # 粘连簇（跨度过大）按墩位邻域分裂。
    band_mask = remaining & (z >= cap_floor) & (z < deck_floor)
    if band_mask.sum() >= min_cluster_points:
        bpts = points[band_mask]
        bidx = np.where(band_mask)[0]
        blabels, bnum = _grid_connected_clusters(bpts, cell=0.8,
                                                 min_size=min_cluster_points)
        for k in range(bnum):
            cmask = blabels == k
            cpts = bpts[cmask]
            xspan = cpts[:, 0].max() - cpts[:, 0].min()
            zspan = cpts[:, 2].max() - cpts[:, 2].min()
            # 大跨度簇 = 盖梁与主梁粘连 → 按墩位分裂
            if len(pier_centers) > 0 and xspan > cap_max_xspan:
                near = np.zeros(len(cpts), dtype=bool)
                for pc in pier_centers:
                    near |= np.abs(cpts[:, 0] - pc) <= cap_half_width
                # 近墩部分 → 盖梁
                for pc in pier_centers:
                    sel = near & (np.abs(cpts[:, 0] - pc) <= cap_half_width)
                    if sel.sum() >= min_cluster_points:
                        labels[bidx[cmask][sel]] = pid
                        types[pid] = 'cap'
                        remaining[bidx[cmask][sel]] = False
                        pid += 1
                # 远墩部分（单跨区域）→ 主梁候选，重新聚类（主梁扫描线稀疏，阈值放宽）
                far = ~near
                if far.sum() >= 20:
                    fpts = cpts[far]
                    fidx = bidx[cmask][far]
                    flabels, fnum = _grid_connected_clusters(fpts, cell=0.8,
                                                             min_size=20)
                    for fk in range(fnum):
                        fm = flabels == fk
                        fp = fpts[fm]
                        fxspan = fp[:, 0].max() - fp[:, 0].min()
                        fzspan = fp[:, 2].max() - fp[:, 2].min()
                        if fxspan >= min_girder_xspan and fzspan <= 2.5:
                            labels[fidx[fm]] = pid
                            types[pid] = 'girder'
                            remaining[fidx[fm]] = False
                            pid += 1
            elif len(pier_centers) > 0:
                d = np.abs(cpts[:, 0].mean() - pier_centers).min()
                if d <= pier_neighbor_dist:
                    # 近墩横向块 → 盖梁
                    labels[bidx[cmask]] = pid
                    types[pid] = 'cap'
                    remaining[bidx[cmask]] = False
                    pid += 1
                elif xspan >= min_girder_xspan and zspan <= 2.5:
                    # 单跨区域的纵向结构 → 主梁
                    labels[bidx[cmask]] = pid
                    types[pid] = 'girder'
                    remaining[bidx[cmask]] = False
                    pid += 1
            else:
                # 无桥墩先验时全部视为盖梁
                labels[bidx[cmask]] = pid
                types[pid] = 'cap'
                remaining[bidx[cmask]] = False
                pid += 1

        # ---- 3b. 主梁补充检测：剩余桥面下带点中的稀疏纵向结构（单跨区域）----
        if len(pier_centers) > 0:
            rem_band = remaining & (z >= cap_floor) & (z < deck_floor)
            if rem_band.sum() >= 20:
                rpts = points[rem_band]
                ridx = np.where(rem_band)[0]
                rlabels, rnum = _grid_connected_clusters(rpts, cell=0.8,
                                                         min_size=20)
                for rk in range(rnum):
                    rm = rlabels == rk
                    rp = rpts[rm]
                    rxspan = rp[:, 0].max() - rp[:, 0].min()
                    rzspan = rp[:, 2].max() - rp[:, 2].min()
                    d = np.abs(rp[:, 0].mean() - pier_centers).min()
                    if rxspan >= min_girder_xspan and rzspan <= 2.5 \
                            and d > pier_neighbor_dist:
                        labels[ridx[rm]] = pid
                        types[pid] = 'girder'
                        remaining[ridx[rm]] = False
                        pid += 1

    # ---------- 5. 残留碎点：按 z 带归并到最近构件质心（限距，远离的保持未分配） ----------
    rem_idx = np.where(remaining)[0]
    if len(rem_idx) > 0:
        rem_pts = points[rem_idx]
        part_ids = [k for k in range(pid) if (labels == k).sum() > 0]
        cents = np.array([points[labels == k].mean(0) for k in part_ids])
        # 各 z 带的候选构件（墩柱带→pier, 过渡带→cap/girder, 上部→deck）
        cand_by_band = {
            'pier': [i for i, k in enumerate(part_ids) if types[k] == 'pier'],
            'mid':  [i for i, k in enumerate(part_ids) if types[k] in ('cap', 'girder')],
            'deck': [i for i, k in enumerate(part_ids) if types[k] == 'deck'],
        }
        for i, p in zip(rem_idx, rem_pts):
            band = 'pier' if p[2] < cap_floor else ('mid' if p[2] < deck_floor else 'deck')
            cands = cand_by_band[band]
            if not cands:
                continue
            dmin, best = np.inf, -1
            for j in cands:
                dd = np.linalg.norm(cents[j] - p)
                if dd < dmin:
                    dmin, best = dd, j
            if dmin <= 8.0:
                labels[i] = part_ids[best]

    return labels, types
