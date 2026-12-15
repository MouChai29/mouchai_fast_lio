#!/usr/bin/env python3
"""
桥梁四类构件空间精准分割（v9）
桥墩 / 盖梁 / 主梁 / 桥面板

空间位置与逻辑关系（严格按用户要求）:
  1. 桥墩 pier   —— 最底部，基础支撑（垂直柱体/墙体，顶部承接盖梁）
  2. 盖梁 cap    —— 桥墩与主梁之间，连接过渡（桥墩顶部横向水平块，其上设支座垫石）
  3. 主梁 girder —— 相邻两组墩（盖梁）之间的单跨区域，多片 T 梁横向并列；
                   纵向沿跨通长，横向位于距桥中心线不同位置，竖向位于桥面系以下、
                   梁底（高于盖梁顶面）以上；上承桥面系、下经支座传力至盖梁
  4. 桥面板 deck —— 结构上部桥面系（铺装 + 湿接缝 + 护栏等）

算法（高程分层 + 结构先验 + 主梁条带分裂 + 桥轴旋转）:
  A. 层界:   z 直方图最大峰 = 主梁底板层（下视扫描的支配性水平面），
             从峰向下走密度层下缘 → girder_bottom；
             最大峰上方最高显著峰 = 桥面系板层 → 向下走第一个谷 → deck_floor；
             无显著峰时兜底 deck_floor = girder_bottom + fallback_girder_height
  A1. 纵向趋势: 长桥纵向存在 ~1.4% 高程落差，按 x 每 20m 分段求层界后
             稳健拟合 z=a*x+b，逐点层界随 x 变化；有效分段不足时退回标量层界
  A'. 桥轴:  由墩心 2D 位置拟合桥梁纵轴（PCA 主成分），旋转到桥梁坐标系
             （u=纵向沿桥轴, v=横向垂直桥轴, z 不变），对斜置/旋转桥梁同样有效
  B. 桥面板:  z >= deck_floor（含上部桥面系，保证全覆盖）
  C. 桥墩:    z < cap_floor（= deck_floor - cap_height）的 xy 体素列识别垂直贯穿柱体，
             同一墩组（x 中心相近）的柱体合并为一个桥墩构件
  D. 盖梁:    [cap_floor, girder_bottom) 网格聚类 → 每墩组一个横向块（含支座垫石/支座）
  E. 主梁:    [girder_bottom, deck_floor)
              1) 剔除墩顶横梁/梁端区（pier_cut_width），实现跨间分割
              2) 下带聚类（避开顶部翼缘/湿接缝横向连接层）
              3) 每簇按 Y 密度空隙分裂 → 单片 T 梁条带
              4) 条带判据：沿 x 通长（xspan>=min_girder_xspan）、横向窄（yspan 限制）、
                 竖向厚度（相对局部净层高，饱和切片不计）→ girder；
                 无 Y 空隙时退化为整跨一条
  F. 残留:   极小碎点按 z 带归并到最近构件（限距 8m）；
             主梁带残留无近邻构件时保持未分类（进人工确认清单），不兜底归盖梁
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
    # 向量化分组：稳定排序后按列 reduceat 求 z 跨度（逐列全表掩码为 O(n_uniq*N) 热点）；
    # 列成员索引升序、voxel_to_idx 键顺序均与原实现一致，簇编号不受影响
    uniq, inv = np.unique(cell_id, return_inverse=True)
    order = np.argsort(inv, kind='stable')
    cnt = np.bincount(inv, minlength=len(uniq))
    starts = np.concatenate(([0], np.cumsum(cnt)[:-1]))
    zs = points[order, 2]
    col_span = np.maximum.reduceat(zs, starts) - np.minimum.reduceat(zs, starts)
    voxel_to_idx = {}
    for i in np.flatnonzero((col_span >= min_span) & (cnt >= cell_min_pts)):
        idxs = order[starts[i]:starts[i] + cnt[i]]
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


def _compact_labels(labels, types):
    """按实际使用情况重新编号，移除空构件 id。返回 (new_labels, new_types)。"""
    used = sorted([k for k in types if (labels == k).sum() > 0])
    new_types = {}
    new_labels = labels.copy()
    for new_id, old_id in enumerate(used):
        new_types[new_id] = types[old_id]
        new_labels[labels == old_id] = new_id
    return new_labels, new_types


def _merge_caps_by_pier(labels, types, points, group_gap=10.0):
    """同一墩组的多个盖梁簇（如盖梁体与墩顶横梁碎片）合并为一个构件。
    返回 (labels, types)，id 紧凑。"""
    cap_labs = sorted([k for k in types if types[k] == 'cap' and (labels == k).sum() > 0])
    if len(cap_labs) < 2:
        return labels, types
    cx = {k: float(points[labels == k, 0].mean()) for k in cap_labs}
    order = sorted(cap_labs, key=lambda k: cx[k])
    groups = []
    cur = [order[0]]
    for k in order[1:]:
        if cx[k] - cx[cur[-1]] <= group_gap:
            cur.append(k)
        else:
            groups.append(cur)
            cur = [k]
    groups.append(cur)
    for g in groups:
        target = g[0]
        for k in g[1:]:
            labels[labels == k] = target
    labels, types = _compact_labels(labels, types)
    return labels, types


def _fit_bridge_axis(centers_2d):
    """
    由墩心 2D 位置拟合桥梁纵轴方向（PCA 主成分）。
    返回 (origin_2d, axis_dir, perp_dir) 均为 float64 数组；墩少于 2 个返回 None。
    """
    c = np.asarray(centers_2d, dtype=np.float64)
    if len(c) < 2:
        return None
    mu = c.mean(0)
    cov = np.cov(c.T)
    if cov.size == 1:
        return None
    w, v = np.linalg.eigh(cov)
    axis = v[:, np.argmax(w)].copy()
    # 方向符号归一：纵向尽量沿 +x
    if axis[0] < 0 or (abs(axis[0]) < 1e-9 and axis[1] < 0):
        axis = -axis
    norm = np.linalg.norm(axis)
    if norm < 1e-9:
        return None
    axis = axis / norm
    perp = np.array([-axis[1], axis[0]])
    return mu, axis, perp


def _to_bridge_frame(points, origin, axis, perp):
    """把点云旋转到桥梁坐标系：u=纵向(沿桥轴), v=横向(垂直桥轴), z 不变。"""
    xy = points[:, :2] - origin
    u = xy @ axis
    v = xy @ perp
    return np.column_stack([u, v, points[:, 2]])


def _dist_to_box(p, pmin, pmax):
    """点到 AABB 包围盒的距离（点在盒内为 0）。"""
    gap = np.maximum(0.0, np.maximum(pmin - p, p - pmax))
    return float(np.sqrt((gap * gap).sum()))


def _floors_from_hist(hist, edges, top_nudge=0.05, min_top_ratio=0.06,
                      above_margin=0.5, min_girder_band=1.5,
                      fallback_girder_height=1.7, floor_ratio=0.10):
    """
    由 z 直方图求层界（核心，批量分割与在线统计共用）：
      girder_bottom —— 直方图最大峰（主梁底板/下视支配性水平面），
                        从峰向下走到密度显著下降处（floor_ratio*峰值）取层下缘
      deck_floor   —— 最大峰上方最高显著峰（桥面系板层）向下走第一个谷；
                        无显著峰时兜底 = girder_bottom + fallback_girder_height
    返回 (deck_floor, girder_bottom)，均扣除 top_nudge。
    """
    if len(hist) == 0 or float(hist.max()) <= 0:
        lo = float(edges[0]) if len(edges) > 0 else 0.0
        return lo, lo
    dw = edges[1] - edges[0]
    peak = int(np.argmax(hist))
    # 主梁底板层下缘：从最大峰向下走密度层
    girder_bottom = edges[peak]
    thr_floor = floor_ratio * hist[peak]
    f = peak
    while f > 0 and hist[f - 1] >= thr_floor:
        f -= 1
        girder_bottom = edges[f]
    peak_z = edges[peak] + dw / 2
    # 最大峰上方显著峰 = 桥面系板层（取点数最多的峰值，避免把主梁腹板层误当板层）
    above = np.where(edges[:-1] > peak_z + above_margin)[0]
    cands = [i for i in above if hist[i] >= min_top_ratio * hist[peak]]
    if cands:
        top = max(cands, key=lambda i: hist[i])
        # 从桥面系峰值向下走第一个谷（局部极小）
        valley = top
        for i in range(top, 0, -1):
            if hist[i - 1] > hist[i]:
                valley = i
                break
        deck_floor = edges[valley]
        deck_floor = max(deck_floor, girder_bottom + min_girder_band)
    else:
        deck_floor = girder_bottom + fallback_girder_height
    return deck_floor - top_nudge, girder_bottom - top_nudge


def _find_girder_and_deck_floors(z, z_bins=200, top_nudge=0.05,
                                 min_top_ratio=0.06, above_margin=0.5,
                                 min_girder_band=1.5,
                                 fallback_girder_height=1.7,
                                 floor_ratio=0.10):
    """
    稳健层界检测（批量）：z 按 0.5~99.5 分位定范围后建直方图，
    层界求解见 _floors_from_hist。
    返回 (deck_floor, girder_bottom)，均扣除 top_nudge。
    """
    lo = float(np.percentile(z, 0.5))
    hi = float(np.percentile(z, 99.5))
    if hi - lo < 1e-3:
        return lo, lo
    hist, edges = np.histogram(z, bins=np.linspace(lo, hi, z_bins))
    return _floors_from_hist(hist, edges, top_nudge=top_nudge,
                             min_top_ratio=min_top_ratio,
                             above_margin=above_margin,
                             min_girder_band=min_girder_band,
                             fallback_girder_height=fallback_girder_height,
                             floor_ratio=floor_ratio)


# ---------- T1: 纵向层界趋势（长桥纵向落差） ----------
_TREND_SEG = 20.0        # 纵向分段宽度（m）：段内分别求层界后拟合趋势线
_TREND_MIN_PTS = 5000    # 单段参与拟合的最少点数
_TREND_MIN_SEGS = 3      # 有效分段数下限；不足时退回标量层界
_TREND_GATE = 2.0        # 段层界与标量层界的最大允许偏差（m），剔除垃圾段
_TREND_MAX_SLOPE = 0.05  # 允许的最大纵向层界坡度（m/m）


def _robust_line(xs, ys):
    """Theil–Sen 稳健直线（中位成对斜率 + 中位截距），抗分段层界异常值。"""
    xs = np.asarray(xs, dtype=np.float64)
    ys = np.asarray(ys, dtype=np.float64)
    slopes = [(ys[j] - ys[i]) / (xs[j] - xs[i])
              for i in range(len(xs)) for j in range(i + 1, len(xs))
              if abs(xs[j] - xs[i]) > 1e-6]
    a = float(np.median(slopes)) if slopes else 0.0
    return a, float(np.median(ys - a * xs))


def _fit_floor_trend(xs, decks, girders, counts, deck0, girder0):
    """T1: 由纵向分段层界序列拟合层界趋势 z = a*x + b（deck/girder 各一条）。
    仅用点数充足且与标量层界偏差 <= _TREND_GATE 的段；有效段 < _TREND_MIN_SEGS
    或坡度超过 _TREND_MAX_SLOPE 时返回 None（退回标量层界）。"""
    xs = np.asarray(xs, dtype=np.float64)
    ds = np.asarray(decks, dtype=np.float64)
    gs = np.asarray(girders, dtype=np.float64)
    keep = np.asarray(counts) >= _TREND_MIN_PTS
    keep &= np.abs(ds - float(deck0)) <= _TREND_GATE
    keep &= np.abs(gs - float(girder0)) <= _TREND_GATE
    if int(keep.sum()) < _TREND_MIN_SEGS:
        return None
    a_d, b_d = _robust_line(xs[keep], ds[keep])
    a_g, b_g = _robust_line(xs[keep], gs[keep])
    if max(abs(a_d), abs(a_g)) > _TREND_MAX_SLOPE:
        return None
    return {'a_deck': a_d, 'b_deck': b_d, 'a_gir': a_g, 'b_gir': b_g}


def _trend_from_points(x, z, deck0, girder0, z_bins=200, top_nudge=0.05,
                       min_girder_band=1.5, fallback_girder_height=1.7):
    """T1: 按 x 每 _TREND_SEG 米分段各求一次层界 → 稳健拟合纵向趋势。"""
    k = np.floor(np.asarray(x, dtype=np.float64) / _TREND_SEG).astype(np.int64)
    xs, ds, gs, ns = [], [], [], []
    for kk in np.unique(k):
        m = k == kk
        d, g = _find_girder_and_deck_floors(
            z[m], z_bins=z_bins, top_nudge=top_nudge,
            min_girder_band=min_girder_band,
            fallback_girder_height=fallback_girder_height)
        xs.append((int(kk) + 0.5) * _TREND_SEG)
        ds.append(float(d))
        gs.append(float(g))
        ns.append(int(m.sum()))
    return _fit_floor_trend(xs, ds, gs, ns, deck0, girder0)


def _floors_at_x(x, trend, cap_height):
    """T1: 逐点层界 (deck, girder, cap)；钳制顺序与标量路径一致。"""
    x = np.asarray(x, dtype=np.float64)
    deck = trend['a_deck'] * x + trend['b_deck']
    gir = trend['a_gir'] * x + trend['b_gir']
    cap = deck - float(cap_height)
    return deck, np.maximum(gir, cap), cap


# ---------- T2: 主梁竖向厚度相对判据（局部净层高） ----------
_ZSPAN_RATIO = 0.85       # 单片主梁竖向厚度 / 局部净层高 D(u)-G(u) 上限
_ZSPAN_SLICE = 10.0       # 逐切片判定的纵向切片宽（m）
_ZSPAN_SAT_EPS = 0.05     # 饱和余量：zspan 接近子带高即 CENSORED（比值不可判）


def _girder_zspan_ok(u, z, zd, zg, flange, ratio=_ZSPAN_RATIO,
                     slice_w=_ZSPAN_SLICE):
    """T2: 单片主梁竖向厚度判据（按 u 切片，分母 = 局部净层高 D(u)-G(u)）。
    zspan 已被下带（D(u)-flange）截断：跨度 >= 子带高 - _ZSPAN_SAT_EPS 的切片
    标记 CENSORED 不参与比值判定；无有效切片（全饱和/点过少）视为通过。"""
    u = np.asarray(u, dtype=np.float64)
    zd = np.asarray(zd, dtype=np.float64)
    zg = np.asarray(zg, dtype=np.float64)
    k = np.floor(u / slice_w).astype(np.int64)
    ratios = []
    for kk in np.unique(k):
        m = k == kk
        if int(m.sum()) < 2:
            continue
        net = float(np.median(zd[m] - zg[m]))
        if net <= 1e-6:
            continue
        span = float(z[m].max() - z[m].min())
        if span >= net - flange - _ZSPAN_SAT_EPS:
            continue  # CENSORED：被下带截断，比值无意义
        ratios.append(span / net)
    if not ratios:
        return True
    return max(ratios) <= ratio


def _split_by_y_gaps(points, y_bin=0.15, gap_ratio=0.02,
                     min_strip=1.2, min_gap_w=0.10):
    """
    按 Y 密度空隙把一簇点分裂为多条横向条带（单片 T 梁）。
    空隙 = 直方图中计数低于 gap_ratio*峰值 的连续 bin 段，宽度 >= min_gap_w；
    分裂边界需保证相邻条带宽度 >= min_strip。
    返回 labels(0..n-1)；无空隙时全为 0（单条带）。
    """
    n = len(points)
    labels = np.zeros(n, dtype=int)
    if n == 0:
        return labels
    y = points[:, 1]
    ylo, yhi = float(y.min()), float(y.max())
    nb = max(int(np.ceil((yhi - ylo) / y_bin)), 2)
    hist, edges = np.histogram(y, bins=np.linspace(ylo, yhi, nb + 1))
    mx = float(hist.max())
    if mx <= 0:
        return labels
    thr = gap_ratio * mx
    gaps = []
    in_gap = False
    gs = 0.0
    for i in range(len(hist)):
        if hist[i] < thr:
            if not in_gap:
                in_gap = True
                gs = edges[i]
        else:
            if in_gap:
                if edges[i] - gs >= min_gap_w:
                    gaps.append((gs + edges[i]) / 2)
                in_gap = False
    if in_gap and edges[-1] - gs >= min_gap_w:
        gaps.append((gs + edges[-1]) / 2)
    # 相邻条带最小宽度过滤
    if gaps:
        kept = []
        prev = ylo
        for g in gaps:
            if g - prev >= min_strip:
                kept.append(g)
                prev = g
        gaps = kept
    for g in gaps:
        labels[y >= g] += 1
    return labels


def segment_bridge(points, z_bins=200, top_nudge=0.05,
                   min_girder_xspan=5.0,
                   cap_height=2.7, cap_max_xspan=25.0, cap_half_width=8.0,
                   pier_neighbor_dist=10.0, cell=2.0,
                   pier_min_span=5.0, min_cluster_points=300,
                   pier_group_gap=10.0,
                   pier_cut_width=0.7, girder_flange_depth=0.4,
                   girder_max_yspan=5.0, girder_zspan_ratio=0.85,
                   girder_cell=0.5, girder_min_cluster=50,
                   y_bin=0.15, y_gap_ratio=0.02, y_min_strip=1.2,
                   y_min_gap=0.10, min_girder_band=1.5,
                   fallback_girder_height=1.7, floors=None):
    """
    四类构件精准分割。

    参数:
        points:              (N,3) float32
        z_bins:              z 直方图 bin 数（层界检测）
        top_nudge:           层界下移量（吸收顶板边缘微倾）
        min_girder_xspan:    主梁最小沿 x 长度（单跨区域内）
        cap_height:          盖梁厚度（桥墩顶到主梁底带的过渡带）
        cap_max_xspan:       单个盖梁最大沿 x 跨度（超过则判定盖梁与主梁粘连，按墩位分裂）
        cap_half_width:      盖梁分裂时桥墩 x 邻域半宽
        pier_neighbor_dist:  判定"盖梁"的桥墩 x 中心距离阈值
        cell:                xy 体素边长（桥墩）
        pier_min_span:       桥墩最小垂直跨度
        min_cluster_points:  最小簇点数
        pier_group_gap:      同一墩组的柱体 x 中心最大间距
        pier_cut_width:      墩顶横梁/梁端区半宽（主梁跨间分割）
        girder_flange_depth: 主梁带顶部横向连接层厚度（聚类时避开，防条带粘连）
        girder_max_yspan:    单片主梁最大横向宽度
        girder_zspan_ratio:  单片主梁竖向厚度上限（相对局部净层高 deck-girder）
        girder_cell:         主梁带聚类体素边长
        girder_min_cluster:  主梁簇最小点数
        y_bin:               Y 密度空隙检测 bin 宽度
        y_gap_ratio:         空隙判定阈值（相对峰值比例）
        y_min_strip:         主梁条带最小横向宽度
        y_min_gap:           空隙最小宽度
        min_girder_band:     deck_floor 相对 girder_bottom 的最小带高
        fallback_girder_height: 无桥面系板层时的兜底带高
        floors:              可选 (deck_floor, girder_bottom)；
                             扫描结束时由在线快照提供，作为纵向趋势的锚定参考
                             （段层界偏离超过 _TREND_GATE 的段剔除）；有效分段
                             不足时直接采用该标量层界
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

    # ---------- 0. 稳健层界：主梁底界 + 桥面底界 ----------
    if floors is not None:
        # 扫描结束：直接采用在线快照层界（免重检，粗分与精分带界一致）
        deck_floor, girder_bottom = float(floors[0]), float(floors[1])
    else:
        deck_floor, girder_bottom = _find_girder_and_deck_floors(
            z, z_bins=z_bins, top_nudge=top_nudge,
            min_girder_band=min_girder_band,
            fallback_girder_height=fallback_girder_height)
    cap_floor = deck_floor - cap_height
    if girder_bottom < cap_floor:
        girder_bottom = cap_floor  # 防止异常层界导致空带

    # ---------- 0b. 纵向层界趋势：长桥纵向落差按 x 分段拟合（T1） ----------
    trend = _trend_from_points(points[valid, 0], z[valid], deck_floor,
                               girder_bottom, z_bins=z_bins, top_nudge=top_nudge,
                               min_girder_band=min_girder_band,
                               fallback_girder_height=fallback_girder_height)
    if trend is None:
        zd = np.full(n, deck_floor, dtype=np.float64)
        zg = np.full(n, girder_bottom, dtype=np.float64)
        zc = np.full(n, cap_floor, dtype=np.float64)
    else:
        zd, zg, zc = _floors_at_x(points[:, 0], trend, cap_height)

    # ---------- 1. 桥面板 deck：桥面系上部区域 ----------
    deck_mask = valid & (z >= zd)
    if deck_mask.sum() >= min_cluster_points:
        labels[deck_mask] = pid
        types[pid] = 'deck'
        remaining[deck_mask] = False
        pid += 1

    # ---------- 2. 桥墩 pier：最底部垂直柱体，同一墩组合并 ----------
    pier_zone = remaining & (z < zc)
    ppts = points[pier_zone]
    pidx = np.where(pier_zone)[0]
    pier_centers2d = []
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
                pier_centers2d.append(ppts[cmask, :2].mean(0))
                pid += 1

    # ---------- 2b. 桥梁坐标系：由墩心拟合桥轴，旋转到 (u=纵向, v=横向, z) ----------
    axis_fit = _fit_bridge_axis(pier_centers2d)
    if axis_fit is not None:
        origin, axis, perp = axis_fit
        P = _to_bridge_frame(points, origin, axis, perp)
        pier_pos = np.array([float(np.dot(c - origin, axis)) for c in pier_centers2d])
    else:
        # 无墩先验或墩不成线：直接用原始坐标（纵向=x, 横向=y）
        P = points
        pier_pos = np.array([float(c[0]) for c in pier_centers2d])
    pier_pos = np.sort(pier_pos)

    # ---------- 3. 盖梁 cap：桥墩顶到主梁底带之间的横向块 ----------
    cap_band = remaining & (z >= zc) & (z < zg)
    if cap_band.sum() >= min_cluster_points:
        bpts = P[cap_band]
        bidx = np.where(cap_band)[0]
        blabels, bnum = _grid_connected_clusters(bpts, cell=0.8,
                                                 min_size=min_cluster_points)
        for k in range(bnum):
            cmask = blabels == k
            cpts = bpts[cmask]
            xspan = cpts[:, 0].max() - cpts[:, 0].min()
            zspan = cpts[:, 2].max() - cpts[:, 2].min()
            # 大跨度簇 = 盖梁与主梁粘连 → 按墩位分裂
            if len(pier_pos) > 0 and xspan > cap_max_xspan:
                near = np.zeros(len(cpts), dtype=bool)
                for pc in pier_pos:
                    near |= np.abs(cpts[:, 0] - pc) <= cap_half_width
                for pc in pier_pos:
                    sel = near & (np.abs(cpts[:, 0] - pc) <= cap_half_width)
                    if sel.sum() >= min_cluster_points:
                        labels[bidx[cmask][sel]] = pid
                        types[pid] = 'cap'
                        remaining[bidx[cmask][sel]] = False
                        pid += 1
            elif len(pier_pos) > 0:
                d = np.abs(cpts[:, 0].mean() - pier_pos).min()
                if d <= pier_neighbor_dist:
                    labels[bidx[cmask]] = pid
                    types[pid] = 'cap'
                    remaining[bidx[cmask]] = False
                    pid += 1
            else:
                # 无桥墩先验时全部视为盖梁
                labels[bidx[cmask]] = pid
                types[pid] = 'cap'
                remaining[bidx[cmask]] = False
                pid += 1

    # ---------- 4. 主梁 girder：主梁带 [girder_bottom, deck_floor) ----------
    if len(pier_pos) > 0:
        gband = remaining & (z >= zg) & (z < zd)
        if gband.sum() >= girder_min_cluster:
            # 4a. 剔除墩顶横梁/梁端区（跨间分割）
            gz = gband.copy()
            for pc in pier_pos:
                gz &= ~(np.abs(P[:, 0] - pc) < pier_cut_width)
            # 4b. 下带聚类（避开顶部翼缘/湿接缝横向连接层）
            low_band = gz & (z < zd - girder_flange_depth)
            lpts = P[low_band]
            lidx = np.where(low_band)[0]
            if len(lpts) >= girder_min_cluster:
                llabels, lnum = _grid_connected_clusters(lpts, cell=girder_cell,
                                                         min_size=girder_min_cluster)
                for k in range(lnum):
                    cm = llabels == k
                    cpts = lpts[cm]
                    # 4c. Y 密度空隙分裂 → 单片 T 梁条带
                    yb = _split_by_y_gaps(cpts, y_bin=y_bin, gap_ratio=y_gap_ratio,
                                          min_strip=y_min_strip, min_gap_w=y_min_gap)
                    n_strips = int(yb.max()) + 1
                    if n_strips == 1:
                        # 无横向空隙：整簇即一条（退化情形），按通长/竖向判据
                        xspan = cpts[:, 0].max() - cpts[:, 0].min()
                        if (xspan >= min_girder_xspan
                                and _girder_zspan_ok(
                                    cpts[:, 0], cpts[:, 2], zd[lidx[cm]],
                                    zg[lidx[cm]], girder_flange_depth,
                                    girder_zspan_ratio)):
                            labels[lidx[cm]] = pid
                            types[pid] = 'girder'
                            remaining[lidx[cm]] = False
                            pid += 1
                        continue
                    for j in range(n_strips):
                        sm = yb == j
                        sp = cpts[sm]
                        sidx = lidx[cm][sm]
                        xspan = sp[:, 0].max() - sp[:, 0].min()
                        yspan = sp[:, 1].max() - sp[:, 1].min()
                        if (xspan >= min_girder_xspan and yspan <= girder_max_yspan
                                and _girder_zspan_ok(
                                    sp[:, 0], sp[:, 2], zd[sidx], zg[sidx],
                                    girder_flange_depth, girder_zspan_ratio)):
                            labels[sidx] = pid
                            types[pid] = 'girder'
                            remaining[sidx] = False
                            pid += 1

    # ---------- 4b. 盖梁合并：同一墩组的多个盖梁簇合并为一个构件 ----------
    labels, types = _merge_caps_by_pier(labels, types, P,
                                        group_gap=pier_group_gap)

    # ---------- 5. 残留碎点：按 z 带归并到最近构件（无近邻者保持未分类） ----------
    rem_idx = np.where(remaining)[0]
    if len(rem_idx) > 0:
        part_ids = [k for k in range(pid) if (labels == k).sum() > 0]
        # 用包围盒距离（长条构件如主梁，端点距质心远；盒内点距离为 0）
        part_min = np.array([P[labels == k].min(0) for k in part_ids])
        part_max = np.array([P[labels == k].max(0) for k in part_ids])
        # 各 z 带的候选构件（墩柱带→pier, 盖梁带→cap, 主梁带→girder, 上部→deck）
        cand_by_band = {
            'pier':   [i for i, k in enumerate(part_ids) if types[k] == 'pier'],
            'cap':    [i for i, k in enumerate(part_ids) if types[k] == 'cap'],
            'girder': [i for i, k in enumerate(part_ids) if types[k] == 'girder'],
            'deck':   [i for i, k in enumerate(part_ids) if types[k] == 'deck'],
        }
        # 向量化：按 z 带分组，组内一次算 全部残留点 × 候选构件 的 AABB 距离。
        # 按 z 带选候选的规则不变：盖梁带只归盖梁；主梁带只归主梁
        # （墩顶横梁/梁端/翼缘层归主梁，避免盖梁被上部结构污染）。
        # argmin 取首个最小，与逐点 `dd < dmin` 的并列取舍一致；
        # 主梁带残留无近邻主梁（>8m）时不再兜底归盖梁：保持未分类，
        # 由 build_review_list 的 unclassified 项进入人工确认清单
        z_rem = P[rem_idx, 2]
        zc_r, zg_r, zd_r = zc[rem_idx], zg[rem_idx], zd[rem_idx]
        band_mask = {
            'pier':   z_rem < zc_r,
            'cap':    (z_rem >= zc_r) & (z_rem < zg_r),
            'girder': (z_rem >= zg_r) & (z_rem < zd_r),
            'deck':   z_rem >= zd_r,
        }
        limit = 8.0
        for band, cands in cand_by_band.items():
            m = band_mask[band]
            if not cands or not m.any():
                continue
            sel = rem_idx[m]
            p = P[sel]
            mn = part_min[cands]
            mx = part_max[cands]
            gap = np.maximum(0.0, np.maximum(mn[None, :, :] - p[:, None, :],
                                             p[:, None, :] - mx[None, :, :]))
            d = np.sqrt((gap * gap).sum(-1))
            j = d.argmin(1)
            dmin = d[np.arange(len(sel)), j]
            ok = dmin <= limit
            if ok.any():
                label_ids = np.asarray([part_ids[c] for c in cands])
                labels[sel[ok]] = label_ids[j[ok]]

    return labels, types
