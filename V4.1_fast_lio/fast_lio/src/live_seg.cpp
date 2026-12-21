// M5 在线桥梁粗分：帧级累积 + 快照/投票实现
// 逐条镜像 pointcloud_tools/live_stats.py（LiveStats / CoarseVoter / coarse_labels）
// 与 pointcloud_tools/segmentation.py（_floors_from_hist / _fit_floor_trend /
// _pier_components / _pier_groups / _fit_bridge_axis），保证同一输入下 C++ 与
// Python 的层界/墩位/投票结果同口径。
#include "live_seg.h"

// Python 点云工具目录（CMake 注入）：<包目录>/../pointcloud_tools
#ifndef POINTCLOUD_TOOLS_DIR
#define POINTCLOUD_TOOLS_DIR ""
#endif

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <sstream>
#include <sys/stat.h>
#include <sys/types.h>
#include <unistd.h>

namespace
{

// ---- 与 Python 完全一致的常量 ----
constexpr int64_t kOff = 1LL << 20;      // live_stats._OFF
constexpr int kShift2 = 32;              // _voxel_keys2: (gx<<32)|gy
constexpr int kShift3 = 21;              // _voxel_keys3: (gx<<42)|(gy<<21)|gz
constexpr double kTrendSeg = 20.0;       // segmentation._TREND_SEG
constexpr double kTrendMinPts = 5000.0;  // _TREND_MIN_PTS
constexpr int kTrendMinSegs = 3;         // _TREND_MIN_SEGS
constexpr double kTrendGate = 2.0;       // _TREND_GATE
constexpr double kTrendMaxSlope = 0.05;  // _TREND_MAX_SLOPE
constexpr double kPierMargin = 1.5;      // coarse_labels pier_margin
constexpr double kWeakFloorRatio = 0.02; // snapshot weak_dominant_floor

constexpr int64_t kMask32 = (1LL << 32) - 1;
constexpr int64_t kMask21 = (1LL << 21) - 1;

inline double nowSec()
{
    using namespace std::chrono;
    return duration_cast<duration<double>>(steady_clock::now().time_since_epoch()).count();
}

// Python 位运算口径的体素键（负 gx 走补码截断，与 numpy int64 结果一致）
inline int64_t voxelKey2(double x, double y, double cell)
{
    int64_t gx = static_cast<int64_t>(std::floor(x / cell)) + kOff;
    int64_t gy = static_cast<int64_t>(std::floor(y / cell)) + kOff;
    uint64_t u = (static_cast<uint64_t>(gx & kMask32) << kShift2) | static_cast<uint64_t>(gy & kMask32);
    return static_cast<int64_t>(u);
}

inline int64_t voxelKey3(double x, double y, double z, double voxel)
{
    int64_t gx = static_cast<int64_t>(std::floor(x / voxel)) + kOff;
    int64_t gy = static_cast<int64_t>(std::floor(y / voxel)) + kOff;
    int64_t gz = static_cast<int64_t>(std::floor(z / voxel)) + kOff;
    uint64_t u = (static_cast<uint64_t>(gx & kMask21) << 42) |
                 (static_cast<uint64_t>(gy & kMask21) << kShift3) |
                 static_cast<uint64_t>(gz & kMask21);
    return static_cast<int64_t>(u);
}

double medianOf(std::vector<double> &v)
{
    if (v.empty()) return 0.0;
    size_t n = v.size();
    size_t mid = n / 2;
    std::nth_element(v.begin(), v.begin() + mid, v.end());
    double hi = v[mid];
    if (n % 2) return hi;
    std::nth_element(v.begin(), v.begin() + mid - 1, v.end());
    double lo = v[mid - 1];
    return 0.5 * (lo + hi);
}

struct FloorsOut
{
    double deck = 0.0;
    double girder = 0.0;
    bool fallback = false;
};

// 镜像 segmentation._floors_from_hist（edges 由 (i0+i)*bw 生成，dw=bw）
FloorsOut floorsFromHist(const std::vector<int64_t> &h, int64_t i0, double bw, const live_seg::Params &p)
{
    FloorsOut f;
    if (h.empty())
    {
        f.deck = f.girder = 0.0;
        return f;
    }
    double lo = static_cast<double>(i0) * bw;
    f.deck = f.girder = lo;
    if (*std::max_element(h.begin(), h.end()) <= 0) return f;

    size_t peak = 0;
    for (size_t i = 1; i < h.size(); ++i)
        if (h[i] > h[peak]) peak = i;

    double girder = static_cast<double>(i0 + static_cast<int64_t>(peak)) * bw;
    double thr_floor = p.floor_ratio * static_cast<double>(h[peak]);
    int64_t f_i = static_cast<int64_t>(peak);
    while (f_i > 0 && static_cast<double>(h[f_i - 1]) >= thr_floor)
    {
        --f_i;
        girder = static_cast<double>(i0 + f_i) * bw;
    }
    double peak_z = static_cast<double>(i0 + static_cast<int64_t>(peak)) * bw + bw / 2.0;

    bool found = false;
    size_t top = 0;
    double thr_top = p.min_top_ratio * static_cast<double>(h[peak]);
    for (size_t i = 0; i + 1 < h.size(); ++i)
    {
        double e = static_cast<double>(i0 + static_cast<int64_t>(i)) * bw;
        if (e <= peak_z + p.above_margin) continue;
        if (static_cast<double>(h[i]) < thr_top) continue;
        if (!found || h[i] > h[top])
        {
            top = i;
            found = true;
        }
    }

    double deck;
    if (found)
    {
        size_t valley = top;
        for (int64_t i = static_cast<int64_t>(top); i > 0; --i)
        {
            if (h[i - 1] > h[i])
            {
                valley = static_cast<size_t>(i);
                break;
            }
        }
        deck = static_cast<double>(i0 + static_cast<int64_t>(valley)) * bw;
        if (deck < girder + p.min_girder_band) deck = girder + p.min_girder_band;
    }
    else
    {
        deck = girder + p.fallback_girder_height;
        f.fallback = true;
    }
    f.deck = deck - p.top_nudge;
    f.girder = girder - p.top_nudge;
    return f;
}

// 镜像 segmentation._robust_line
void robustLine(const std::vector<double> &xs, const std::vector<double> &ys, double &a, double &b)
{
    std::vector<double> slopes;
    size_t n = xs.size();
    slopes.reserve(n * (n - 1) / 2 + 1);
    for (size_t i = 0; i < n; ++i)
        for (size_t j = i + 1; j < n; ++j)
            if (std::fabs(xs[j] - xs[i]) > 1e-6)
                slopes.push_back((ys[j] - ys[i]) / (xs[j] - xs[i]));
    a = slopes.empty() ? 0.0 : medianOf(slopes);
    std::vector<double> intercepts(n);
    for (size_t i = 0; i < n; ++i) intercepts[i] = ys[i] - a * xs[i];
    b = medianOf(intercepts);
}

// 镜像 segmentation._fit_floor_trend
bool fitFloorTrend(const std::vector<double> &xs, const std::vector<double> &ds,
                   const std::vector<double> &gs, const std::vector<double> &ns,
                   double deck0, double girder0,
                   double &a_deck, double &b_deck, double &a_gir, double &b_gir)
{
    std::vector<double> kx, kd, kg;
    size_t kept = 0;
    for (size_t i = 0; i < xs.size(); ++i)
    {
        if (ns[i] < kTrendMinPts) continue;
        if (std::fabs(ds[i] - deck0) > kTrendGate) continue;
        if (std::fabs(gs[i] - girder0) > kTrendGate) continue;
        kx.push_back(xs[i]);
        kd.push_back(ds[i]);
        kg.push_back(gs[i]);
        ++kept;
    }
    if (static_cast<int>(kept) < kTrendMinSegs) return false;
    robustLine(kx, kd, a_deck, b_deck);
    robustLine(kx, kg, a_gir, b_gir);
    if (std::max(std::fabs(a_deck), std::fabs(a_gir)) > kTrendMaxSlope) return false;
    return true;
}

struct PComp
{
    double cx = 0.0, cy = 0.0, radius = 0.0, zmin = 0.0, zmax = 0.0;
    int64_t count = 0;
    int64_t cells = 0;
};

struct PGroup
{
    double cx = 0.0, cy = 0.0, radius = 0.0, zmin = 0.0, zmax = 0.0;
    int64_t count = 0;
    int64_t cells = 0;
};

struct LeafCell
{
    int64_t count = 0;
    float zmin = 0.0f, zmax = 0.0f;
};

// 镜像 live_stats.LiveStats._pier_components
std::vector<PComp> pierComponents(const std::unordered_map<int64_t, std::vector<float>> &cols,
                                  const live_seg::Params &p, double cap_floor)
{
    std::map<int64_t, LeafCell> act;
    for (const auto &kv : cols)
    {
        int64_t cnt = 0;
        float zmn = std::numeric_limits<float>::infinity();
        float zmx = -std::numeric_limits<float>::infinity();
        for (float z : kv.second)
        {
            if (static_cast<double>(z) < cap_floor)
            {
                ++cnt;
                if (z < zmn) zmn = z;
                if (z > zmx) zmx = z;
            }
        }
        if (cnt < static_cast<int64_t>(p.pier_cell_min_pts)) continue;
        // 与 Python 一致：float32 相减后再比较
        float span = zmx - zmn;
        if (static_cast<double>(span) < p.pier_min_span) continue;
        LeafCell c;
        c.count = cnt;
        c.zmin = zmn;
        c.zmax = zmx;
        act[kv.first] = c;
    }

    const double cell = p.pier_cell;
    std::unordered_set<int64_t> seen;
    std::vector<int64_t> stack;
    std::vector<int64_t> cells;
    std::vector<PComp> comps;
    for (const auto &kv : act)
    {
        if (seen.count(kv.first)) continue;
        stack.clear();
        cells.clear();
        stack.push_back(kv.first);
        seen.insert(kv.first);
        while (!stack.empty())
        {
            int64_t k = stack.back();
            stack.pop_back();
            cells.push_back(k);
            int64_t gx = k >> kShift2;
            int64_t gy = k & kMask32;
            for (int dx = -1; dx <= 1; ++dx)
            {
                for (int dy = -1; dy <= 1; ++dy)
                {
                    if (dx == 0 && dy == 0) continue;
                    int64_t nx = gx + dx, ny = gy + dy;
                    uint64_t u = (static_cast<uint64_t>(nx & kMask32) << kShift2) |
                                 static_cast<uint64_t>(ny & kMask32);
                    int64_t nk = static_cast<int64_t>(u);
                    if (!act.count(nk)) continue;
                    if (seen.count(nk)) continue;
                    seen.insert(nk);
                    stack.push_back(nk);
                }
            }
        }
        int64_t tot = 0;
        for (int64_t k : cells) tot += act.at(k).count;
        if (tot < static_cast<int64_t>(p.pier_min_cluster)) continue;
        double sxy = 0.0, syy = 0.0, sx = 0.0, sy = 0.0;
        double zmn = std::numeric_limits<double>::infinity(), zmx = -std::numeric_limits<double>::infinity();
        for (int64_t k : cells)
        {
            const LeafCell &lc = act.at(k);
            int64_t gx = k >> kShift2;
            int64_t gy = k & kMask32;
            double px = (static_cast<double>(gx - kOff) + 0.5) * cell;
            double py = (static_cast<double>(gy - kOff) + 0.5) * cell;
            double w = static_cast<double>(lc.count);
            sx += w * px;
            sy += w * py;
            sxy += w * px * py;
            syy += w * py * py;
            if (static_cast<double>(lc.zmin) < zmn) zmn = static_cast<double>(lc.zmin);
            if (static_cast<double>(lc.zmax) > zmx) zmx = static_cast<double>(lc.zmax);
        }
        (void)sxy;
        (void)syy;
        PComp c;
        c.cx = sx / static_cast<double>(tot);
        c.cy = sy / static_cast<double>(tot);
        double rmax = 0.0;
        for (int64_t k : cells)
        {
            int64_t gx = k >> kShift2;
            int64_t gy = k & kMask32;
            double px = (static_cast<double>(gx - kOff) + 0.5) * cell;
            double py = (static_cast<double>(gy - kOff) + 0.5) * cell;
            double h = std::hypot(px - c.cx, py - c.cy);
            if (h > rmax) rmax = h;
        }
        c.radius = rmax + cell * std::sqrt(2.0) / 2.0;
        c.zmin = zmn;
        c.zmax = zmx;
        c.count = tot;
        c.cells = static_cast<int64_t>(cells.size());
        comps.push_back(c);
    }
    return comps;
}

// 镜像 live_stats.LiveStats._pier_groups
std::vector<PGroup> pierGroups(std::vector<PComp> comps, double gap)
{
    std::stable_sort(comps.begin(), comps.end(),
                     [](const PComp &a, const PComp &b) { return a.cx < b.cx; });
    std::vector<std::vector<PComp>> groups;
    for (const auto &c : comps)
    {
        if (!groups.empty() && c.cx - groups.back().back().cx <= gap)
            groups.back().push_back(c);
        else
            groups.push_back(std::vector<PComp>{c});
    }
    std::vector<PGroup> out;
    for (const auto &g : groups)
    {
        double w = 0.0, sx = 0.0, sy = 0.0;
        int64_t cnt = 0, cells = 0;
        double zmn = std::numeric_limits<double>::infinity(), zmx = -std::numeric_limits<double>::infinity();
        for (const auto &c : g)
        {
            w += static_cast<double>(c.count);
            sx += static_cast<double>(c.count) * c.cx;
            sy += static_cast<double>(c.count) * c.cy;
            cnt += c.count;
            cells += c.cells;
            if (c.zmin < zmn) zmn = c.zmin;
            if (c.zmax > zmx) zmx = c.zmax;
        }
        PGroup o;
        o.cx = sx / w;
        o.cy = sy / w;
        o.radius = 0.0;
        for (const auto &c : g)
        {
            double r = std::hypot(c.cx - o.cx, c.cy - o.cy) + c.radius;
            if (r > o.radius) o.radius = r;
        }
        o.count = cnt;
        o.cells = cells;
        o.zmin = zmn;
        o.zmax = zmx;
        out.push_back(o);
    }
    return out;
}

// 镜像 segmentation._fit_bridge_axis（2x2 对称阵解析 eigh，对 numpy 符号约定）
bool fitBridgeAxis(const std::vector<std::array<double, 2>> &pts,
                   std::array<double, 2> &origin, double &axis_angle_deg)
{
    if (pts.size() < 2) return false;
    double mx = 0.0, my = 0.0;
    for (const auto &q : pts)
    {
        mx += q[0];
        my += q[1];
    }
    mx /= static_cast<double>(pts.size());
    my /= static_cast<double>(pts.size());
    double sxx = 0.0, sxy = 0.0, syy = 0.0;
    for (const auto &q : pts)
    {
        double dx = q[0] - mx, dy = q[1] - my;
        sxx += dx * dx;
        sxy += dx * dy;
        syy += dy * dy;
    }
    double n1 = static_cast<double>(pts.size() - 1);
    double a = sxx / n1, b = sxy / n1, d = syy / n1;
    double ax = 0.0, ay = 0.0;
    if (std::fabs(b) <= 1e-18)
    {
        if (a >= d)
        {
            ax = 1.0;
            ay = 0.0;
        }
        else
        {
            ax = 0.0;
            ay = 1.0;
        }
    }
    else
    {
        double lmax = ((a + d) + std::sqrt((a - d) * (a - d) + 4.0 * b * b)) / 2.0;
        ax = b;
        ay = lmax - a;
        double nrm = std::hypot(ax, ay);
        if (nrm < 1e-12)
        {
            ax = lmax - d;
            ay = b;
            nrm = std::hypot(ax, ay);
        }
        if (nrm < 1e-12) return false;
        ax /= nrm;
        ay /= nrm;
    }
    if (ax < 0.0 || (std::fabs(ax) < 1e-9 && ay < 0.0))
    {
        ax = -ax;
        ay = -ay;
    }
    double nrm = std::hypot(ax, ay);
    if (nrm < 1e-9) return false;
    ax /= nrm;
    ay /= nrm;
    double ang = std::atan2(ay, ax) * 180.0 / M_PI;
    if (ang < 0.0) ang += 180.0;
    if (ang >= 180.0) ang -= 180.0;
    origin = {mx, my};
    axis_angle_deg = ang;
    return true;
}

bool isBlocking(const live_seg::Snapshot &sn)
{
    for (const auto &w : sn.warnings)
        if (w == "insufficient_height" || w == "weak_dominant_floor" || w == "deck_floor_fallback")
            return true;
    return false;
}

bool isDegraded(const live_seg::Snapshot &sn)
{
    for (const auto &w : sn.warnings)
        if (w == "sparse" || w == "no_piers" || w == "few_piers" || w == "no_axis")
            return true;
    return false;
}

const char *statusOf(const live_seg::Snapshot &sn)
{
    if (isBlocking(sn)) return "blocked";
    if (isDegraded(sn)) return "degraded";
    return "ok";
}

bool pointInRange(const live_seg::PointT &q, double r)
{
    if (!std::isfinite(q.x) || !std::isfinite(q.y) || !std::isfinite(q.z)) return false;
    if (r <= 0.0) return true;
    return std::fabs(q.x) <= r && std::fabs(q.y) <= r && std::fabs(q.z) <= r;
}

// ---- 文件系统 ----
bool mkdirP(const std::string &path)
{
    if (path.empty()) return false;
    struct stat st;
    if (::stat(path.c_str(), &st) == 0) return S_ISDIR(st.st_mode);
    size_t pos = 0;
    while ((pos = path.find('/', pos + 1)) != std::string::npos)
    {
        std::string sub = path.substr(0, pos);
        if (sub.empty()) continue;
        if (::mkdir(sub.c_str(), 0755) != 0 && errno != EEXIST) return false;
    }
    return ::mkdir(path.c_str(), 0755) == 0 || errno == EEXIST;
}

std::string dirName(const std::string &p)
{
    size_t pos = p.find_last_of('/');
    if (pos == std::string::npos) return std::string();
    return p.substr(0, pos);
}

std::string pathJoin(const std::string &a, const std::string &b)
{
    if (a.empty()) return b;
    if (!a.empty() && a.back() == '/') return a + b;
    return a + "/" + b;
}

bool writeBytes(const std::string &path, const void *data, size_t n)
{
    std::ofstream f(path, std::ios::binary);
    if (!f) return false;
    if (n) f.write(reinterpret_cast<const char *>(data), static_cast<std::streamsize>(n));
    return f.good();
}

bool writeTextFile(const std::string &path, const std::string &s)
{
    std::ofstream f(path);
    if (!f) return false;
    f << s;
    return f.good();
}

// numpy .npy v1.0：头部长度使 (10 + hlen) 对齐到 64 字节
bool writeNpy(const std::string &path, const std::string &descr,
              const std::string &shape, const void *data, size_t bytes)
{
    std::ostringstream h;
    h << "{'descr': '" << descr << "', 'fortran_order': False, 'shape': " << shape << ", }";
    std::string header = h.str();
    while ((header.size() + 10) % 64 != 0) header.push_back(' ');
    header.push_back('\n');

    std::ofstream f(path, std::ios::binary);
    if (!f) return false;
    const char magic[6] = {'\x93', 'N', 'U', 'M', 'P', 'Y'};
    f.write(magic, 6);
    const uint8_t ver[2] = {1, 0};
    f.write(reinterpret_cast<const char *>(ver), 2);
    uint16_t hlen = static_cast<uint16_t>(header.size());
    f.write(reinterpret_cast<const char *>(&hlen), 2);
    f.write(header.data(), static_cast<std::streamsize>(header.size()));
    if (bytes) f.write(reinterpret_cast<const char *>(data), static_cast<std::streamsize>(bytes));
    return f.good();
}

// 与 colorize.write_rgb_pcd 完全一致的 PCD（x y z rgb，rgb 按 float32 位模式存）
bool writeRgbPcd(const std::string &path, const live_seg::CloudRGB &cloud)
{
    size_t n = cloud.size();
    std::ostringstream h;
    h << "# .PCD v0.7 - Point Cloud Data file format\n"
      << "VERSION 0.7\n"
      << "FIELDS x y z rgb\n"
      << "SIZE 4 4 4 4\n"
      << "TYPE F F F F\n"
      << "COUNT 1 1 1 1\n"
      << "WIDTH " << n << "\n"
      << "HEIGHT 1\n"
      << "VIEWPOINT 0 0 0 1 0 0 0\n"
      << "POINTS " << n << "\n"
      << "DATA binary\n";
    std::ofstream f(path, std::ios::binary);
    if (!f) return false;
    f.write(h.str().data(), static_cast<std::streamsize>(h.str().size()));
    for (const auto &p : cloud.points)
    {
        float rec[4] = {p.x, p.y, p.z, 0.0f};
        std::memcpy(&rec[3], &p.rgb, 4);
        f.write(reinterpret_cast<const char *>(rec), 16);
    }
    return f.good();
}

std::string jsonEscape(const std::string &s)
{
    std::string o;
    o.reserve(s.size() + 8);
    for (char c : s)
    {
        switch (c)
        {
        case '\\': o += "\\\\"; break;
        case '"': o += "\\\""; break;
        case '\n': o += "\\n"; break;
        case '\r': o += "\\r"; break;
        case '\t': o += "\\t"; break;
        default:
            if (static_cast<unsigned char>(c) < 0x20) o += ' ';
            else o += c;
        }
    }
    return o;
}

std::string jnum(double v)
{
    if (!std::isfinite(v)) return "null";
    std::ostringstream o;
    o << std::setprecision(10) << v;
    return o.str();
}

std::string shellQuote(const std::string &s)
{
    std::string o = "'";
    for (char c : s)
    {
        if (c == '\'') o += "'\\''";
        else o += c;
    }
    o += "'";
    return o;
}

// 结束段：fork Python 精分/评定（与既有自动分割相同的 nohup+nice 方式）
void launchPythonRefine(const std::string &save_path, const std::string &out_dir, const live_seg::Params &p)
{
    const std::string script = std::string(POINTCLOUD_TOOLS_DIR) + "/segmentation_cli.py";
    if (::access(script.c_str(), R_OK) != 0)
    {
        std::cerr << "[live_seg] 未找到 " << script << "，跳过后台精分" << std::endl;
        return;
    }
    std::ostringstream cmd;
    cmd << "nohup nice -n 19 python3 " << shellQuote(script)
        << " --emit-live"
        << " --model " << shellQuote(save_path)
        << " --out-dir " << shellQuote(out_dir)
        << " --snapshot " << shellQuote(pathJoin(out_dir, "live_snapshot.json"))
        << " --coarse-labels " << shellQuote(pathJoin(out_dir, "live_coarse_labels.npy"))
        << " --vote-keys " << shellQuote(pathJoin(out_dir, "live_vote_keys.npy"))
        << " --vote-counts " << shellQuote(pathJoin(out_dir, "live_vote_counts.npy"))
        << " --vote-voxel " << p.vote_voxel
        << " > /tmp/seg_live_auto.log 2>&1 &";
    int rc = std::system(cmd.str().c_str());
    if (rc != 0)
        std::cerr << "[live_seg] 启动后台精分失败 (rc=" << rc << ")" << std::endl;
    else
        std::cout << "[live_seg] 已启动后台精分: " << out_dir << " (日志 /tmp/seg_live_auto.log)" << std::endl;
}

} // namespace

namespace live_seg
{

LiveSeg::LiveSeg(const Params &p) : p_(p) {}

LiveSeg::~LiveSeg()
{
    stop();
}

void LiveSeg::setPublishCallback(PublishCb cb)
{
    pub_cb_ = std::move(cb);
}

// ---------------- ZHist ----------------

void LiveSeg::ZHist::add(const float *z, size_t n, double bw)
{
    if (n == 0) return;
    double zmin = std::numeric_limits<double>::infinity();
    double zmax = -std::numeric_limits<double>::infinity();
    for (size_t i = 0; i < n; ++i)
    {
        double v = static_cast<double>(z[i]);
        if (v < zmin) zmin = v;
        if (v > zmax) zmax = v;
    }
    int64_t i0_new = static_cast<int64_t>(std::floor(zmin / bw));
    int64_t i1 = static_cast<int64_t>(std::floor(zmax / bw)) + 1;
    if (bins.empty())
    {
        bins.assign(static_cast<size_t>(i1 - i0_new), 0);
        i0 = i0_new;
    }
    else
    {
        int64_t cur1 = i0 + static_cast<int64_t>(bins.size());
        int64_t new0 = std::min(i0, i0_new);
        int64_t new1 = std::max(cur1, i1);
        int64_t left = i0 - new0;
        int64_t right = new1 - cur1;
        if (left > 0 || right > 0)
        {
            std::vector<int64_t> nb(static_cast<size_t>(new1 - new0), 0);
            std::copy(bins.begin(), bins.end(), nb.begin() + static_cast<ptrdiff_t>(left));
            bins.swap(nb);
            i0 = new0;
        }
    }
    for (size_t i = 0; i < n; ++i)
    {
        int64_t idx = static_cast<int64_t>(std::floor(static_cast<double>(z[i]) / bw)) - i0;
        if (idx >= 0 && idx < static_cast<int64_t>(bins.size())) ++bins[static_cast<size_t>(idx)];
    }
}

// ---------------- 线程 ----------------

void LiveSeg::start()
{
    if (!p_.enable) return;
    if (th_.joinable()) return;
    out_dir_ = p_.out_dir;
    if (!out_dir_.empty()) mkdirP(out_dir_);
    {
        std::lock_guard<std::mutex> lk(mu_);
        stop_ = false;
    }
    t_start_ = nowSec();
    th_ = std::thread(&LiveSeg::tickLoop, this);
}

void LiveSeg::stop()
{
    {
        std::lock_guard<std::mutex> lk(mu_);
        stop_ = true;
    }
    cv_.notify_all();
    if (th_.joinable()) th_.join();
}

void LiveSeg::pushFrame(const Cloud::Ptr &world)
{
    if (!world || world->empty()) return;
    std::unique_lock<std::mutex> lk(mu_);
    if (stop_) return;
    pending_.push_back(world);
    lk.unlock();
    cv_.notify_one();
}

void LiveSeg::tickLoop()
{
    std::unique_lock<std::mutex> lk(mu_);
    const size_t every = static_cast<size_t>(std::max(1, p_.snapshot_every));
    while (!stop_)
    {
        if (pending_.size() >= every)
        {
            // 只取整块（N 的整数倍）：余数留在队列，保证"每 N 帧一次快照"的节拍
            // 与 Python live_monitor 的 n_frames % every == 0 完全一致
            size_t take = (pending_.size() / every) * every;
            std::vector<Cloud::Ptr> batch;
            batch.reserve(take);
            batch.assign(pending_.begin(), pending_.begin() + static_cast<std::ptrdiff_t>(take));
            pending_.erase(pending_.begin(), pending_.begin() + static_cast<std::ptrdiff_t>(take));
            lk.unlock();
            processBatch(batch);
            lk.lock();
            continue;
        }
        cv_.wait_for(lk, std::chrono::milliseconds(50));
    }
}

void LiveSeg::processBatch(std::vector<Cloud::Ptr> &batch)
{
    const size_t every = static_cast<size_t>(std::max(1, p_.snapshot_every));
    for (size_t i = 0; i < batch.size(); i += every)
    {
        const size_t end = std::min(batch.size(), i + every);
        std::vector<Cloud::Ptr> chunk(batch.begin() + static_cast<std::ptrdiff_t>(i),
                                      batch.begin() + static_cast<std::ptrdiff_t>(end));
        std::vector<Cloud::Ptr> ok;
        ok.reserve(chunk.size());
        for (const auto &c : chunk)
            if (c && accumulateFrame(*c)) ok.push_back(c);

        Snapshot sn = makeSnapshot();
        last_snap_ = sn;
        if (isBlocking(sn))
        {
            ++blocked_ticks_;
        }
        else
        {
            if (isDegraded(sn)) ++degraded_ticks_;
            if (!ok.empty()) voteFrames(ok, sn);
        }
        ++tick_count_;
        publishSnapshot(sn);
    }
}

bool LiveSeg::accumulateFrame(const Cloud &src)
{
    if (capped_points_ || capped_voxels_) return false;
    if (src.empty()) return false;
    if (n_points_ >= p_.max_points)
    {
        capped_points_ = true;
        std::cerr << "[live_seg] 首访点达到上限 " << p_.max_points << "，停止累积" << std::endl;
        return false;
    }

    size_t n = src.size();
    Cloud filtered;
    const Cloud *cp = &src;
    bool need_filter = false;
    for (const auto &q : src.points)
    {
        if (!pointInRange(q, p_.max_range))
        {
            need_filter = true;
            break;
        }
    }
    if (need_filter)
    {
        filtered.reserve(n);
        for (const auto &q : src.points)
            if (pointInRange(q, p_.max_range)) filtered.push_back(q);
        if (filtered.empty()) return false;
        cp = &filtered;
        n = filtered.size();
    }

    // add_frame
    ++n_frames_;
    n_frame_points_ += static_cast<int64_t>(n);
    float zmn = std::numeric_limits<float>::infinity();
    float zmx = -std::numeric_limits<float>::infinity();
    std::vector<float> zv(n);
    std::vector<int64_t> seg(n);
    for (size_t i = 0; i < n; ++i)
    {
        const auto &q = cp->points[i];
        zv[i] = q.z;
        if (q.z < zmn) zmn = q.z;
        if (q.z > zmx) zmx = q.z;
        seg[i] = static_cast<int64_t>(std::floor(static_cast<double>(q.x) / kTrendSeg));
    }
    if (!has_frame_z_)
    {
        frame_zmin_ = zmn;
        frame_zmax_ = zmx;
        has_frame_z_ = true;
    }
    else
    {
        if (zmn < frame_zmin_) frame_zmin_ = zmn;
        if (zmx > frame_zmax_) frame_zmax_ = zmx;
    }

    // add_map: 先 dz / dxz（与 Python 顺序一致）
    dhist_.add(zv.data(), n, p_.z_bin);
    {
        std::unordered_map<int64_t, std::vector<float>> groups;
        groups.reserve(256);
        for (size_t i = 0; i < n; ++i) groups[seg[i]].push_back(zv[i]);
        for (const auto &kv : groups) xhists_[kv.first].add(kv.second.data(), kv.second.size(), p_.z_bin);
    }

    // 首访点去重（mask 按旧键集判定：帧内重复键都算新点，与 Python 一致）
    std::vector<uint8_t> mask(n, 1);
    int64_t nnew = static_cast<int64_t>(n);
    if (!keys_.empty())
    {
        nnew = 0;
        for (size_t i = 0; i < n; ++i)
        {
            const auto &q = cp->points[i];
            int64_t k = voxelKey3(q.x, q.y, q.z, p_.voxel);
            uint8_t m = keys_.count(k) ? 0 : 1;
            mask[i] = m;
            nnew += m;
        }
    }
    if (nnew == 0) return true;

    if (static_cast<long long>(keys_.size()) + nnew > p_.max_voxels)
    {
        capped_voxels_ = true;
        std::cerr << "[live_seg] 首访体素达到上限 " << p_.max_voxels << "，停止累积" << std::endl;
        return false;
    }

    std::vector<float> znew;
    znew.reserve(static_cast<size_t>(nnew));
    for (size_t i = 0; i < n; ++i)
    {
        if (!mask[i]) continue;
        const auto &q = cp->points[i];
        keys_.insert(voxelKey3(q.x, q.y, q.z, p_.voxel));
        cols_[voxelKey2(q.x, q.y, p_.pier_cell)].push_back(q.z);
        znew.push_back(q.z);
    }
    hist_.add(znew.data(), znew.size(), p_.z_bin);

    n_points_ += nnew;
    n_input_points_ += static_cast<int64_t>(n); // 只有 added>0 的帧计入（对齐 live_monitor.all_pts）
    ++n_map_updates_;
    return true;
}

void LiveSeg::voteFrames(const std::vector<Cloud::Ptr> &frames, const Snapshot &sn)
{
    int64_t total = 0;
    bool cap = false;
    const long long vote_cap = 2 * p_.max_voxels;
    for (const auto &c : frames)
    {
        if (!c) continue;
        std::vector<int8_t> labs(c->size());
        coarseLabels(*c, sn, labs);
        for (size_t i = 0; i < labs.size(); ++i)
        {
            if (static_cast<long long>(votes_.size()) >= vote_cap)
            {
                cap = true;
                break;
            }
            const auto &q = c->points[i];
            int cls = labs[i] < 0 ? 4 : static_cast<int>(labs[i]);
            int64_t k = voxelKey3(q.x, q.y, q.z, p_.vote_voxel);
            votes_[k][static_cast<size_t>(cls)] += 1;
        }
        if (cap) break;
        total += static_cast<int64_t>(c->size());
    }
    if (cap)
    {
        capped_voxels_ = true;
        std::cerr << "[live_seg] 投票体素达到上限，停止投票" << std::endl;
    }
    ++vote_n_frames_;
    vote_n_points_ += total;
}

// ---------------- 快照（镜像 LiveStats.snapshot） ----------------

Snapshot LiveSeg::makeSnapshot() const
{
    Snapshot sn;
    sn.n_frames = n_frames_;
    sn.n_frame_points = n_frame_points_;
    sn.n_input_points = n_input_points_;
    sn.n_points = n_points_;
    sn.n_voxels = static_cast<long long>(keys_.size());

    if (hist_.bins.empty() || n_points_ == 0)
    {
        sn.warnings.push_back("empty");
        return sn;
    }

    int64_t total = 0;
    for (int64_t v : hist_.bins) total += v;
    double lo = hist_.edge(0, p_.z_bin);
    double hi = hist_.edge(hist_.size(), p_.z_bin);

    const std::vector<int64_t> *uh = dhist_.bins.empty() ? &hist_.bins : &dhist_.bins;
    const int64_t ui0 = dhist_.bins.empty() ? hist_.i0 : dhist_.i0;

    FloorsOut fo = floorsFromHist(*uh, ui0, p_.z_bin, p_);
    double deck = fo.deck;
    double girder = fo.girder;
    double cap = deck - p_.cap_height;
    if (girder < cap) girder = cap;
    sn.deck_floor = deck;
    sn.girder_bottom = girder;
    sn.cap_floor = cap;
    sn.has_floors = true;
    sn.empty = false;

    // 纵向层界趋势
    if (!xhists_.empty())
    {
        std::vector<double> xs, ds, gs, ns;
        for (const auto &kv : xhists_)
        {
            const ZHist &h = kv.second;
            if (h.bins.empty()) continue;
            FloorsOut f2 = floorsFromHist(h.bins, h.i0, p_.z_bin, p_);
            int64_t s = 0;
            for (int64_t v : h.bins) s += v;
            xs.push_back((static_cast<double>(kv.first) + 0.5) * kTrendSeg);
            ds.push_back(f2.deck);
            gs.push_back(f2.girder);
            ns.push_back(static_cast<double>(s));
        }
        double ad = 0.0, bd = 0.0, ag = 0.0, bg = 0.0;
        if (fitFloorTrend(xs, ds, gs, ns, deck, girder, ad, bd, ag, bg))
        {
            sn.has_trend = true;
            sn.a_deck = ad;
            sn.b_deck = bd;
            sn.a_gir = ag;
            sn.b_gir = bg;
        }
    }

    // 墩位（2m 列 → 连通簇 → 纵向合并）
    std::vector<PComp> comps = pierComponents(cols_, p_, sn.cap_floor);
    std::vector<PGroup> groups = pierGroups(comps, p_.pier_group_gap);
    sn.pier_count = static_cast<long long>(groups.size());
    sn.pier_centers.reserve(groups.size());
    sn.pier_spans.reserve(groups.size());
    sn.pier_radii.reserve(groups.size());
    for (const auto &g : groups)
    {
        sn.pier_centers.push_back({g.cx, g.cy});
        sn.pier_spans.push_back({g.zmin, g.zmax});
        sn.pier_radii.push_back(g.radius);
    }
    if (groups.size() >= 2)
    {
        std::array<double, 2> origin{{0.0, 0.0}};
        double ang = 0.0;
        if (fitBridgeAxis(sn.pier_centers, origin, ang))
        {
            sn.has_axis = true;
            sn.axis_origin = origin;
            sn.axis_angle_deg = ang;
        }
    }

    // 告警（顺序与 Python 一致）
    if (total < static_cast<int64_t>(p_.min_unique_points)) sn.warnings.push_back("sparse");
    if (hi - lo < p_.min_height) sn.warnings.push_back("insufficient_height");
    int64_t used_max = 0, used_sum = 0;
    for (int64_t v : *uh)
    {
        used_sum += v;
        if (v > used_max) used_max = v;
    }
    if (static_cast<double>(used_max) < kWeakFloorRatio * static_cast<double>(used_sum))
        sn.warnings.push_back("weak_dominant_floor");

    size_t peak = 0;
    for (size_t i = 1; i < uh->size(); ++i)
        if ((*uh)[i] > (*uh)[peak]) peak = i;
    double peak_z = static_cast<double>(ui0 + static_cast<int64_t>(peak)) * p_.z_bin + p_.z_bin / 2.0;
    double thr_top = p_.min_top_ratio * static_cast<double>((*uh)[peak]);
    bool any_top = false;
    for (size_t i = 0; i + 1 < uh->size(); ++i)
    {
        double e = static_cast<double>(ui0 + static_cast<int64_t>(i)) * p_.z_bin;
        if (e > peak_z + p_.above_margin && static_cast<double>((*uh)[i]) >= thr_top)
        {
            any_top = true;
            break;
        }
    }
    if (!any_top && std::fabs((sn.deck_floor - sn.girder_bottom) - p_.fallback_girder_height) < 1e-6)
        sn.warnings.push_back("deck_floor_fallback");

    if (groups.empty()) sn.warnings.push_back("no_piers");
    else if (groups.size() < 2) sn.warnings.push_back("few_piers");
    else if (!sn.has_axis) sn.warnings.push_back("no_axis");

    return sn;
}

// 镜像 live_monitor.finalize 前的 coarse_vote（按投票体素 argmax）
void LiveSeg::voteLabels(const Cloud &c, std::vector<int8_t> &out) const
{
    out.assign(c.size(), -1);
    for (size_t i = 0; i < c.size(); ++i)
    {
        const auto &q = c.points[i];
        int64_t k = voxelKey3(q.x, q.y, q.z, p_.vote_voxel);
        auto it = votes_.find(k);
        if (it == votes_.end()) continue;
        size_t best = 0;
        for (size_t j = 1; j < 5; ++j)
            if (it->second[j] > it->second[best]) best = j;
        if (best < 4) out[i] = static_cast<int8_t>(best);
    }
}

// 镜像 live_stats.coarse_labels
void LiveSeg::coarseLabels(const Cloud &c, const Snapshot &sn, std::vector<int8_t> &out) const
{
    out.assign(c.size(), -1);
    if (!sn.has_floors) return;
    const double zd0 = sn.deck_floor;
    const double zg0 = sn.girder_bottom;
    const double zc0 = sn.cap_floor;
    const double ch = zd0 - zc0;
    for (size_t i = 0; i < c.size(); ++i)
    {
        const auto &q = c.points[i];
        double z = static_cast<double>(q.z);
        double zd = zd0, zg = zg0, zc = zc0;
        if (sn.has_trend)
        {
            zd = sn.a_deck * static_cast<double>(q.x) + sn.b_deck;
            zg = sn.a_gir * static_cast<double>(q.x) + sn.b_gir;
            zc = zd - ch;
            if (zg < zc) zg = zc;
        }
        int8_t lab;
        if (z >= zd)
        {
            lab = 3;
        }
        else if (z >= zg)
        {
            lab = 2;
        }
        else if (z >= zc)
        {
            lab = 1;
        }
        else
        {
            bool inside = false;
            double x = static_cast<double>(q.x);
            double y = static_cast<double>(q.y);
            for (size_t j = 0; j < sn.pier_centers.size(); ++j)
            {
                double rr = sn.pier_radii[j] + kPierMargin;
                double dx = x - sn.pier_centers[j][0];
                double dy = y - sn.pier_centers[j][1];
                if (dx * dx + dy * dy <= rr * rr)
                {
                    inside = true;
                    break;
                }
            }
            lab = inside ? 0 : -1;
        }
        out[i] = lab;
    }
}

// ---------------- 预览 / 发布 ----------------

CloudRGB::Ptr LiveSeg::buildPreviewCloud() const
{
    CloudRGB::Ptr out(new CloudRGB());
    out->points.reserve(votes_.size());
    const float deck[3] = {0.85f, 0.10f, 0.10f};
    const float pier[3] = {0.10f, 0.35f, 0.90f};
    const float girder[3] = {0.10f, 0.70f, 0.25f};
    const float cap[3] = {0.95f, 0.60f, 0.10f};
    const float noise[3] = {0.55f, 0.55f, 0.55f};
    for (const auto &kv : votes_)
    {
        int64_t key = kv.first;
        int64_t gx = key >> 42;
        int64_t gy = (key >> kShift3) & kMask21;
        int64_t gz = key & kMask21;
        CloudRGB::PointType p;
        p.x = static_cast<float>((static_cast<double>(gx - kOff) + 0.5) * p_.vote_voxel);
        p.y = static_cast<float>((static_cast<double>(gy - kOff) + 0.5) * p_.vote_voxel);
        p.z = static_cast<float>((static_cast<double>(gz - kOff) + 0.5) * p_.vote_voxel);
        size_t best = 0;
        for (size_t j = 1; j < 5; ++j)
            if (kv.second[j] > kv.second[best]) best = j;
        const float *rgb = noise;
        if (best == 0) rgb = pier;
        else if (best == 1) rgb = cap;
        else if (best == 2) rgb = girder;
        else if (best == 3) rgb = deck;
        uint8_t r = static_cast<uint8_t>(std::min(std::max(rgb[0], 0.0f), 1.0f) * 255.0f);
        uint8_t g = static_cast<uint8_t>(std::min(std::max(rgb[1], 0.0f), 1.0f) * 255.0f);
        uint8_t b = static_cast<uint8_t>(std::min(std::max(rgb[2], 0.0f), 1.0f) * 255.0f);
        p.rgb = (static_cast<uint32_t>(r) << 16) | (static_cast<uint32_t>(g) << 8) | static_cast<uint32_t>(b);
        out->points.push_back(p);
    }
    out->width = static_cast<uint32_t>(out->points.size());
    out->height = 1;
    out->is_dense = true;
    return out;
}

void LiveSeg::maybeWritePreview()
{
    if (!out_dir_.empty() && last_preview_ && !last_preview_->empty())
        writeRgbPcd(pathJoin(out_dir_, "live_preview.pcd"), *last_preview_);
}

void LiveSeg::publishSnapshot(const Snapshot &sn)
{
    last_stats_json_ = snapshotJson(sn);
    double now = nowSec();
    double interval = std::max(1.0, p_.preview_sec);
    bool due = (last_preview_t_ <= 0.0) || (now - last_preview_t_ >= interval);
    CloudRGB::Ptr cloud;
    if (due && !votes_.empty())
    {
        cloud = buildPreviewCloud();
        last_preview_ = cloud;
        last_preview_t_ = now;
        last_publish_t_ = now;
        if (!out_dir_.empty()) writeRgbPcd(pathJoin(out_dir_, "live_preview.pcd"), *cloud);
    }
    if (pub_cb_) pub_cb_(cloud, last_stats_json_);
}

// ---------------- JSON ----------------

std::string LiveSeg::snapshotJson(const Snapshot &sn) const
{
    std::ostringstream o;
    o << "{\"source\":\"fast_lio_live_seg\"";
    o << ",\"empty\":" << (sn.empty ? "true" : "false");
    o << ",\"n_frames\":" << sn.n_frames;
    o << ",\"n_frame_points\":" << sn.n_frame_points;
    o << ",\"n_input_points\":" << sn.n_input_points;
    o << ",\"n_map_updates\":" << n_map_updates_;
    o << ",\"n_points\":" << sn.n_points;
    o << ",\"n_voxels\":" << sn.n_voxels;
    o << ",\"warnings\":[";
    for (size_t i = 0; i < sn.warnings.size(); ++i)
    {
        if (i) o << ",";
        o << "\"" << sn.warnings[i] << "\"";
    }
    o << "]";
    o << ",\"deck_floor\":" << (sn.has_floors ? jnum(sn.deck_floor) : std::string("null"));
    o << ",\"girder_bottom\":" << (sn.has_floors ? jnum(sn.girder_bottom) : std::string("null"));
    o << ",\"cap_floor\":" << (sn.has_floors ? jnum(sn.cap_floor) : std::string("null"));
    o << ",\"floor_trend\":";
    if (sn.has_trend)
        o << "{\"a_deck\":" << jnum(sn.a_deck) << ",\"b_deck\":" << jnum(sn.b_deck)
          << ",\"a_gir\":" << jnum(sn.a_gir) << ",\"b_gir\":" << jnum(sn.b_gir) << "}";
    else
        o << "null";
    o << ",\"pier_count\":" << sn.pier_count;
    o << ",\"pier_centers\":[";
    for (size_t i = 0; i < sn.pier_centers.size(); ++i)
    {
        if (i) o << ",";
        o << "[" << jnum(sn.pier_centers[i][0]) << "," << jnum(sn.pier_centers[i][1]) << "]";
    }
    o << "],\"pier_spans\":[";
    for (size_t i = 0; i < sn.pier_spans.size(); ++i)
    {
        if (i) o << ",";
        o << "[" << jnum(sn.pier_spans[i][0]) << "," << jnum(sn.pier_spans[i][1]) << "]";
    }
    o << "],\"pier_radii\":[";
    for (size_t i = 0; i < sn.pier_radii.size(); ++i)
    {
        if (i) o << ",";
        o << jnum(sn.pier_radii[i]);
    }
    o << "]";
    o << ",\"axis_origin\":";
    if (sn.has_axis) o << "[" << jnum(sn.axis_origin[0]) << "," << jnum(sn.axis_origin[1]) << "]";
    else o << "null";
    o << ",\"axis_angle_deg\":" << (sn.has_axis ? jnum(sn.axis_angle_deg) : std::string("null"));
    o << ",\"vote\":{\"n_frames\":" << vote_n_frames_ << ",\"n_points\":" << vote_n_points_
      << ",\"n_voxels\":" << static_cast<long long>(votes_.size())
      << ",\"blocked_ticks\":" << blocked_ticks_ << ",\"degraded_ticks\":" << degraded_ticks_ << "}";
    o << ",\"capacity\":{\"capped_points\":" << (capped_points_ ? "true" : "false")
      << ",\"capped_voxels\":" << (capped_voxels_ ? "true" : "false")
      << ",\"max_points\":" << p_.max_points << ",\"max_voxels\":" << p_.max_voxels << "}";
    o << ",\"status\":\"" << statusOf(sn) << "\"";
    double el = (t_start_ > 0.0) ? nowSec() - t_start_ : 0.0;
    o << ",\"elapsed_sec\":" << jnum(el);
    if (!out_dir_.empty()) o << ",\"out_dir\":\"" << jsonEscape(out_dir_) << "\"";
    o << "}";
    return o.str();
}

// ---------------- 结束段 ----------------

void LiveSeg::selectOutDir(const std::string &save_path)
{
    // 本次运行产物统一归档到运行文件夹（save_path 所在目录，如 PCD/bridge17/）；
    // out_dir 参数只用于运行期实时预览，不再决定结束段产物位置
    std::string d = dirName(save_path);
    if (!d.empty())
    {
        out_dir_ = d;
        return;
    }
    out_dir_ = p_.out_dir.empty() ? std::string("live_seg_out") : p_.out_dir;
}

void LiveSeg::finalize(const std::string &save_path, const Cloud::Ptr &ground_removed)
{
    if (finalized_.exchange(true)) return;
    stop();

    // 残留帧 flush（Python live_monitor 会丢弃 <snapshot_every 的尾部帧；此处补齐）
    std::deque<Cloud::Ptr> rest;
    {
        std::lock_guard<std::mutex> lk(mu_);
        rest.swap(pending_);
    }
    if (!rest.empty())
    {
        std::vector<Cloud::Ptr> batch;
        batch.reserve(rest.size());
        batch.assign(rest.begin(), rest.end());
        std::vector<Cloud::Ptr> ok;
        for (const auto &c : batch)
            if (c && accumulateFrame(*c)) ok.push_back(c);
        Snapshot sn = makeSnapshot();
        if (!ok.empty() && !isBlocking(sn)) voteFrames(ok, sn);
        last_snap_ = sn;
    }
    else
    {
        last_snap_ = makeSnapshot();
    }

    selectOutDir(save_path);
    if (!out_dir_.empty() && !mkdirP(out_dir_))
        std::cerr << "[live_seg] 无法创建输出目录: " << out_dir_ << std::endl;

    std::cout << "[live_seg] 结束: " << last_snap_.n_frames << " 帧 / 首访点 "
              << last_snap_.n_points << " / 体素 " << last_snap_.n_voxels
              << " / 投票体素 " << votes_.size() << " / 告警 "
              << (last_snap_.warnings.empty() ? "-" : last_snap_.warnings.front())
              << (last_snap_.warnings.size() > 1 ? ",..." : "") << std::endl;

    if (!out_dir_.empty())
    {
        std::string js = snapshotJson(last_snap_);
        js.insert(1, "\"save_path\":\"" + jsonEscape(save_path) + "\",");
        writeTextFile(pathJoin(out_dir_, "live_snapshot.json"), js + "\n");
    }

    // sidecar: 结束段粗标签（供 Python 同口径 assess；点序与 save_cloud 一致）
    if (!out_dir_.empty() && ground_removed && !ground_removed->empty())
    {
        std::vector<int8_t> labs;
        voteLabels(*ground_removed, labs);
        bool ok = writeNpy(pathJoin(out_dir_, "live_coarse_labels.npy"), "<i1",
                           "(" + std::to_string(labs.size()) + ",)",
                           labs.data(), labs.size() * sizeof(int8_t));
        if (!ok) std::cerr << "[live_seg] 写 live_coarse_labels.npy 失败" << std::endl;
    }

    // sidecar: 投票体素（keys 升序，供 Python 复用 refine_preview）
    if (!out_dir_.empty() && !votes_.empty())
    {
        std::vector<int64_t> keys;
        keys.reserve(votes_.size());
        for (const auto &kv : votes_) keys.push_back(kv.first);
        std::sort(keys.begin(), keys.end());
        std::vector<int32_t> counts(keys.size() * 5, 0);
        for (size_t i = 0; i < keys.size(); ++i)
        {
            const auto &v = votes_.at(keys[i]);
            for (size_t j = 0; j < 5; ++j) counts[i * 5 + j] = v[j];
        }
        bool ok1 = writeNpy(pathJoin(out_dir_, "live_vote_keys.npy"), "<i8",
                            "(" + std::to_string(keys.size()) + ",)",
                            keys.data(), keys.size() * sizeof(int64_t));
        bool ok2 = writeNpy(pathJoin(out_dir_, "live_vote_counts.npy"), "<i4",
                            "(" + std::to_string(keys.size()) + ", 5)",
                            counts.data(), counts.size() * sizeof(int32_t));
        if (!ok1 || !ok2) std::cerr << "[live_seg] 写投票 sidecar 失败" << std::endl;
    }

    // 最终预览
    if (!votes_.empty())
    {
        last_preview_ = buildPreviewCloud();
        maybeWritePreview();
    }

    launchPythonRefine(save_path, out_dir_, p_);
}

} // namespace live_seg
