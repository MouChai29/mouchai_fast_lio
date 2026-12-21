// M5 在线桥梁粗分：帧级累积 + 快照/投票（行为对齐 pointcloud_tools/live_stats.py）
// 设计约束：
//  - enable=false 时不创建线程、不分配任何缓冲（由调用方保证不构造本对象）
//  - 帧回调只做 shared_ptr 入队（零拷贝），重计算在独立 tick 线程（每 snapshot_every 帧）
//  - 结束段（finalize）复用已存盘的滤地后点云，写 sidecar 后 fork Python 端做精分/评定
#ifndef FAST_LIO_LIVE_SEG_H
#define FAST_LIO_LIVE_SEG_H

#include <pcl/point_cloud.h>
#include <pcl/point_types.h>

#include <array>
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace live_seg
{

using PointT = pcl::PointXYZINormal;
using Cloud = pcl::PointCloud<PointT>;
using CloudRGB = pcl::PointCloud<pcl::PointXYZRGB>;

struct Params
{
    bool enable = false;
    int snapshot_every = 10;   // 每 N 帧做一次快照+投票（10Hz 输入下即 1Hz）
    double preview_sec = 30.0; // 预览 PCD 落盘间隔
    double vote_voxel = 0.3;
    double voxel = 0.4;        // 首访点去重体素（统计口径）
    double z_bin = 0.1;
    double ground_percentile = 1.0;
    double pier_cell = 2.0;
    double pier_min_span = 5.0;
    int pier_cell_min_pts = 10;
    int pier_min_cluster = 300;
    double pier_group_gap = 10.0;
    double cap_height = 2.7;
    double top_nudge = 0.05;
    double min_girder_band = 1.5;
    double fallback_girder_height = 1.7;
    double floor_ratio = 0.10;
    double min_top_ratio = 0.06;
    double above_margin = 0.5;
    int min_unique_points = 20000;
    double min_height = 3.0;
    double max_range = 1000.0; // 与 live_monitor 的 |xyz| 过滤一致
    std::string out_dir;       // 空则由 finalize 按 save_path 推导
    long long max_points = 8000000;
    long long max_voxels = 2000000;
};

struct Snapshot
{
    std::vector<std::string> warnings;
    bool empty = true;
    bool has_floors = false;
    double girder_bottom = 0.0;
    double deck_floor = 0.0;
    double cap_floor = 0.0;
    bool has_trend = false;
    double a_deck = 0.0, b_deck = 0.0, a_gir = 0.0, b_gir = 0.0;
    long long pier_count = 0;
    std::vector<std::array<double, 2>> pier_centers;
    std::vector<std::array<double, 2>> pier_spans;
    std::vector<double> pier_radii;
    bool has_axis = false;
    std::array<double, 2> axis_origin {{0.0, 0.0}};
    double axis_angle_deg = 0.0;
    long long n_frames = 0;
    long long n_frame_points = 0;
    long long n_input_points = 0; // 计入统计的帧点数和（added>0 的帧）
    long long n_points = 0;       // 首访唯一点
    long long n_voxels = 0;
};

// 发布负载：投票级点云（RGB）+ 统计 JSON
using PublishCb = std::function<void(CloudRGB::Ptr, const std::string &)>;

class LiveSeg
{
public:
    explicit LiveSeg(const Params &p);
    ~LiveSeg();

    void setPublishCallback(PublishCb cb);
    void start();
    void stop();

    // 帧回调：只入队 shared_ptr，无点级计算
    void pushFrame(const Cloud::Ptr &world);

    // 结束段：save_path 为已滤地并写盘的 PCD，cloud 为其内存镜像（点序一致）
    void finalize(const std::string &save_path, const Cloud::Ptr &ground_removed);

    const Params &params() const { return p_; }

private:
    struct ZHist
    {
        int64_t i0 = 0;
        std::vector<int64_t> bins;
        void add(const float *z, size_t n, double bw);
        double edge(size_t i, double bw) const { return static_cast<double>(i0 + static_cast<int64_t>(i)) * bw; }
        size_t size() const { return bins.size(); }
    };

    struct Cell
    {
        int64_t count = 0;
        double zmin = 0.0, zmax = 0.0;
    };

    struct Comp
    {
        double cx = 0.0, cy = 0.0, radius = 0.0, zmin = 0.0, zmax = 0.0;
        int64_t count = 0;
        int64_t cells = 0;
    };

    struct Group
    {
        double cx = 0.0, cy = 0.0, radius = 0.0, zmin = 0.0, zmax = 0.0;
        int64_t count = 0;
        int64_t cells = 0;
    };

    // ---- tick 线程 ----
    void tickLoop();
    void processBatch(std::vector<Cloud::Ptr> &batch);
    bool accumulateFrame(const Cloud &c);
    void voteFrames(const std::vector<Cloud::Ptr> &frames, const Snapshot &sn);
    void publishSnapshot(const Snapshot &sn);
    void maybeWritePreview();

    // ---- 统计口径（对齐 live_stats.LiveStats）----
    Snapshot makeSnapshot() const;
    void coarseLabels(const Cloud &c, const Snapshot &sn, std::vector<int8_t> &out) const;
    void selectOutDir(const std::string &save_path);
    std::string snapshotJson(const Snapshot &sn) const;
    CloudRGB::Ptr buildPreviewCloud() const;
    void voteLabels(const Cloud &c, std::vector<int8_t> &out) const;

    Params p_;

    mutable std::mutex mu_;
    std::condition_variable cv_;
    std::deque<Cloud::Ptr> pending_;
    bool stop_ = false;
    std::thread th_;

    // 仅 tick 线程 / finalize 访问（stop 后无并发）
    ZHist hist_, dhist_;
    int64_t n_frames_ = 0, n_frame_points_ = 0, n_input_points_ = 0, n_points_ = 0, n_map_updates_ = 0;
    std::unordered_set<int64_t> keys_;
    std::map<int64_t, ZHist> xhists_;
    std::unordered_map<int64_t, std::vector<float>> cols_;
    double frame_zmin_ = 0.0, frame_zmax_ = 0.0;
    bool has_frame_z_ = false;
    bool capped_points_ = false, capped_voxels_ = false;

    // 投票器
    std::unordered_map<int64_t, std::array<int32_t, 5>> votes_;
    int64_t vote_n_frames_ = 0, vote_n_points_ = 0, blocked_ticks_ = 0, degraded_ticks_ = 0;

    // 最近一次快照（供发布/结束段）
    Snapshot last_snap_;
    std::string out_dir_;
    CloudRGB::Ptr last_preview_;
    std::string last_stats_json_;
    double last_preview_t_ = 0.0; // steady_clock seconds
    double last_publish_t_ = 0.0;
    double t_start_ = -1.0;       // 首次 start() 的 steady_clock 秒

    PublishCb pub_cb_;
    std::atomic<bool> finalized_ {false};
    long long tick_count_ = 0;
};

} // namespace live_seg

#endif // FAST_LIO_LIVE_SEG_H
