// This is an advanced implementation of the algorithm described in the
// following paper:
//   J. Zhang and S. Singh. LOAM: Lidar Odometry and Mapping in Real-time.
//     Robotics: Science and Systems Conference (RSS). Berkeley, CA, July 2014.

// Modifier: Livox               dev@livoxtech.com

// Copyright 2013, Ji Zhang, Carnegie Mellon University
// Further contributions copyright (c) 2016, Southwest Research Institute
// All rights reserved.
//
// Redistribution and use in source and binary forms, with or without
// modification, are permitted provided that the following conditions are met:
//
// 1. Redistributions of source code must retain the above copyright notice,
//    this list of conditions and the following disclaimer.
// 2. Redistributions in binary form must reproduce the above copyright notice,
//    this list of conditions and the following disclaimer in the documentation
//    and/or other materials provided with the distribution.
// 3. Neither the name of the copyright holder nor the names of its
//    contributors may be used to endorse or promote products derived from this
//    software without specific prior written permission.
//
// THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
// AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
// IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
// ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE
// LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR
// CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF
// SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS
// INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN
// CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE)
// ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
// POSSIBILITY OF SUCH DAMAGE.
#include <omp.h>
#include <array>
#include <mutex>
#include <math.h>
#include <thread>
#include <fstream>
#include <csignal>
#include <chrono>
#include <unistd.h>
#include <dirent.h>
#include <fcntl.h>
#include <sys/file.h>
#include <sys/stat.h>
#include <algorithm>
#include <random>
#include <sstream>
#include <iomanip>
#include <atomic>
#include <Python.h>
#include <so3_math.h>
#include <rclcpp/rclcpp.hpp>
#include <Eigen/Core>
#include "IMU_Processing.hpp"
#include <nav_msgs/msg/odometry.hpp>
#include <nav_msgs/msg/path.hpp>
#include <visualization_msgs/msg/marker.hpp>
#include <pcl_conversions/pcl_conversions.h>
#include <pcl/point_cloud.h>
#include <pcl/point_types.h>
#include <pcl/filters/voxel_grid.h>
#include <pcl/io/pcd_io.h>
#include <sensor_msgs/msg/point_cloud2.hpp>
#include <sensor_msgs/msg/imu.hpp>
#include <std_srvs/srv/trigger.hpp>
#include <tf2_ros/transform_broadcaster.h>
#include <geometry_msgs/msg/transform_stamped.hpp>
#include <geometry_msgs/msg/vector3.hpp>
#include <livox_ros_driver2/msg/custom_msg.hpp>
#include "preprocess.h"
#include <ikd-Tree/ikd_Tree.h>
#include <std_msgs/msg/string.hpp>
#include <std_msgs/msg/bool.hpp>
#include "live_seg.h"

// Python 点云工具目录（CMake 注入）：<包目录>/../pointcloud_tools
#ifndef POINTCLOUD_TOOLS_DIR
#define POINTCLOUD_TOOLS_DIR ""
#endif

#define INIT_TIME           (0.1)
#define LASER_POINT_COV     (0.001)
#define MAXN                (720000)
#define PUBFRAME_PERIOD     (20)

/*** Time Log Variables ***/
double kdtree_incremental_time = 0.0, kdtree_search_time = 0.0, kdtree_delete_time = 0.0;
double T1[MAXN], s_plot[MAXN], s_plot2[MAXN], s_plot3[MAXN], s_plot4[MAXN], s_plot5[MAXN], s_plot6[MAXN], s_plot7[MAXN], s_plot8[MAXN], s_plot9[MAXN], s_plot10[MAXN], s_plot11[MAXN];
double match_time = 0, solve_time = 0, solve_const_H_time = 0;
int    kdtree_size_st = 0, kdtree_size_end = 0, add_point_size = 0, kdtree_delete_counter = 0;
bool   runtime_pos_log = false, pcd_save_en = false, time_sync_en = false, extrinsic_est_en = true, path_en = true;
/**************************/

float res_last[100000] = {0.0};
float DET_RANGE = 300.0f;
const float MOV_THRESHOLD = 1.5f;
double time_diff_lidar_to_imu = 0.0;

/*** 稳定性守卫（断流 / IMU 空洞 / 零偏失控 / 配准异常） ********************
 * 集中判定“当前帧位姿是否可信、是否允许写入地图与累积存盘”。
 * 历史教训：这些判定原先散落为 timer_callback 内的 static 变量，且断流恢复
 * 保护固定 0.6 s，远短于断流后零偏限幅的实际持续时长（约 3 s），恢复期的
 * 错误位姿点云被写入 ikd-Tree 与 pcl_wait_pub，形成重影后无法回退。
 * 本结构统一以下规则（不改 FAST_LIO 前端/后端数学）：
 *   1) 保护窗按断流 / IMU 空洞时长自适应，并随零偏限幅事件延长；
 *   2) 大修正“接受状态、暂缓插图”（硬拒绝会让滤波器卡在错误预测上）；
 *   3) 相邻帧姿态变化率与 IMU 实测角速度严重不符（估计器振荡）时暂缓插图；
 *   4) 暂缓期间不插图、不累积存盘、不喂给 live_seg，保证地图来源干净。
 ************************************************************************/
struct StabilityGuard
{
    // ---- 阈值（物理量纲与历史实现一致）----
    static constexpr double BA_LIMIT        = 0.3;   // 加速度计零偏限幅 m/s^2
    static constexpr double BG_LIMIT        = 0.02;  // 陀螺零偏限幅 rad/s
    static constexpr double BA_JUMP_LIMIT   = 0.5;   // 单帧零偏突变量上限 m/s^2
    static constexpr double BG_JUMP_LIMIT   = 0.1;   // 单帧零偏突变量上限 rad/s
    static constexpr double IMU_HOLE_SEC    = 0.3;   // IMU 样本空洞判定阈值 s
    static constexpr double GAP_WARN_SEC    = 0.4;   // 断流告警阈值 s
    static constexpr double GAP_GUARD_MIN   = 0.6;   // 禁插图保护最短时长 s
    static constexpr double GAP_GUARD_MAX   = 4.0;   // 禁插图保护最长时长 s
    static constexpr double GAP_GUARD_FACTOR = 2.0;  // 保护时长 ≈ 断流时长 × 该系数
    static constexpr double LARGE_HOLD_SEC  = 0.3;   // 大修正后追加禁插图时长 s
    static constexpr double CLAMP_HOLD_SEC  = 1.0;   // 零偏限幅后追加禁插图时长 s
    static constexpr double REJECT_POS_LIMIT = 2.0;  // 修正量硬拒绝阈值 m
    static constexpr double REJECT_ROT_LIMIT = 0.35; // 修正量硬拒绝阈值 rad
    static constexpr double LARGE_POS_LIMIT = 0.5;   // “大修正”判定阈值 m
    static constexpr double LARGE_ROT_LIMIT = 0.17;  // “大修正”判定阈值 rad
    static constexpr int    MIN_EFFECT_NUM  = 30;    // 有效匹配点最低数量（低于此值回滚 ICP）
    static constexpr int    MAP_MIN_EFFECT_NUM = 60; // 写图所需最低有效匹配点（低于此值仍可跟踪但不写图）
    static constexpr double DEGENERATE_RATIO_MIN = 0.02; // 平移法向约束最小/最大特征值比阈值（退化判定）
    static constexpr double SEVERE_DEGENERATE_RATIO = 0.01; // 严重退化日志标记阈值（退化不再整体回滚）
    static constexpr double ATT_WINDOW_SEC = 2.0;      // 慢速姿态振荡检测窗 s
    static constexpr double ATT_SLOW_MIN_ROT = 0.18;   // 窗内估计器累计转角下限 rad
    static constexpr double ATT_SLOW_GYRO_TOL = 0.12;  // 窗内陀螺累计转角容差 rad
    static constexpr double BIAS_FAULT_SEC = 3.0;      // 连续零偏限幅故障确认时间 s

    struct AttitudeTravel
    {
        double stamp;
        double estimated;
        double gyro;
    };
    std::deque<AttitudeTravel> attitude_travel;
    double attitude_estimated_total = 0.0;
    double attitude_gyro_total = 0.0;
    double bias_clamp_since = -1.0;
    bool estimator_fault = false;
    bool estimator_fault_recoverable = false;
    bool recovery_fault_pending = false;  // 可恢复故障待连续健康确认后解除
    int  recovery_healthy_frames = 0;
    static constexpr int RECOVERY_CONFIRM_FRAMES = 10;  // ≈1s @10Hz
    std::string estimator_fault_reason;

    void resetAttitudeTravel()
    {
        attitude_travel.clear();
        attitude_estimated_total = 0.0;
        attitude_gyro_total = 0.0;
    }

    void latchEstimatorFault(const char *reason, bool recoverable = false)
    {
        // 可恢复故障期间若又出现持续零偏饱和，必须升级为永久锁存。
        if (estimator_fault && (!estimator_fault_recoverable || recoverable))
            return;
        estimator_fault = true;
        estimator_fault_recoverable = recoverable;
        recovery_fault_pending = false;
        recovery_healthy_frames = 0;
        estimator_fault_reason = reason;
        printf("[stability] ESTIMATOR_FAULT: %s; %s\n", reason,
               recoverable ? "map writes held; trusted GPS-prior recovery required" :
                             "map writes and GPS-prior recovery latched off, restart required");
    }

    // 每帧数据流检测结果
    struct ScanCheck
    {
        double gap = 0.0;        // 与上一帧扫描的间隔 s
        double imu_hole = 0.0;   // 帧内相邻 IMU 样本最大间隔 s
        double guard_sec = 0.0;  // 本帧新增的禁插图时长 s
        double gyro_rate = 0.0;  // 帧内 IMU 平均角速度模长 rad/s
    };

    // ICP 更新判定结果
    struct Verdict
    {
        enum Level { OK, LARGE, REJECT };
        Level level = OK;
        double dpos = 0.0, drot = 0.0, dba = 0.0, dbg = 0.0;
        bool degenerate = false;
        double degeneracy_ratio = 1.0;
        double mean_residual = 0.0;
    };

    double last_lidar_beg = -1.0;
    double hold_until = -1.0;       // 该时刻之前禁止插图/累积存盘
    int gap_count = 0, hole_count = 0, reject_count = 0,
        large_count = 0, clamp_count = 0, hold_count = 0, attitude_hold_count = 0,
        degenerate_count = 0;
    M3D last_rot = M3D::Identity();
    bool has_last_rot = false;

    // 保护时长 = 断流/空洞时长 × 系数，限幅在 [MIN, MAX]
    static double guardSpan(double disruptive_sec)
    {
        return std::min(GAP_GUARD_MAX,
                        std::max(GAP_GUARD_MIN, disruptive_sec * GAP_GUARD_FACTOR));
    }

    // 每帧入口：断流与帧内 IMU 空洞检测，必要时延长保护窗
    ScanCheck onScan(double lidar_beg, const deque<sensor_msgs::msg::Imu::ConstSharedPtr> &imu)
    {
        ScanCheck c;
        if (last_lidar_beg > 0.0)
            c.gap = lidar_beg - last_lidar_beg;
        last_lidar_beg = lidar_beg;

        if (c.gap > GAP_WARN_SEC)
        {
            gap_count++;
            c.guard_sec = guardSpan(c.gap);
        }

        double sum_w = 0.0;
        int n_w = 0;
        for (size_t i = 0; i < imu.size(); i++)
        {
            const auto &w = imu[i]->angular_velocity;
            sum_w += std::sqrt(w.x * w.x + w.y * w.y + w.z * w.z);
            n_w++;
            if (i > 0)
            {
                double dt = rclcpp::Time(imu[i]->header.stamp).seconds() -
                            rclcpp::Time(imu[i - 1]->header.stamp).seconds();
                if (dt > c.imu_hole)
                    c.imu_hole = dt;
            }
        }
        if (n_w > 0)
            c.gyro_rate = sum_w / n_w;

        if (c.imu_hole > IMU_HOLE_SEC)
        {
            hole_count++;
            c.guard_sec = std::max(c.guard_sec, guardSpan(c.imu_hole));
        }

        if (c.guard_sec > 0.0)
        {
            hold_until = std::max(hold_until, lidar_beg + c.guard_sec);
            // 断流或 IMU 空洞前后的姿态不进入同一个慢振荡窗口
            resetAttitudeTravel();
        }
        return c;
    }

    // ICP 更新判定：NaN/零有效点/超限修正 → REJECT（回滚）；大修正/几何退化 → 暂缓插图
    Verdict evaluate(double lidar_beg, const state_ikfom &pred, const state_ikfom &cur, int eff_num,
                     bool degenerate = false, double degeneracy_ratio = 1.0, double mean_residual = 0.0)
    {
        Verdict v;
        v.dpos = (cur.pos - pred.pos).norm();
        M3D dR = pred.rot.toRotationMatrix().transpose() * cur.rot.toRotationMatrix();
        v.drot = Log(dR).norm();
        v.dba = (cur.ba - pred.ba).norm();
        v.dbg = (cur.bg - pred.bg).norm();
        v.degenerate = degenerate;
        v.degeneracy_ratio = degeneracy_ratio;
        v.mean_residual = mean_residual;

        // 注意：几何退化（即使严重退化）不再整体 REJECT 回滚。
        // 实测（2026-12-17 桥梁侧面悬停）整体回滚会丢弃可观测方向的约束，滤波器退化为纯 IMU
        // 积分，每帧 1~30cm 的修正被持续丢弃 → 累计漂移 → 有效匹配点 eff 衰减到 0 → SLAM LOST。
        // 退化时改为：保留 ESKF 更新（不可观方向由先验协方差自然约束，可观方向继续修正），
        // 仅通过 hold_until 暂缓写图，避免重影。
        bool bad = !cur.pos.allFinite() || !cur.vel.allFinite() ||
              eff_num < MIN_EFFECT_NUM ||
              v.dpos > REJECT_POS_LIMIT || v.drot > REJECT_ROT_LIMIT ||
              v.dba > BA_JUMP_LIMIT || v.dbg > BG_JUMP_LIMIT;
        if (bad)
        {
            v.level = Verdict::REJECT;
            reject_count++;
            if (degenerate)
                degenerate_count++;
            hold_until = std::max(hold_until, lidar_beg + LARGE_HOLD_SEC);
            return v;
        }
        if (degenerate)
        {
            // 退化方向位姿不可观，接受滤波器结果但暂缓写图以避免重影
            degenerate_count++;
            hold_until = std::max(hold_until, lidar_beg + LARGE_HOLD_SEC);
        }
        if (v.dpos > LARGE_POS_LIMIT || v.drot > LARGE_ROT_LIMIT)
        {
            v.level = Verdict::LARGE;
            large_count++;
            hold_until = std::max(hold_until, lidar_beg + LARGE_HOLD_SEC);
        }
        return v;
    }

    // 零偏限幅意味着状态被人工改写，随后一段时间位姿不可信，延长保护窗
    void onBiasClamp(double lidar_beg)
    {
        clamp_count++;
        hold_until = std::max(hold_until, lidar_beg + CLAMP_HOLD_SEC);
        if (bias_clamp_since < 0.0)
            bias_clamp_since = lidar_beg;
        else if (lidar_beg - bias_clamp_since >= BIAS_FAULT_SEC)
            latchEstimatorFault("continuous IMU bias clamping");
    }

    void onBiasStable()
    {
        bias_clamp_since = -1.0;
    }

    // 除单帧快跳外，累计比较估计器与陀螺仪的转角行程；慢速来回摆动同样会污染地图
    bool attitudeInconsistent(double lidar_beg, const M3D &rot_now, double scan_gap, double gyro_rate)
    {
        if (estimator_fault)
        {
            last_rot = rot_now;
            has_last_rot = true;
            return false;
        }

        bool inconsistent = false;
        if (has_last_rot && scan_gap > 1e-3)
        {
            M3D dR_frame = last_rot.transpose() * rot_now;
            const double drot = Log(dR_frame).norm();
            const double rot_rate = drot / scan_gap;
            if (rot_rate > 0.6 && rot_rate > gyro_rate * 2.0 + 0.5)
            {
                inconsistent = true;
                attitude_hold_count++;
                hold_until = std::max(hold_until, lidar_beg + LARGE_HOLD_SEC);
            }
            else if (scan_gap <= GAP_WARN_SEC)
            {
                attitude_estimated_total += drot;
                attitude_gyro_total += gyro_rate * scan_gap;
                attitude_travel.push_back({lidar_beg, drot, gyro_rate * scan_gap});
                // 保留窗口起点左侧的一个样本，避免任意帧率下窗口永远略小于 2 秒
                while (attitude_travel.size() > 1 &&
                       lidar_beg - attitude_travel[1].stamp >= ATT_WINDOW_SEC)
                {
                    attitude_estimated_total -= attitude_travel.front().estimated;
                    attitude_gyro_total -= attitude_travel.front().gyro;
                    attitude_travel.pop_front();
                }
                const double window = lidar_beg - attitude_travel.front().stamp;
                const double estimated = attitude_estimated_total - attitude_travel.front().estimated;
                const double gyro = attitude_gyro_total - attitude_travel.front().gyro;
                if (window >= ATT_WINDOW_SEC && estimated >= ATT_SLOW_MIN_ROT &&
                    estimated > gyro + ATT_SLOW_GYRO_TOL)
                {
                    inconsistent = true;
                    attitude_hold_count++;
                    hold_until = std::max(hold_until, lidar_beg + LARGE_HOLD_SEC);
                    latchEstimatorFault("slow attitude/gyro divergence", true);
                }
            }
            else
            {
                resetAttitudeTravel();
            }
        }
        last_rot = rot_now;
        has_last_rot = true;
        return inconsistent;
    }

    bool holding(double lidar_beg) const { return estimator_fault || lidar_beg < hold_until; }
    bool recoveryBlocked() const { return estimator_fault && !estimator_fault_recoverable; }

    void clearRecoverableFault()
    {
        if (!estimator_fault || !estimator_fault_recoverable)
            return;
        estimator_fault = false;
        estimator_fault_recoverable = false;
        recovery_fault_pending = false;
        recovery_healthy_frames = 0;
        estimator_fault_reason.clear();
        resetAttitudeTravel();
        has_last_rot = false;
    }

    // 可恢复故障仅在恢复先验应用后、连续健康配准确认才解除；
    // 期间 holding() 保持为 true，禁止地图写入。
    void noteRecoveryHealth(bool healthy, bool recovery_applied)
    {
        if (!estimator_fault || !estimator_fault_recoverable)
            return;
        if (recovery_applied)
        {
            recovery_fault_pending = true;
            recovery_healthy_frames = 0;
            return;
        }
        if (!recovery_fault_pending)
            return;
        if (healthy)
        {
            if (++recovery_healthy_frames >= RECOVERY_CONFIRM_FRAMES)
                clearRecoverableFault();
        }
        else
        {
            recovery_healthy_frames = 0;
        }
    }
};

StabilityGuard stability_guard;

// 时间一致性监控：记录雷达/IMU 时间戳回跳与跨源时间偏移
struct ClockMonitor
{
    double last_lidar_stamp = -1.0;
    double last_imu_stamp = -1.0;
    double last_lidar_imu_offset = 0.0;
    int lidar_jumps = 0;
    int imu_jumps = 0;

    void onLidar(double t)
    {
        if (last_lidar_stamp > 0.0 && t < last_lidar_stamp - 1e-3)
            lidar_jumps++;
        last_lidar_stamp = t;
        if (last_imu_stamp > 0.0)
            last_lidar_imu_offset = t - last_imu_stamp;
    }
    void onImu(double t)
    {
        if (last_imu_stamp > 0.0 && t < last_imu_stamp - 1e-3)
            imu_jumps++;
        last_imu_stamp = t;
    }
};
ClockMonitor clock_monitor;

// 最近一帧 ICP 的几何退化统计（h_share_model 内累积）
double g_t_hessian_eig_min = 1.0, g_t_hessian_eig_max = 1.0;
double g_degeneracy_ratio = 1.0;
bool   g_frame_degenerate = false;
double g_frame_mean_residual = 0.0;
int    g_frame_eff_num = 0;

// 地图重影/叠层在线指标：按当前帧配准点云的世界系 z 直方图，统计落在初始
// 地图空白高度层（baseline bin 质量 < NOVEL_EPS）的占比 novel_frac，并跟踪
// 高度上界相对基线的漂移 zmax_drift。算法与 slam_status_monitor 保持一致。
struct MapNoveltyTracker
{
    static constexpr int    NBINS = 200;
    static constexpr double Z_MIN = -20.0;
    static constexpr double Z_MAX = 80.0;
    static constexpr double BIN_W = 0.5;
    static constexpr double NOVEL_EPS = 0.005;
    static constexpr double Z_SPAN_MIN = 2.0;
    static constexpr int    BASELINE_FRAMES = 8;
    static constexpr int    SAMPLE_MAX = 12000;

    std::array<double, NBINS> baseline{};
    std::array<double, NBINS> pending{};
    int    pending_frames = 0;
    bool   calibrated = false;
    double baseline_zmax = 0.0;
    double novel_frac = -1.0;
    double zmax_cur = 0.0;
    double zmax_drift = 0.0;
    double zmin_cur = 0.0;

    void reset()
    {
        baseline.fill(0.0);
        pending.fill(0.0);
        pending_frames = 0;
        calibrated = false;
        baseline_zmax = 0.0;
        novel_frac = -1.0;
        zmax_cur = 0.0;
        zmax_drift = 0.0;
        zmin_cur = 0.0;
    }

    void observe(const PointCloudXYZI::Ptr &body, const state_ikfom &s)
    {
        if (!body || body->points.empty())
            return;
        std::array<double, NBINS> hist{};
        const int total = static_cast<int>(body->points.size());
        const int stride = std::max(1, total / SAMPLE_MAX);
        int sampled = 0;
        double zmax = -1e9, zmin = 1e9;
        for (int i = 0; i < total; i += stride)
        {
            const PointType &pi = body->points[i];
            if (!std::isfinite(pi.x) || !std::isfinite(pi.y) || !std::isfinite(pi.z))
                continue;
            if (pi.x == 0.0f && pi.y == 0.0f && pi.z == 0.0f)
                continue;
            const V3D p_body(pi.x, pi.y, pi.z);
            const V3D p_global(s.rot * (s.offset_R_L_I * p_body + s.offset_T_L_I) + s.pos);
            const double z = p_global(2);
            if (!std::isfinite(z))
                continue;
            zmax = std::max(zmax, z);
            zmin = std::min(zmin, z);
            if (z >= Z_MIN && z < Z_MAX)
            {
                const int idx = static_cast<int>((z - Z_MIN) / BIN_W);
                if (idx >= 0 && idx < NBINS)
                    hist[idx] += 1.0;
            }
            ++sampled;
        }
        if (sampled < 10 || zmax < zmin)
            return;
        for (int b = 0; b < NBINS; ++b)
            hist[b] /= static_cast<double>(sampled);
        zmax_cur = zmax;
        zmin_cur = zmin;
        if (!calibrated)
        {
            for (int b = 0; b < NBINS; ++b)
                pending[b] += hist[b];
            ++pending_frames;
            if (pending_frames >= BASELINE_FRAMES)
            {
                for (int b = 0; b < NBINS; ++b)
                    baseline[b] = pending[b] / pending_frames;
                baseline_zmax = zmax;
                calibrated = true;
                novel_frac = 0.0;
                zmax_drift = 0.0;
            }
            else
            {
                novel_frac = -1.0;
            }
            return;
        }
        double novel = 0.0;
        for (int b = 0; b < NBINS; ++b)
        {
            if (baseline[b] < NOVEL_EPS)
                novel += hist[b];
        }
        novel_frac = novel;
        if (zmax - zmin >= Z_SPAN_MIN)
            zmax_drift = zmax - baseline_zmax;
    }
};
MapNoveltyTracker g_map_novelty;

mutex mtx_buffer;
condition_variable sig_buffer;

string root_dir = ROOT_DIR;
string map_file_path, lid_topic, imu_topic;

double res_mean_last = 0.05, total_residual = 0.0;
double last_timestamp_lidar = 0, last_timestamp_imu = -1.0;
double gyr_cov = 0.1, acc_cov = 0.1, b_gyr_cov = 0.0001, b_acc_cov = 0.0001;
double filter_size_corner_min = 0, filter_size_surf_min = 0, filter_size_map_min = 0, fov_deg = 0;
double cube_len = 0, HALF_FOV_COS = 0, FOV_DEG = 0, total_distance = 0, lidar_end_time = 0, first_lidar_time = 0.0;
int    effct_feat_num = 0, time_log_counter = 0, scan_count = 0, publish_count = 0;
int    iterCount = 0, feats_down_size = 0, NUM_MAX_ITERATIONS = 0, laserCloudValidNum = 0, pcd_save_interval = -1, pcd_index = 0;
bool   point_selected_surf[100000] = {0};
bool   lidar_pushed, flg_first_scan = true, flg_exit = false, flg_EKF_inited;
bool   scan_pub_en = false, dense_pub_en = false, scan_body_pub_en = false;
bool    is_first_lidar = true;

// M5 在线桥梁粗分：enable=false 时始终为空指针（节点析构后仍由 main 持有，
// 故用全局对象；所有调用点仅一次判空，关闭时零旁路开销）
std::unique_ptr<live_seg::LiveSeg> g_live_seg;

vector<vector<int>>  pointSearchInd_surf; 
vector<BoxPointType> cub_needrm;
vector<PointVector>  Nearest_Points; 
vector<double>       extrinT(3, 0.0);
vector<double>       extrinR(9, 0.0);
deque<double>                     time_buffer;
deque<PointCloudXYZI::Ptr>        lidar_buffer;
deque<sensor_msgs::msg::Imu::ConstSharedPtr> imu_buffer;

PointCloudXYZI::Ptr featsFromMap(new PointCloudXYZI());
PointCloudXYZI::Ptr feats_undistort(new PointCloudXYZI());
PointCloudXYZI::Ptr feats_down_body(new PointCloudXYZI());
PointCloudXYZI::Ptr feats_down_world(new PointCloudXYZI());
PointCloudXYZI::Ptr normvec(new PointCloudXYZI(100000, 1));
PointCloudXYZI::Ptr laserCloudOri(new PointCloudXYZI(100000, 1));
PointCloudXYZI::Ptr corr_normvect(new PointCloudXYZI(100000, 1));
PointCloudXYZI::Ptr _featsArray;

pcl::VoxelGrid<PointType> downSizeFilterSurf;
pcl::VoxelGrid<PointType> downSizeFilterMap;

KD_TREE<PointType> ikdtree;

V3F XAxisPoint_body(LIDAR_SP_LEN, 0.0, 0.0);
V3F XAxisPoint_world(LIDAR_SP_LEN, 0.0, 0.0);
V3D euler_cur;
V3D position_last(Zero3d);
V3D Lidar_T_wrt_IMU(Zero3d);
M3D Lidar_R_wrt_IMU(Eye3d);

/*** EKF inputs and output ***/
MeasureGroup Measures;
esekfom::esekf<state_ikfom, 12, input_ikfom> kf;
state_ikfom state_point;
vect3 pos_lid;

nav_msgs::msg::Path path;
nav_msgs::msg::Odometry odomAftMapped;
geometry_msgs::msg::Quaternion geoQuat;
geometry_msgs::msg::PoseStamped msg_body_pose;

shared_ptr<Preprocess> p_pre(new Preprocess());
shared_ptr<ImuProcess> p_imu(new ImuProcess());

void SigHandle(int sig)
{
    flg_exit = true;
    std::cout << "catch sig %d" << sig << std::endl;
    sig_buffer.notify_all();
    rclcpp::shutdown();
}

inline void dump_lio_state_to_log(FILE *fp)  
{
    V3D rot_ang(Log(state_point.rot.toRotationMatrix()));
    fprintf(fp, "%lf ", Measures.lidar_beg_time - first_lidar_time);
    fprintf(fp, "%lf %lf %lf ", rot_ang(0), rot_ang(1), rot_ang(2));                   // Angle
    fprintf(fp, "%lf %lf %lf ", state_point.pos(0), state_point.pos(1), state_point.pos(2)); // Pos  
    fprintf(fp, "%lf %lf %lf ", 0.0, 0.0, 0.0);                                        // omega  
    fprintf(fp, "%lf %lf %lf ", state_point.vel(0), state_point.vel(1), state_point.vel(2)); // Vel  
    fprintf(fp, "%lf %lf %lf ", 0.0, 0.0, 0.0);                                        // Acc  
    fprintf(fp, "%lf %lf %lf ", state_point.bg(0), state_point.bg(1), state_point.bg(2));    // Bias_g  
    fprintf(fp, "%lf %lf %lf ", state_point.ba(0), state_point.ba(1), state_point.ba(2));    // Bias_a  
    fprintf(fp, "%lf %lf %lf ", state_point.grav[0], state_point.grav[1], state_point.grav[2]); // Bias_a  
    fprintf(fp, "\r\n");  
    fflush(fp);
}

void pointBodyToWorld_ikfom(PointType const * const pi, PointType * const po, state_ikfom &s)
{
    V3D p_body(pi->x, pi->y, pi->z);
    V3D p_global(s.rot * (s.offset_R_L_I*p_body + s.offset_T_L_I) + s.pos);

    po->x = p_global(0);
    po->y = p_global(1);
    po->z = p_global(2);
    po->intensity = pi->intensity;
}


void pointBodyToWorld(PointType const * const pi, PointType * const po)
{
    V3D p_body(pi->x, pi->y, pi->z);
    V3D p_global(state_point.rot * (state_point.offset_R_L_I*p_body + state_point.offset_T_L_I) + state_point.pos);

    po->x = p_global(0);
    po->y = p_global(1);
    po->z = p_global(2);
    po->intensity = pi->intensity;
}

template<typename T>
void pointBodyToWorld(const Matrix<T, 3, 1> &pi, Matrix<T, 3, 1> &po)
{
    V3D p_body(pi[0], pi[1], pi[2]);
    V3D p_global(state_point.rot * (state_point.offset_R_L_I*p_body + state_point.offset_T_L_I) + state_point.pos);

    po[0] = p_global(0);
    po[1] = p_global(1);
    po[2] = p_global(2);
}

void RGBpointBodyToWorld(PointType const * const pi, PointType * const po)
{
    V3D p_body(pi->x, pi->y, pi->z);
    V3D p_global(state_point.rot * (state_point.offset_R_L_I*p_body + state_point.offset_T_L_I) + state_point.pos);

    po->x = p_global(0);
    po->y = p_global(1);
    po->z = p_global(2);
    po->intensity = pi->intensity;
}

void RGBpointBodyLidarToIMU(PointType const * const pi, PointType * const po)
{
    V3D p_body_lidar(pi->x, pi->y, pi->z);
    V3D p_body_imu(state_point.offset_R_L_I*p_body_lidar + state_point.offset_T_L_I);

    po->x = p_body_imu(0);
    po->y = p_body_imu(1);
    po->z = p_body_imu(2);
    po->intensity = pi->intensity;
}

void points_cache_collect()
{
    PointVector points_history;
    ikdtree.acquire_removed_points(points_history);
    // for (int i = 0; i < points_history.size(); i++) _featsArray->push_back(points_history[i]);
}

BoxPointType LocalMap_Points;
bool Localmap_Initialized = false;
void lasermap_fov_segment()
{
    cub_needrm.clear();
    kdtree_delete_counter = 0;
    kdtree_delete_time = 0.0;    
    pointBodyToWorld(XAxisPoint_body, XAxisPoint_world);
    V3D pos_LiD = pos_lid;
    if (!Localmap_Initialized){
        for (int i = 0; i < 3; i++){
            LocalMap_Points.vertex_min[i] = pos_LiD(i) - cube_len / 2.0;
            LocalMap_Points.vertex_max[i] = pos_LiD(i) + cube_len / 2.0;
        }
        Localmap_Initialized = true;
        return;
    }
    float dist_to_map_edge[3][2];
    bool need_move = false;
    for (int i = 0; i < 3; i++){
        dist_to_map_edge[i][0] = fabs(pos_LiD(i) - LocalMap_Points.vertex_min[i]);
        dist_to_map_edge[i][1] = fabs(pos_LiD(i) - LocalMap_Points.vertex_max[i]);
        if (dist_to_map_edge[i][0] <= MOV_THRESHOLD * DET_RANGE || dist_to_map_edge[i][1] <= MOV_THRESHOLD * DET_RANGE) need_move = true;
    }
    if (!need_move) return;
    BoxPointType New_LocalMap_Points, tmp_boxpoints;
    New_LocalMap_Points = LocalMap_Points;
    float mov_dist = max((cube_len - 2.0 * MOV_THRESHOLD * DET_RANGE) * 0.5 * 0.9, double(DET_RANGE * (MOV_THRESHOLD -1)));
    for (int i = 0; i < 3; i++){
        tmp_boxpoints = LocalMap_Points;
        if (dist_to_map_edge[i][0] <= MOV_THRESHOLD * DET_RANGE){
            New_LocalMap_Points.vertex_max[i] -= mov_dist;
            New_LocalMap_Points.vertex_min[i] -= mov_dist;
            tmp_boxpoints.vertex_min[i] = LocalMap_Points.vertex_max[i] - mov_dist;
            cub_needrm.push_back(tmp_boxpoints);
        } else if (dist_to_map_edge[i][1] <= MOV_THRESHOLD * DET_RANGE){
            New_LocalMap_Points.vertex_max[i] += mov_dist;
            New_LocalMap_Points.vertex_min[i] += mov_dist;
            tmp_boxpoints.vertex_max[i] = LocalMap_Points.vertex_min[i] + mov_dist;
            cub_needrm.push_back(tmp_boxpoints);
        }
    }
    LocalMap_Points = New_LocalMap_Points;

    points_cache_collect();
    double delete_begin = omp_get_wtime();
    if(cub_needrm.size() > 0) kdtree_delete_counter = ikdtree.Delete_Point_Boxes(cub_needrm);
    kdtree_delete_time = omp_get_wtime() - delete_begin;
}

void standard_pcl_cbk(const sensor_msgs::msg::PointCloud2::UniquePtr msg) 
{
    mtx_buffer.lock();
    scan_count ++;
    double cur_time = get_time_sec(msg->header.stamp);
    double preprocess_start_time = omp_get_wtime();
    clock_monitor.onLidar(cur_time);
    if (!is_first_lidar && cur_time < last_timestamp_lidar)
    {
        std::cerr << "lidar loop back, clear buffer" << std::endl;
        lidar_buffer.clear();
    }
    if (is_first_lidar)
    {
        is_first_lidar = false;
    }

    uint64_t invalid_before = p_pre->stats.invalid_frames;
    PointCloudXYZI::Ptr  ptr(new PointCloudXYZI());
    p_pre->process(msg, ptr);
    if (p_pre->stats.invalid_frames != invalid_before)
    {
        static double last_warn = 0.0;
        double now_wall = omp_get_wtime();
        if (now_wall - last_warn > 1.0)
        {
            last_warn = now_wall;
            std::cerr << "[Preprocess] rejected invalid PointCloud2: "
                      << p_pre->stats.last_error << std::endl;
        }
    }
    lidar_buffer.push_back(ptr);
    time_buffer.push_back(cur_time);
    last_timestamp_lidar = cur_time;
    s_plot11[scan_count] = omp_get_wtime() - preprocess_start_time;
    mtx_buffer.unlock();
    sig_buffer.notify_all();
}

double timediff_lidar_wrt_imu = 0.0;
bool   timediff_set_flg = false;
void livox_pcl_cbk(const livox_ros_driver2::msg::CustomMsg::UniquePtr msg) 
{
    mtx_buffer.lock();
    double cur_time = get_time_sec(msg->header.stamp);
    double preprocess_start_time = omp_get_wtime();
    scan_count ++;
    clock_monitor.onLidar(cur_time);
    if (!is_first_lidar && cur_time < last_timestamp_lidar)
    {
        std::cerr << "lidar loop back, clear buffer" << std::endl;
        lidar_buffer.clear();
    }
    if(is_first_lidar)
    {
        is_first_lidar = false;
    }
    last_timestamp_lidar = cur_time;
    
    if (!time_sync_en && abs(last_timestamp_imu - last_timestamp_lidar) > 10.0 && !imu_buffer.empty() && !lidar_buffer.empty() )
    {
        printf("IMU and LiDAR not Synced, IMU time: %lf, lidar header time: %lf \n",last_timestamp_imu, last_timestamp_lidar);
    }

    if (time_sync_en && !timediff_set_flg && abs(last_timestamp_lidar - last_timestamp_imu) > 1 && !imu_buffer.empty())
    {
        timediff_set_flg = true;
        timediff_lidar_wrt_imu = last_timestamp_lidar + 0.1 - last_timestamp_imu;
        printf("Self sync IMU and LiDAR, time diff is %.10lf \n", timediff_lidar_wrt_imu);
    }

    PointCloudXYZI::Ptr  ptr(new PointCloudXYZI());
    p_pre->process(msg, ptr);
    lidar_buffer.push_back(ptr);
    time_buffer.push_back(last_timestamp_lidar);
    
    s_plot11[scan_count] = omp_get_wtime() - preprocess_start_time;
    mtx_buffer.unlock();
    sig_buffer.notify_all();
}

void imu_cbk(const sensor_msgs::msg::Imu::UniquePtr msg_in)
{
    publish_count ++;
    // cout<<"IMU got at: "<<msg_in->header.stamp.toSec()<<endl;
    sensor_msgs::msg::Imu::SharedPtr msg(new sensor_msgs::msg::Imu(*msg_in));
    

    msg->header.stamp = get_ros_time(get_time_sec(msg_in->header.stamp) - time_diff_lidar_to_imu);
    if (abs(timediff_lidar_wrt_imu) > 0.1 && time_sync_en)
    {
        msg->header.stamp = \
        rclcpp::Time(timediff_lidar_wrt_imu + get_time_sec(msg_in->header.stamp));
    }

    double timestamp = get_time_sec(msg->header.stamp);
    clock_monitor.onImu(timestamp);

    mtx_buffer.lock();

    if (timestamp < last_timestamp_imu)
    {
        std::cerr << "lidar loop back, clear buffer" << std::endl;
        imu_buffer.clear();
    }

    last_timestamp_imu = timestamp;

    imu_buffer.push_back(msg);
    mtx_buffer.unlock();
    sig_buffer.notify_all();
}

double lidar_mean_scantime = 0.0;
int    scan_num = 0;
bool sync_packages(MeasureGroup &meas)
{
    if (lidar_buffer.empty() || imu_buffer.empty()) {
        return false;
    }

    /*** push a lidar scan ***/
    if(!lidar_pushed)
    {
        meas.lidar = lidar_buffer.front();
        meas.lidar_beg_time = time_buffer.front();
        if (meas.lidar->points.size() <= 1) // time too little
        {
            lidar_end_time = meas.lidar_beg_time + lidar_mean_scantime;
            static std::chrono::steady_clock::time_point last_few_warn;
            auto now_tp = std::chrono::steady_clock::now();
            if (last_few_warn.time_since_epoch().count() == 0 ||
                now_tp - last_few_warn >= std::chrono::seconds(2))
            {
                last_few_warn = now_tp;
                std::cerr << "Too few input point cloud!\n";
            }
        }
        else if (meas.lidar->points.back().curvature / double(1000) < 0.5 * lidar_mean_scantime)
        {
            lidar_end_time = meas.lidar_beg_time + lidar_mean_scantime;
        }
        else
        {
            scan_num ++;
            lidar_end_time = meas.lidar_beg_time + meas.lidar->points.back().curvature / double(1000);
            lidar_mean_scantime += (meas.lidar->points.back().curvature / double(1000) - lidar_mean_scantime) / scan_num;
        }

        meas.lidar_end_time = lidar_end_time;

        lidar_pushed = true;
    }

    if (last_timestamp_imu < lidar_end_time)
    {
        return false;
    }

    /*** push imu data, and pop from imu buffer ***/
    double imu_time = get_time_sec(imu_buffer.front()->header.stamp);
    meas.imu.clear();
    while ((!imu_buffer.empty()) && (imu_time < lidar_end_time))
    {
        imu_time = get_time_sec(imu_buffer.front()->header.stamp);
        if(imu_time > lidar_end_time) break;
        meas.imu.push_back(imu_buffer.front());
        imu_buffer.pop_front();
    }

    lidar_buffer.pop_front();
    time_buffer.pop_front();
    lidar_pushed = false;
    return true;
}

int process_increments = 0;
void map_incremental()
{
    PointVector PointToAdd;
    PointVector PointNoNeedDownsample;
    PointToAdd.reserve(feats_down_size);
    PointNoNeedDownsample.reserve(feats_down_size);
    for (int i = 0; i < feats_down_size; i++)
    {
        /* transform to world frame */
        pointBodyToWorld(&(feats_down_body->points[i]), &(feats_down_world->points[i]));
        /* decide if need add to map */
        if (!Nearest_Points[i].empty() && flg_EKF_inited)
        {
            const PointVector &points_near = Nearest_Points[i];
            bool need_add = true;
            BoxPointType Box_of_Point;
            PointType downsample_result, mid_point; 
            mid_point.x = floor(feats_down_world->points[i].x/filter_size_map_min)*filter_size_map_min + 0.5 * filter_size_map_min;
            mid_point.y = floor(feats_down_world->points[i].y/filter_size_map_min)*filter_size_map_min + 0.5 * filter_size_map_min;
            mid_point.z = floor(feats_down_world->points[i].z/filter_size_map_min)*filter_size_map_min + 0.5 * filter_size_map_min;
            float dist  = calc_dist(feats_down_world->points[i],mid_point);
            if (fabs(points_near[0].x - mid_point.x) > 0.5 * filter_size_map_min && fabs(points_near[0].y - mid_point.y) > 0.5 * filter_size_map_min && fabs(points_near[0].z - mid_point.z) > 0.5 * filter_size_map_min){
                PointNoNeedDownsample.push_back(feats_down_world->points[i]);
                continue;
            }
            for (int readd_i = 0; readd_i < NUM_MATCH_POINTS; readd_i ++)
            {
                if (points_near.size() < NUM_MATCH_POINTS) break;
                if (calc_dist(points_near[readd_i], mid_point) < dist)
                {
                    need_add = false;
                    break;
                }
            }
            if (need_add) PointToAdd.push_back(feats_down_world->points[i]);
        }
        else
        {
            PointToAdd.push_back(feats_down_world->points[i]);
        }
    }

    double st_time = omp_get_wtime();
    add_point_size = ikdtree.Add_Points(PointToAdd, true);
    ikdtree.Add_Points(PointNoNeedDownsample, false); 
    add_point_size = PointToAdd.size() + PointNoNeedDownsample.size();
    kdtree_incremental_time = omp_get_wtime() - st_time;
}

PointCloudXYZI::Ptr pcl_wait_pub(new PointCloudXYZI());
PointCloudXYZI::Ptr pcl_wait_save(new PointCloudXYZI());
PointCloudXYZI::Ptr pcl_wait_ori(new PointCloudXYZI());   // 未降采样原版累积地图
// 本帧是否已写入地图：pcl_wait_pub/pcl_wait_ori 只累积“已入图”的可信帧，
// 避免保护窗/被拒帧把错误位姿点云带进最终 PCD（1Hz 累积定时器读取该标志）
bool g_frame_trusted = false;
void publish_frame_world(rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr pubLaserCloudFull)
{
    // 故障帧仅用于 RViz 诊断；g_frame_trusted 仍禁止其进入 live_seg/PCD/地图。
    if(scan_pub_en)
    {
        PointCloudXYZI::Ptr laserCloudFullRes(dense_pub_en ? feats_undistort : feats_down_body);
        int size = laserCloudFullRes->points.size();
        PointCloudXYZI::Ptr laserCloudWorld( \
                        new PointCloudXYZI(size, 1));

        for (int i = 0; i < size; i++)
        {
            RGBpointBodyToWorld(&laserCloudFullRes->points[i], \
                                &laserCloudWorld->points[i]);
        }

        sensor_msgs::msg::PointCloud2 laserCloudmsg;
        pcl::toROSMsg(*laserCloudWorld, laserCloudmsg);
        // laserCloudmsg.header.stamp = ros::Time().fromSec(lidar_end_time);
        laserCloudmsg.header.stamp = get_ros_time(lidar_end_time);
        laserCloudmsg.header.frame_id = "camera_init";
        pubLaserCloudFull->publish(laserCloudmsg);
        // M5 在线粗分：仅入队 shared_ptr（零拷贝、无点级计算）；关闭时判空即返回；
        // 只喂已入图的可信帧，避免保护窗内的错误位姿污染构件统计
        if (g_live_seg && g_frame_trusted) g_live_seg->pushFrame(laserCloudWorld);
        publish_count -= PUBFRAME_PERIOD;
    }

    /**************** save map ****************/
    /* 1. make sure you have enough memories
    /* 2. noted that pcd save will influence the real-time performences **/
    /*
    if (pcd_save_en)
    {
        int size = feats_undistort->points.size();
        PointCloudXYZI::Ptr laserCloudWorld( \
                        new PointCloudXYZI(size, 1));

        for (int i = 0; i < size; i++)
        {
            RGBpointBodyToWorld(&feats_undistort->points[i], \
                                &laserCloudWorld->points[i]);
        }
        *pcl_wait_save += *laserCloudWorld;

        static int scan_wait_num = 0;
        scan_wait_num ++;
        if (pcl_wait_save->size() > 0 && pcd_save_interval > 0  && scan_wait_num >= pcd_save_interval)
        {
            pcd_index ++;
            string all_points_dir(string(string(ROOT_DIR) + "PCD/scans_") + to_string(pcd_index) + string(".pcd"));
            pcl::PCDWriter pcd_writer;
            cout << "current scan saved to /PCD/" << all_points_dir << endl;
            pcd_writer.writeBinary(all_points_dir, *pcl_wait_save);
            pcl_wait_save->clear();
            scan_wait_num = 0;
        }
    }
    */
}

void publish_frame_body(rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr pubLaserCloudFull_body)
{
    int size = feats_undistort->points.size();
    PointCloudXYZI::Ptr laserCloudIMUBody(new PointCloudXYZI(size, 1));

    for (int i = 0; i < size; i++)
    {
        RGBpointBodyLidarToIMU(&feats_undistort->points[i], \
                            &laserCloudIMUBody->points[i]);
    }

    sensor_msgs::msg::PointCloud2 laserCloudmsg;
    pcl::toROSMsg(*laserCloudIMUBody, laserCloudmsg);
    laserCloudmsg.header.stamp = get_ros_time(lidar_end_time);
    laserCloudmsg.header.frame_id = "body";
    pubLaserCloudFull_body->publish(laserCloudmsg);
    publish_count -= PUBFRAME_PERIOD;
}

void publish_effect_world(rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr pubLaserCloudEffect)
{
    PointCloudXYZI::Ptr laserCloudWorld( \
                    new PointCloudXYZI(effct_feat_num, 1));
    for (int i = 0; i < effct_feat_num; i++)
    {
        RGBpointBodyToWorld(&laserCloudOri->points[i], \
                            &laserCloudWorld->points[i]);
    }
    sensor_msgs::msg::PointCloud2 laserCloudFullRes3;
    pcl::toROSMsg(*laserCloudWorld, laserCloudFullRes3);
    laserCloudFullRes3.header.stamp = get_ros_time(lidar_end_time);
    laserCloudFullRes3.header.frame_id = "camera_init";
    pubLaserCloudEffect->publish(laserCloudFullRes3);
}

void publish_map(rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr pubLaserCloudMap,
                 bool publish_cloud)
{
    // 累积待保存地图：仅 pcd_save_en 时需要（与是否发布 /Laser_map 解耦，
    // 避免 map_en=false 时丢失 PCD 累积）；只累积已入图的可信帧，
    // 保护窗/被拒/姿态振荡帧不进入存盘地图
    if (pcd_save_en && g_frame_trusted)
    {
        PointCloudXYZI::Ptr laserCloudFullRes(dense_pub_en ? feats_undistort : feats_down_body);
        int size = laserCloudFullRes->points.size();
        PointCloudXYZI::Ptr laserCloudWorld( \
                        new PointCloudXYZI(size, 1));

        for (int i = 0; i < size; i++)
        {
            RGBpointBodyToWorld(&laserCloudFullRes->points[i], \
                                &laserCloudWorld->points[i]);
        }
        *pcl_wait_pub += *laserCloudWorld;

        // 未降采样原版地图累积：与降采样版同帧，保留原始分辨率（不受 dense_publish 影响，
        // 保证任何配置下都能保存 model_MMDD_ori_N 原版模型）
        int size_ori = feats_undistort->points.size();
        PointCloudXYZI::Ptr laserCloudWorldOri(new PointCloudXYZI(size_ori, 1));
        for (int i = 0; i < size_ori; i++)
        {
            RGBpointBodyToWorld(&feats_undistort->points[i], \
                                &laserCloudWorldOri->points[i]);
        }
        *pcl_wait_ori += *laserCloudWorldOri;
    }

    // 全图发布是单线程 executor 上的重负载操作（随地图增长而变慢），可按需关闭
    if (!publish_cloud)
        return;

    sensor_msgs::msg::PointCloud2 laserCloudmsg;
    pcl::toROSMsg(*pcl_wait_pub, laserCloudmsg);
    // laserCloudmsg.header.stamp = ros::Time().fromSec(lidar_end_time);
    laserCloudmsg.header.stamp = get_ros_time(lidar_end_time);
    laserCloudmsg.header.frame_id = "camera_init";
    pubLaserCloudMap->publish(laserCloudmsg);

    // sensor_msgs::msg::PointCloud2 laserCloudMap;
    // pcl::toROSMsg(*featsFromMap, laserCloudMap);
    // laserCloudMap.header.stamp = get_ros_time(lidar_end_time);
    // laserCloudMap.header.frame_id = "camera_init";
    // pubLaserCloudMap->publish(laserCloudMap);
}

// 前向声明（定义在文件末尾 main 之前）
PointCloudXYZI::Ptr ground_removal(PointCloudXYZI::Ptr cloud,
                                   float dist_threshold = 0.15f,
                                   float z_offset = 0.5f,
                                   int n_iter = 100,
                                   float low_ratio = 0.2f);
void next_model_paths(const string &dir, string &save_path, string &ori_path);

void save_to_pcd()
{
    pcl::PCDWriter pcd_writer;

    if (!pcl_wait_pub || pcl_wait_pub->empty())
    {
        cout << "[save] no accumulated points yet, skip map save" << endl;
        return;
    }

    string save_dir = "./";
    size_t slash = map_file_path.rfind('/');
    if (slash != string::npos)
        save_dir = map_file_path.substr(0, slash);

    // 降采样版与原版共用同一序号（配对命名 model_MMDD_N + model_MMDD_ori_N）
    string save_path, ori_path;
    next_model_paths(save_dir, save_path, ori_path);

    // 降采样版：地面滤除后保存
    PointCloudXYZI::Ptr save_cloud = ground_removal(pcl_wait_pub);
    cout << "Map saved to " << save_path << " (" << save_cloud->size() << " points, ground removed)" << endl;
    pcd_writer.writeBinary(save_path, *save_cloud);

    // 原版：原样保存
    if (pcl_wait_ori->points.size() > 0)
    {
        pcd_writer.writeBinary(ori_path, *pcl_wait_ori);
        cout << "Original map saved to " << ori_path << " (" << pcl_wait_ori->size() << " points)" << endl;
    }
}

template<typename T>
void set_posestamp(T & out)
{
    out.pose.position.x = state_point.pos(0);
    out.pose.position.y = state_point.pos(1);
    out.pose.position.z = state_point.pos(2);
    out.pose.orientation.x = geoQuat.x;
    out.pose.orientation.y = geoQuat.y;
    out.pose.orientation.z = geoQuat.z;
    out.pose.orientation.w = geoQuat.w;
    
}

void publish_odometry(const rclcpp::Publisher<nav_msgs::msg::Odometry>::SharedPtr pubOdomAftMapped, std::unique_ptr<tf2_ros::TransformBroadcaster> & tf_br)
{
    // 原始故障位姿只供 RViz/监控诊断；/slam/quality 保持无效，PX4 仍只使用融合输出。
    odomAftMapped.header.frame_id = "camera_init";
    odomAftMapped.child_frame_id = "body";
    odomAftMapped.header.stamp = get_ros_time(lidar_end_time);
    set_posestamp(odomAftMapped.pose);
    pubOdomAftMapped->publish(odomAftMapped);
    auto P = kf.get_P();
    for (int i = 0; i < 6; i ++)
    {
        int k = i < 3 ? i + 3 : i - 3;
        odomAftMapped.pose.covariance[i*6 + 0] = P(k, 3);
        odomAftMapped.pose.covariance[i*6 + 1] = P(k, 4);
        odomAftMapped.pose.covariance[i*6 + 2] = P(k, 5);
        odomAftMapped.pose.covariance[i*6 + 3] = P(k, 0);
        odomAftMapped.pose.covariance[i*6 + 4] = P(k, 1);
        odomAftMapped.pose.covariance[i*6 + 5] = P(k, 2);
    }

    geometry_msgs::msg::TransformStamped trans;
    trans.header.frame_id = "camera_init";
    trans.header.stamp = odomAftMapped.header.stamp;
    trans.child_frame_id = "body";
    trans.transform.translation.x = odomAftMapped.pose.pose.position.x;
    trans.transform.translation.y = odomAftMapped.pose.pose.position.y;
    trans.transform.translation.z = odomAftMapped.pose.pose.position.z;
    trans.transform.rotation.w = odomAftMapped.pose.pose.orientation.w;
    trans.transform.rotation.x = odomAftMapped.pose.pose.orientation.x;
    trans.transform.rotation.y = odomAftMapped.pose.pose.orientation.y;
    trans.transform.rotation.z = odomAftMapped.pose.pose.orientation.z;
    tf_br->sendTransform(trans);
}

void publish_path(rclcpp::Publisher<nav_msgs::msg::Path>::SharedPtr pubPath)
{
    set_posestamp(msg_body_pose);
    msg_body_pose.header.stamp = get_ros_time(lidar_end_time); // ros::Time().fromSec(lidar_end_time);
    msg_body_pose.header.frame_id = "camera_init";

    /*** if path is too large, the rvis will crash ***/
    static int jjj = 0;
    jjj++;
    if (jjj % 10 == 0) 
    {
        path.poses.push_back(msg_body_pose);
        pubPath->publish(path);
    }
}

void h_share_model(state_ikfom &s, esekfom::dyn_share_datastruct<double> &ekfom_data)
{
    double match_start = omp_get_wtime();
    laserCloudOri->clear(); 
    corr_normvect->clear(); 
    total_residual = 0.0; 
    g_frame_mean_residual = 0.0;
    g_frame_eff_num = 0;
    g_degeneracy_ratio = 1.0;
    g_frame_degenerate = false;

    /** closest surface search and residual computation **/
    #ifdef MP_EN
        omp_set_num_threads(MP_PROC_NUM);
        #pragma omp parallel for
    #endif
    for (int i = 0; i < feats_down_size; i++)
    {
        PointType &point_body  = feats_down_body->points[i]; 
        PointType &point_world = feats_down_world->points[i]; 

        /* transform to world frame */
        V3D p_body(point_body.x, point_body.y, point_body.z);
        V3D p_global(s.rot * (s.offset_R_L_I*p_body + s.offset_T_L_I) + s.pos);
        point_world.x = p_global(0);
        point_world.y = p_global(1);
        point_world.z = p_global(2);
        point_world.intensity = point_body.intensity;

        vector<float> pointSearchSqDis(NUM_MATCH_POINTS);

        auto &points_near = Nearest_Points[i];

        if (ekfom_data.converge)
        {
            /** Find the closest surfaces in the map **/
            ikdtree.Nearest_Search(point_world, NUM_MATCH_POINTS, points_near, pointSearchSqDis);
            point_selected_surf[i] = points_near.size() < NUM_MATCH_POINTS ? false : pointSearchSqDis[NUM_MATCH_POINTS - 1] > 5 ? false : true;
        }

        if (!point_selected_surf[i]) continue;

        VF(4) pabcd;
        point_selected_surf[i] = false;
        if (esti_plane(pabcd, points_near, 0.1f))
        {
            float pd2 = pabcd(0) * point_world.x + pabcd(1) * point_world.y + pabcd(2) * point_world.z + pabcd(3);
            float s = 1 - 0.9 * fabs(pd2) / sqrt(p_body.norm());

            if (s > 0.9)
            {
                point_selected_surf[i] = true;
                normvec->points[i].x = pabcd(0);
                normvec->points[i].y = pabcd(1);
                normvec->points[i].z = pabcd(2);
                normvec->points[i].intensity = pd2;
                res_last[i] = abs(pd2);
            }
        }
    }
    
    effct_feat_num = 0;

    for (int i = 0; i < feats_down_size; i++)
    {
        if (point_selected_surf[i])
        {
            laserCloudOri->points[effct_feat_num] = feats_down_body->points[i];
            corr_normvect->points[effct_feat_num] = normvec->points[i];
            total_residual += res_last[i];
            effct_feat_num ++;
        }
    }

    if (effct_feat_num < 1)
    {
        ekfom_data.valid = false;
        static double last_no_eff_warn = 0.0;
        const double now_t = omp_get_wtime();
        if (now_t - last_no_eff_warn > 2.0)
        {
            last_no_eff_warn = now_t;
            std::cerr << "No Effective Points!" << std::endl;
        }
        return;
    }

    res_mean_last = total_residual / effct_feat_num;
    match_time  += omp_get_wtime() - match_start;
    double solve_start_  = omp_get_wtime();
    
    /*** Computation of Measuremnt Jacobian matrix H and measurents vector ***/
    ekfom_data.h_x = MatrixXd::Zero(effct_feat_num, 12); //23
    ekfom_data.h.resize(effct_feat_num);
    M3D trans_hessian = M3D::Zero();

    for (int i = 0; i < effct_feat_num; i++)
    {
        const PointType &laser_p  = laserCloudOri->points[i];
        V3D point_this_be(laser_p.x, laser_p.y, laser_p.z);
        M3D point_be_crossmat;
        point_be_crossmat << SKEW_SYM_MATRX(point_this_be);
        V3D point_this = s.offset_R_L_I * point_this_be + s.offset_T_L_I;
        M3D point_crossmat;
        point_crossmat<<SKEW_SYM_MATRX(point_this);

        /*** get the normal vector of closest surface/corner ***/
        const PointType &norm_p = corr_normvect->points[i];
        V3D norm_vec(norm_p.x, norm_p.y, norm_p.z);

        /*** calculate the Measuremnt Jacobian matrix H ***/
        V3D C(s.rot.conjugate() *norm_vec);
        V3D A(point_crossmat * C);
        if (extrinsic_est_en)
        {
            V3D B(point_be_crossmat * s.offset_R_L_I.conjugate() * C); //s.rot.conjugate()*norm_vec);
            ekfom_data.h_x.block<1, 12>(i,0) << norm_p.x, norm_p.y, norm_p.z, VEC_FROM_ARRAY(A), VEC_FROM_ARRAY(B), VEC_FROM_ARRAY(C);
        }
        else
        {
            ekfom_data.h_x.block<1, 12>(i,0) << norm_p.x, norm_p.y, norm_p.z, VEC_FROM_ARRAY(A), 0.0, 0.0, 0.0, 0.0, 0.0, 0.0;
        }

        /*** Measuremnt: distance to the closest surface/corner ***/
        ekfom_data.h(i) = -norm_p.intensity;
        trans_hessian += norm_vec * norm_vec.transpose();
    }

    // 平移可观测性：法向矩阵归一化特征值，最小/最大比值过低说明存在退化方向
    Eigen::SelfAdjointEigenSolver<M3D> eig(trans_hessian / static_cast<double>(effct_feat_num));
    if (eig.info() == Eigen::Success)
    {
        g_t_hessian_eig_min = eig.eigenvalues()(0);
        g_t_hessian_eig_max = eig.eigenvalues()(2);
        g_degeneracy_ratio = g_t_hessian_eig_max > 1e-6
                                 ? std::max(0.0, g_t_hessian_eig_min / g_t_hessian_eig_max)
                                 : 0.0;
        g_frame_degenerate = effct_feat_num >= StabilityGuard::MIN_EFFECT_NUM &&
                             g_degeneracy_ratio < StabilityGuard::DEGENERATE_RATIO_MIN;
    }
    g_frame_mean_residual = res_mean_last;
    g_frame_eff_num = effct_feat_num;
    solve_time += omp_get_wtime() - solve_start_;
}

class LaserMappingNode : public rclcpp::Node
{
public:
    LaserMappingNode(const rclcpp::NodeOptions& options = rclcpp::NodeOptions()) : Node("laser_mapping", options)
    {
        this->declare_parameter<bool>("publish.path_en", true);
        this->declare_parameter<bool>("publish.effect_map_en", false);
        this->declare_parameter<bool>("publish.map_en", false);
        this->declare_parameter<bool>("publish.scan_publish_en", true);
        this->declare_parameter<bool>("publish.dense_publish_en", true);
        this->declare_parameter<bool>("publish.scan_bodyframe_pub_en", true);
        this->declare_parameter<int>("max_iteration", 4);
        this->declare_parameter<string>("map_file_path", "");
        this->declare_parameter<string>("common.lid_topic", "/livox/lidar");
        this->declare_parameter<string>("common.imu_topic", "/livox/imu");
        this->declare_parameter<bool>("common.time_sync_en", false);
        this->declare_parameter<double>("common.time_offset_lidar_to_imu", 0.0);
        this->declare_parameter<double>("filter_size_corner", 0.5);
        this->declare_parameter<double>("filter_size_surf", 0.5);
        this->declare_parameter<double>("filter_size_map", 0.5);
        this->declare_parameter<double>("cube_side_length", 200.);
        this->declare_parameter<float>("mapping.det_range", 300.);
        this->declare_parameter<double>("mapping.fov_degree", 180.);
        this->declare_parameter<double>("mapping.gyr_cov", 0.1);
        this->declare_parameter<double>("mapping.acc_cov", 0.1);
        this->declare_parameter<double>("mapping.b_gyr_cov", 0.0001);
        this->declare_parameter<double>("mapping.b_acc_cov", 0.0001);
        this->declare_parameter<double>("preprocess.blind", 0.01);
        this->declare_parameter<int>("preprocess.lidar_type", AVIA);
        this->declare_parameter<int>("preprocess.scan_line", 16);
        this->declare_parameter<int>("preprocess.timestamp_unit", US);
        this->declare_parameter<int>("preprocess.scan_rate", 10);
        this->declare_parameter<int>("point_filter_num", 2);
        this->declare_parameter<bool>("feature_extract_enable", false);
        this->declare_parameter<bool>("runtime_pos_log_enable", false);
        this->declare_parameter<bool>("mapping.extrinsic_est_en", true);
        this->declare_parameter<bool>("pcd_save.pcd_save_en", false);
        this->declare_parameter<int>("pcd_save.interval", -1);
        this->declare_parameter<bool>("localization_recovery.enable", false);
        this->declare_parameter<string>("localization_recovery.prior_topic", "/slam/recovery_odometry");
        this->declare_parameter<double>("localization_recovery.max_prior_age", 0.5);
        this->declare_parameter<double>("localization_recovery.retry_interval", 1.0);
        this->declare_parameter<int>("localization_recovery.rebuild_after_failures", 2);
        this->declare_parameter<vector<double>>("mapping.extrinsic_T", vector<double>());
        this->declare_parameter<vector<double>>("mapping.extrinsic_R", vector<double>());
        // ---- M5 在线桥梁粗分（live_seg.*）：默认关闭，关闭时不构造对象/不起线程/不发布 ----
        this->declare_parameter<bool>("live_seg.enable", false);
        this->declare_parameter<int>("live_seg.snapshot_every", 10);
        this->declare_parameter<double>("live_seg.preview_sec", 30.0);
        this->declare_parameter<double>("live_seg.vote_voxel", 0.3);
        this->declare_parameter<double>("live_seg.voxel", 0.4);
        this->declare_parameter<double>("live_seg.z_bin", 0.1);
        this->declare_parameter<double>("live_seg.ground_percentile", 1.0);
        this->declare_parameter<double>("live_seg.pier_cell", 2.0);
        this->declare_parameter<double>("live_seg.pier_min_span", 5.0);
        this->declare_parameter<int>("live_seg.pier_cell_min_pts", 10);
        this->declare_parameter<int>("live_seg.pier_min_cluster", 300);
        this->declare_parameter<double>("live_seg.pier_group_gap", 10.0);
        this->declare_parameter<double>("live_seg.cap_height", 2.7);
        this->declare_parameter<double>("live_seg.top_nudge", 0.05);
        this->declare_parameter<double>("live_seg.min_girder_band", 1.5);
        this->declare_parameter<double>("live_seg.fallback_girder_height", 1.7);
        this->declare_parameter<double>("live_seg.floor_ratio", 0.10);
        this->declare_parameter<double>("live_seg.min_top_ratio", 0.06);
        this->declare_parameter<double>("live_seg.above_margin", 0.5);
        this->declare_parameter<int>("live_seg.min_unique_points", 20000);
        this->declare_parameter<double>("live_seg.min_height", 3.0);
        this->declare_parameter<double>("live_seg.max_range", 1000.0);
        this->declare_parameter<string>("live_seg.out_dir", "");
        this->declare_parameter<int>("live_seg.max_points", 8000000);
        this->declare_parameter<int>("live_seg.max_voxels", 2000000);

        this->get_parameter_or<bool>("publish.path_en", path_en, true);
        this->get_parameter_or<bool>("publish.effect_map_en", effect_pub_en, false);
        this->get_parameter_or<bool>("publish.map_en", map_pub_en, false);
        this->get_parameter_or<bool>("publish.scan_publish_en", scan_pub_en, true);
        this->get_parameter_or<bool>("publish.dense_publish_en", dense_pub_en, true);
        this->get_parameter_or<bool>("publish.scan_bodyframe_pub_en", scan_body_pub_en, true);
        this->get_parameter_or<int>("max_iteration", NUM_MAX_ITERATIONS, 4);
        this->get_parameter_or<string>("map_file_path", map_file_path, "");
        this->get_parameter_or<string>("common.lid_topic", lid_topic, "/livox/lidar");
        this->get_parameter_or<string>("common.imu_topic", imu_topic,"/livox/imu");
        this->get_parameter_or<bool>("common.time_sync_en", time_sync_en, false);
        this->get_parameter_or<double>("common.time_offset_lidar_to_imu", time_diff_lidar_to_imu, 0.0);
        this->get_parameter_or<double>("filter_size_corner",filter_size_corner_min,0.5);
        this->get_parameter_or<double>("filter_size_surf",filter_size_surf_min,0.5);
        this->get_parameter_or<double>("filter_size_map",filter_size_map_min,0.5);
        this->get_parameter_or<double>("cube_side_length",cube_len,200.f);
        this->get_parameter_or<float>("mapping.det_range",DET_RANGE,300.f);
        this->get_parameter_or<double>("mapping.fov_degree",fov_deg,180.f);
        this->get_parameter_or<double>("mapping.gyr_cov",gyr_cov,0.1);
        this->get_parameter_or<double>("mapping.acc_cov",acc_cov,0.1);
        this->get_parameter_or<double>("mapping.b_gyr_cov",b_gyr_cov,0.0001);
        this->get_parameter_or<double>("mapping.b_acc_cov",b_acc_cov,0.0001);
        this->get_parameter_or<double>("preprocess.blind", p_pre->blind, 0.01);
        this->get_parameter_or<int>("preprocess.lidar_type", p_pre->lidar_type, AVIA);
        this->get_parameter_or<int>("preprocess.scan_line", p_pre->N_SCANS, 16);
        this->get_parameter_or<int>("preprocess.timestamp_unit", p_pre->time_unit, US);
        this->get_parameter_or<int>("preprocess.scan_rate", p_pre->SCAN_RATE, 10);
        this->get_parameter_or<int>("point_filter_num", p_pre->point_filter_num, 2);
        this->get_parameter_or<bool>("feature_extract_enable", p_pre->feature_enabled, false);
        this->get_parameter_or<bool>("runtime_pos_log_enable", runtime_pos_log, 0);
        this->get_parameter_or<bool>("mapping.extrinsic_est_en", extrinsic_est_en, true);
        this->get_parameter_or<bool>("pcd_save.pcd_save_en", pcd_save_en, false);
        this->get_parameter_or<int>("pcd_save.interval", pcd_save_interval, -1);
        this->get_parameter_or<bool>("localization_recovery.enable", recovery_enabled_, false);
        this->get_parameter_or<string>("localization_recovery.prior_topic", recovery_prior_topic_, "/slam/recovery_odometry");
        this->get_parameter_or<double>("localization_recovery.max_prior_age", recovery_max_prior_age_, 0.5);
        this->get_parameter_or<double>("localization_recovery.retry_interval", recovery_retry_interval_, 1.0);
        this->get_parameter_or<int>("localization_recovery.rebuild_after_failures", recovery_rebuild_after_failures_, 2);
        this->get_parameter_or<vector<double>>("mapping.extrinsic_T", extrinT, vector<double>());
        this->get_parameter_or<vector<double>>("mapping.extrinsic_R", extrinR, vector<double>());

        // M5 在线粗分配置（对象创建延后到 publisher 就绪后，见下方 live_seg.enable 块）
        live_seg::Params live_cfg;
        this->get_parameter_or<bool>("live_seg.enable", live_cfg.enable, false);
        this->get_parameter_or<int>("live_seg.snapshot_every", live_cfg.snapshot_every, 10);
        this->get_parameter_or<double>("live_seg.preview_sec", live_cfg.preview_sec, 30.0);
        this->get_parameter_or<double>("live_seg.vote_voxel", live_cfg.vote_voxel, 0.3);
        this->get_parameter_or<double>("live_seg.voxel", live_cfg.voxel, 0.4);
        this->get_parameter_or<double>("live_seg.z_bin", live_cfg.z_bin, 0.1);
        this->get_parameter_or<double>("live_seg.ground_percentile", live_cfg.ground_percentile, 1.0);
        this->get_parameter_or<double>("live_seg.pier_cell", live_cfg.pier_cell, 2.0);
        this->get_parameter_or<double>("live_seg.pier_min_span", live_cfg.pier_min_span, 5.0);
        this->get_parameter_or<int>("live_seg.pier_cell_min_pts", live_cfg.pier_cell_min_pts, 10);
        this->get_parameter_or<int>("live_seg.pier_min_cluster", live_cfg.pier_min_cluster, 300);
        this->get_parameter_or<double>("live_seg.pier_group_gap", live_cfg.pier_group_gap, 10.0);
        this->get_parameter_or<double>("live_seg.cap_height", live_cfg.cap_height, 2.7);
        this->get_parameter_or<double>("live_seg.top_nudge", live_cfg.top_nudge, 0.05);
        this->get_parameter_or<double>("live_seg.min_girder_band", live_cfg.min_girder_band, 1.5);
        this->get_parameter_or<double>("live_seg.fallback_girder_height", live_cfg.fallback_girder_height, 1.7);
        this->get_parameter_or<double>("live_seg.floor_ratio", live_cfg.floor_ratio, 0.10);
        this->get_parameter_or<double>("live_seg.min_top_ratio", live_cfg.min_top_ratio, 0.06);
        this->get_parameter_or<double>("live_seg.above_margin", live_cfg.above_margin, 0.5);
        this->get_parameter_or<int>("live_seg.min_unique_points", live_cfg.min_unique_points, 20000);
        this->get_parameter_or<double>("live_seg.min_height", live_cfg.min_height, 3.0);
        this->get_parameter_or<double>("live_seg.max_range", live_cfg.max_range, 1000.0);
        this->get_parameter_or<string>("live_seg.out_dir", live_cfg.out_dir, "");
        int live_cap = 0;
        this->get_parameter_or<int>("live_seg.max_points", live_cap, 8000000);
        live_cfg.max_points = static_cast<long long>(live_cap);
        this->get_parameter_or<int>("live_seg.max_voxels", live_cap, 2000000);
        live_cfg.max_voxels = static_cast<long long>(live_cap);

        // ===== 可量化基础：参数合法性校验（非法值回退默认并告警） =====
        auto sanitize_positive = [&](const char *name, double &val, double fallback) {
            if (!std::isfinite(val) || val <= 0.0) {
                RCLCPP_WARN(this->get_logger(), "%s=%.6g invalid, fallback to %.6g", name, val, fallback);
                val = fallback;
            }
        };
        sanitize_positive("filter_size_corner", filter_size_corner_min, 0.5);
        sanitize_positive("filter_size_surf", filter_size_surf_min, 0.5);
        sanitize_positive("filter_size_map", filter_size_map_min, 0.5);
        if (!std::isfinite(DET_RANGE) || DET_RANGE <= 0.f) {
            RCLCPP_WARN(this->get_logger(), "mapping.det_range=%.3f invalid, fallback to 100.0", DET_RANGE);
            DET_RANGE = 100.f;
        }
        sanitize_positive("mapping.gyr_cov", gyr_cov, 0.1);
        sanitize_positive("mapping.acc_cov", acc_cov, 0.1);
        sanitize_positive("mapping.b_gyr_cov", b_gyr_cov, 0.0001);
        sanitize_positive("mapping.b_acc_cov", b_acc_cov, 0.0001);
        if (!std::isfinite(time_diff_lidar_to_imu) || std::fabs(time_diff_lidar_to_imu) > 1.0) {
            RCLCPP_WARN(this->get_logger(),
                        "common.time_offset_lidar_to_imu=%.6g invalid/large, fallback to 0.0",
                        time_diff_lidar_to_imu);
            time_diff_lidar_to_imu = 0.0;
        }
        if (!std::isfinite(p_pre->blind) || p_pre->blind < 0.0) {
            RCLCPP_WARN(this->get_logger(), "preprocess.blind=%.6g invalid, fallback to 0.0", p_pre->blind);
            p_pre->blind = 0.0;
        }
        if (p_pre->point_filter_num < 1) {
            RCLCPP_WARN(this->get_logger(), "point_filter_num=%d invalid, fallback to 1", p_pre->point_filter_num);
            p_pre->point_filter_num = 1;
        }
        if (p_pre->N_SCANS < 1) {
            RCLCPP_WARN(this->get_logger(), "preprocess.scan_line=%d invalid, fallback to 16", p_pre->N_SCANS);
            p_pre->N_SCANS = 16;
        }
        if (p_pre->time_unit < SEC || p_pre->time_unit > NS) {
            RCLCPP_WARN(this->get_logger(), "preprocess.timestamp_unit=%d invalid, fallback to MS", p_pre->time_unit);
            p_pre->time_unit = MS;
        }
        if (p_pre->SCAN_RATE <= 0) {
            RCLCPP_WARN(this->get_logger(), "preprocess.scan_rate=%d invalid, fallback to 10", p_pre->SCAN_RATE);
            p_pre->SCAN_RATE = 10;
        }
        if (NUM_MAX_ITERATIONS < 1) {
            RCLCPP_WARN(this->get_logger(), "max_iteration=%d invalid, fallback to 4", NUM_MAX_ITERATIONS);
            NUM_MAX_ITERATIONS = 4;
        }
        p_pre->set(p_pre->feature_enabled, p_pre->lidar_type, p_pre->blind, p_pre->point_filter_num);

        // 外参校验：维度/有限性/正交性/行列式，必要时正交化
        Lidar_T_wrt_IMU = Zero3d;
        Lidar_R_wrt_IMU = Eye3d;
        if (extrinT.size() == 3 && std::isfinite(extrinT[0]) && std::isfinite(extrinT[1]) && std::isfinite(extrinT[2])) {
            Lidar_T_wrt_IMU = V3D(extrinT[0], extrinT[1], extrinT[2]);
            if (Lidar_T_wrt_IMU.norm() < 1e-9) {
                RCLCPP_WARN(this->get_logger(),
                            "mapping.extrinsic_T is zero: verify IMU-LiDAR translation calibration");
            }
        } else {
            RCLCPP_WARN(this->get_logger(),
                        "mapping.extrinsic_T missing/invalid (need 3 finite values), fallback to zero");
        }
        if (extrinR.size() == 9) {
            Lidar_R_wrt_IMU << MAT_FROM_ARRAY(extrinR);
            if (!Lidar_R_wrt_IMU.allFinite()) {
                Lidar_R_wrt_IMU = Eye3d;
                RCLCPP_WARN(this->get_logger(), "mapping.extrinsic_R has non-finite values, fallback to identity");
            } else {
                M3D R = Lidar_R_wrt_IMU;
                double ortho_err = (R.transpose() * R - M3D::Identity()).cwiseAbs().maxCoeff();
                double det = R.determinant();
                if (ortho_err > 1e-3 || std::fabs(det - 1.0) > 1e-3) {
                    Eigen::JacobiSVD<M3D> svd(R, Eigen::ComputeFullU | Eigen::ComputeFullV);
                    M3D U = svd.matrixU();
                    M3D V = svd.matrixV();
                    M3D R_ortho = U * V.transpose();
                    if (R_ortho.determinant() < 0.0) {
                        U.col(2) *= -1.0;
                        R_ortho = U * V.transpose();
                    }
                    RCLCPP_WARN(this->get_logger(),
                                "mapping.extrinsic_R not orthonormal (ortho_err=%.4g det=%.4g), projected to SO(3)",
                                ortho_err, det);
                    Lidar_R_wrt_IMU = R_ortho;
                } else if (R.isApprox(M3D::Identity(), 1e-6)) {
                    RCLCPP_WARN(this->get_logger(),
                                "mapping.extrinsic_R is identity: verify it matches IMU-LiDAR rotation calibration");
                }
            }
        } else {
            RCLCPP_WARN(this->get_logger(),
                        "mapping.extrinsic_R missing/invalid (need 9 values), fallback to identity");
        }
        RCLCPP_INFO(this->get_logger(),
                    "config: lidar_type=%d blind=%.3f point_filter_num=%d scan_line=%d timestamp_unit=%d scan_rate=%d",
                    p_pre->lidar_type, p_pre->blind, p_pre->point_filter_num, p_pre->N_SCANS,
                    p_pre->time_unit, p_pre->SCAN_RATE);
        RCLCPP_INFO(this->get_logger(),
                    "config: filter_surf=%.3f filter_map=%.3f max_iter=%d time_offset_lidar_to_imu=%.6f time_sync_en=%d",
                    filter_size_surf_min, filter_size_map_min, NUM_MAX_ITERATIONS,
                    time_diff_lidar_to_imu, static_cast<int>(time_sync_en));
        RCLCPP_INFO(this->get_logger(),
                    "config: imu noise acc_cov=%.3g gyr_cov=%.3g b_acc_cov=%.3g b_gyr_cov=%.3g (variance scale)",
                    acc_cov, gyr_cov, b_acc_cov, b_gyr_cov);
        RCLCPP_INFO(this->get_logger(),
                    "config: extrinsic T_L2I=[%.4f %.4f %.4f] R_L2I=[%.4f %.4f %.4f; %.4f %.4f %.4f; %.4f %.4f %.4f]",
                    Lidar_T_wrt_IMU(0), Lidar_T_wrt_IMU(1), Lidar_T_wrt_IMU(2),
                    Lidar_R_wrt_IMU(0,0), Lidar_R_wrt_IMU(0,1), Lidar_R_wrt_IMU(0,2),
                    Lidar_R_wrt_IMU(1,0), Lidar_R_wrt_IMU(1,1), Lidar_R_wrt_IMU(1,2),
                    Lidar_R_wrt_IMU(2,0), Lidar_R_wrt_IMU(2,1), Lidar_R_wrt_IMU(2,2));

        path.header.stamp = this->get_clock()->now();
        path.header.frame_id ="camera_init";

        // /*** variables definition ***/
        // int effect_feat_num = 0, frame_num = 0;
        // double deltaT, deltaR, aver_time_consu = 0, aver_time_icp = 0, aver_time_match = 0, aver_time_incre = 0, aver_time_solve = 0, aver_time_const_H_time = 0;
        // bool flg_EKF_converged, EKF_stop_flg = 0;

        FOV_DEG = (fov_deg + 10.0) > 179.9 ? 179.9 : (fov_deg + 10.0);
        HALF_FOV_COS = cos((FOV_DEG) * 0.5 * PI_M / 180.0);

        _featsArray.reset(new PointCloudXYZI());

        memset(point_selected_surf, true, sizeof(point_selected_surf));
        memset(res_last, -1000.0f, sizeof(res_last));
        downSizeFilterSurf.setLeafSize(filter_size_surf_min, filter_size_surf_min, filter_size_surf_min);
        downSizeFilterMap.setLeafSize(filter_size_map_min, filter_size_map_min, filter_size_map_min);
        memset(point_selected_surf, true, sizeof(point_selected_surf));
        memset(res_last, -1000.0f, sizeof(res_last));

        p_imu->set_extrinsic(Lidar_T_wrt_IMU, Lidar_R_wrt_IMU);
        p_imu->set_gyr_cov(V3D(gyr_cov, gyr_cov, gyr_cov));
        p_imu->set_acc_cov(V3D(acc_cov, acc_cov, acc_cov));
        p_imu->set_gyr_bias_cov(V3D(b_gyr_cov, b_gyr_cov, b_gyr_cov));
        p_imu->set_acc_bias_cov(V3D(b_acc_cov, b_acc_cov, b_acc_cov));

        fill(epsi, epsi+23, 0.001);
        kf.init_dyn_share(get_f, df_dx, df_dw, h_share_model, NUM_MAX_ITERATIONS, epsi);

        /*** debug record ***/
        // FILE *fp;
        string pos_log_dir = root_dir + "/Log/pos_log.txt";
        fp = fopen(pos_log_dir.c_str(),"w");

        // ofstream fout_pre, fout_out, fout_dbg;
        fout_pre.open(DEBUG_FILE_DIR("mat_pre.txt"),ios::out);
        fout_out.open(DEBUG_FILE_DIR("mat_out.txt"),ios::out);
        fout_dbg.open(DEBUG_FILE_DIR("dbg.txt"),ios::out);
        if (fout_pre && fout_out)
            cout << "~~~~"<<ROOT_DIR<<" file opened" << endl;
        else
            cout << "~~~~"<<ROOT_DIR<<" doesn't exist" << endl;

        /*** ROS subscribe initialization ***/
        if (p_pre->lidar_type == AVIA)
        {
            sub_pcl_livox_ = this->create_subscription<livox_ros_driver2::msg::CustomMsg>(lid_topic, 20, livox_pcl_cbk);
        }
        else
        {
            sub_pcl_pc_ = this->create_subscription<sensor_msgs::msg::PointCloud2>(lid_topic, rclcpp::SensorDataQoS(), standard_pcl_cbk);
        }
        // IMU 队列留足 0.8s（250Hz）：估算线程偶发阻塞时也不丢 IMU 样本，避免丢样后纯递推失控。
        sub_imu_ = this->create_subscription<sensor_msgs::msg::Imu>(imu_topic, 200, imu_cbk);
        // 点云是可视化的可丢帧数据：Best Effort + 深度 1，慢速订阅者（RViz/live_monitor）
        // 不会在 publish() 处反压估算线程（Reliable 队列满时会阻塞 publish，造成帧间隔拉大）。
        const auto cloud_qos = rclcpp::QoS(rclcpp::KeepLast(1)).best_effort();
        pubLaserCloudFull_ = this->create_publisher<sensor_msgs::msg::PointCloud2>("/cloud_registered", cloud_qos);
        pubLaserCloudFull_body_ = this->create_publisher<sensor_msgs::msg::PointCloud2>("/cloud_registered_body", cloud_qos);
        pubLaserCloudEffect_ = this->create_publisher<sensor_msgs::msg::PointCloud2>("/cloud_effected", cloud_qos);
        pubLaserCloudMap_ = this->create_publisher<sensor_msgs::msg::PointCloud2>("/Laser_map", cloud_qos);
        pubOdomAftMapped_ = this->create_publisher<nav_msgs::msg::Odometry>("/Odometry", 20);
        pubSlamQuality_ = this->create_publisher<std_msgs::msg::String>("/slam/quality", rclcpp::QoS(rclcpp::KeepLast(5)));
        pubPath_ = this->create_publisher<nav_msgs::msg::Path>("/path", 20);
        tf_broadcaster_ = std::make_unique<tf2_ros::TransformBroadcaster>(*this);

        // 建图模式写图门控：融合节点在 SLAM 退化/挂起切 GPS 时置 false，暂停写图但不退出；
        // SLAM 恢复后置 true，自动继续写图
        sub_mapping_scan_usable_ = this->create_subscription<std_msgs::msg::Bool>(
            "/localization/mapping_scan_usable", rclcpp::QoS(rclcpp::KeepLast(5)),
            [this](const std_msgs::msg::Bool::SharedPtr msg)
            {
                const bool usable = msg->data;
                const bool prev = mapping_scan_usable_.exchange(usable);
                if (!usable)
                {
                    if (!mapping_gate_warned_.exchange(true))
                        RCLCPP_WARN(this->get_logger(),
                            "[mapping] scan marked unusable by fusion, suspend map updates (process stays alive)");
                }
                else
                {
                    mapping_gate_warned_.store(false);
                    if (!prev)
                        RCLCPP_INFO(this->get_logger(),
                            "[mapping] scan marked usable by fusion, resume map updates");
                }
            });

        if (recovery_enabled_)
        {
            sub_recovery_prior_ = this->create_subscription<nav_msgs::msg::Odometry>(
                recovery_prior_topic_, rclcpp::QoS(rclcpp::KeepLast(10)),
                [this](const nav_msgs::msg::Odometry::SharedPtr msg)
                {
                    const auto &p = msg->pose.pose.position;
                    const auto &v = msg->twist.twist.linear;
                    if (!std::isfinite(p.x) || !std::isfinite(p.y) || !std::isfinite(p.z) ||
                        !std::isfinite(v.x) || !std::isfinite(v.y) || !std::isfinite(v.z))
                        return;
                    std::lock_guard<std::mutex> lock(recovery_mutex_);
                    recovery_prior_ = *msg;
                    recovery_prior_stamp_ = rclcpp::Time(msg->header.stamp).seconds();
                    recovery_prior_valid_ = true;
                });
            RCLCPP_INFO(this->get_logger(),
                "[recovery] GPS-prior recovery enabled on %s; no PCD will be saved by recovery",
                recovery_prior_topic_.c_str());
        }

        // ---- M5 在线桥梁粗分：仅 enable 时创建对象/起线程/开 topic（关闭时完全旁路）----
        if (live_cfg.enable && (!scan_pub_en || !pcd_save_en))
        {
            RCLCPP_WARN(this->get_logger(),
                "live_seg.enable=true 但 scan_publish_en=%d / pcd_save_en=%d 不满足（需均为 true），已禁用在线粗分",
                static_cast<int>(scan_pub_en), static_cast<int>(pcd_save_en));
            live_cfg.enable = false;
        }
        if (live_cfg.enable)
        {
            if (live_cfg.out_dir.empty())
            {
                // 与结束段口径一致：放在 map_file_path 所在目录（save_path 的目录）下
                // 注意 map_file_path 形如 "./test.pcd" 时上面一级为 ""，此时保持空，
                // 由 finalize 按实际 save_path 推导，避免写到根目录
                size_t slash = map_file_path.rfind('/');
                if (slash != string::npos && slash > 0)
                    live_cfg.out_dir = map_file_path.substr(0, slash) + "/live_seg_out";
            }
            g_live_seg.reset(new live_seg::LiveSeg(live_cfg));
            pubBridgeSegCloud_ = this->create_publisher<sensor_msgs::msg::PointCloud2>("/bridge_seg/cloud", cloud_qos);
            pubBridgeSegStats_ = this->create_publisher<std_msgs::msg::String>("/bridge_seg/stats", rclcpp::QoS(rclcpp::KeepLast(5)));
            g_live_seg->setPublishCallback([this](live_seg::CloudRGB::Ptr cloud, const std::string &stats) {
                if (!rclcpp::ok()) return;
                if (cloud && !cloud->empty() && pubBridgeSegCloud_)
                {
                    sensor_msgs::msg::PointCloud2 msg;
                    pcl::toROSMsg(*cloud, msg);
                    msg.header.stamp = this->get_clock()->now();
                    msg.header.frame_id = "camera_init";
                    pubBridgeSegCloud_->publish(msg);
                }
                if (pubBridgeSegStats_)
                {
                    std_msgs::msg::String stats_msg;
                    stats_msg.data = stats;
                    pubBridgeSegStats_->publish(stats_msg);
                }
            });
            g_live_seg->start();
            RCLCPP_INFO(this->get_logger(), "live_seg 已启用: 每 %d 帧一次快照, 预览间隔 %.0fs, 输出目录 %s",
                live_cfg.snapshot_every, live_cfg.preview_sec, live_cfg.out_dir.c_str());
        }

        //------------------------------------------------------------------------------------------------------
        auto period_ms = std::chrono::milliseconds(static_cast<int64_t>(1000.0 / 100.0));
        timer_ = rclcpp::create_timer(this, this->get_clock(), period_ms, std::bind(&LaserMappingNode::timer_callback, this));

        auto map_period_ms = std::chrono::milliseconds(static_cast<int64_t>(1000.0));
        map_pub_timer_ = rclcpp::create_timer(this, this->get_clock(), map_period_ms, std::bind(&LaserMappingNode::map_publish_callback, this));

        map_save_srv_ = this->create_service<std_srvs::srv::Trigger>("map_save", std::bind(&LaserMappingNode::map_save_callback, this, std::placeholders::_1, std::placeholders::_2));

        RCLCPP_INFO(this->get_logger(), "Node init finished.");
    }

    ~LaserMappingNode()
    {
        // M5：在线粗分线程必须在节点析构前停下（发布回调捕获了 this）
        if (g_live_seg) g_live_seg->stop();
        fout_out.close();
        fout_pre.close();
        fclose(fp);
    }

private:
    // 统一发布 /slam/quality（约 5Hz），包含跟踪状态、退化检测、预处理与时钟监控指标
    void publish_quality(const char *state, int eff_num, double success, bool holding,
                         const char *verdict_str)
    {
        recovery_needed_ = std::string(state) != "tracking";
        double q_now = this->get_clock()->now().seconds();
        if (last_slam_quality_pub_ >= 0.0 && q_now - last_slam_quality_pub_ < 0.2)
            return;
        last_slam_quality_pub_ = q_now;

        std::ostringstream oss;
        oss << "{\"features_matched\":" << eff_num
            << ",\"tracking_success_rate\":" << std::fixed << std::setprecision(3) << success
            << ",\"relocalization_state\":\"" << state << "\""
            << ",\"verdict\":\"" << verdict_str << "\""
            << ",\"holding\":" << (holding ? "true" : "false")
            << ",\"estimator_fault\":" << (stability_guard.estimator_fault ? "true" : "false")
            << ",\"estimator_fault_reason\":\"" << stability_guard.estimator_fault_reason << "\""
            << ",\"imu_initialized\":" << (!p_imu->imuNeedInit() ? "true" : "false")
            << ",\"init_progress\":" << std::min(1.0, static_cast<double>(p_imu->imuInitProgress()) /
                                                          std::max(1, ImuProcess::imuInitTarget()))
            << ",\"effective_features\":" << g_frame_eff_num
            << ",\"mean_residual\":" << std::fixed << std::setprecision(4) << g_frame_mean_residual
            << ",\"novel_frac\":" << (g_map_novelty.calibrated ? g_map_novelty.novel_frac : -1.0)
            << ",\"zmax\":" << g_map_novelty.zmax_cur
            << ",\"zmax_drift\":" << g_map_novelty.zmax_drift
            << ",\"degenerate\":" << (g_frame_degenerate ? "true" : "false")
            << ",\"degeneracy_ratio\":" << g_degeneracy_ratio
            << ",\"min_eig\":" << g_t_hessian_eig_min
            << ",\"max_eig\":" << g_t_hessian_eig_max
            << ",\"guard\":{\"gap_count\":" << stability_guard.gap_count
            << ",\"hole_count\":" << stability_guard.hole_count
            << ",\"reject_count\":" << stability_guard.reject_count
            << ",\"large_count\":" << stability_guard.large_count
            << ",\"clamp_count\":" << stability_guard.clamp_count
            << ",\"degenerate_count\":" << stability_guard.degenerate_count
            << ",\"hold_count\":" << stability_guard.hold_count << "}"
            << ",\"preprocess\":{\"frames\":" << p_pre->stats.frames
            << ",\"invalid_frames\":" << p_pre->stats.invalid_frames
            << ",\"input_points\":" << p_pre->stats.input_points
            << ",\"valid_points\":" << p_pre->stats.valid_points
            << ",\"filtered_invalid\":" << p_pre->stats.filtered_invalid
            << ",\"filtered_range\":" << p_pre->stats.filtered_range
            << ",\"filtered_line\":" << p_pre->stats.filtered_line
            << ",\"filtered_stride\":" << p_pre->stats.filtered_stride << "}"
            << ",\"clock\":{\"lidar_imu_offset\":" << clock_monitor.last_lidar_imu_offset
            << ",\"time_offset_lidar_to_imu\":" << time_diff_lidar_to_imu
            << ",\"lidar_jumps\":" << clock_monitor.lidar_jumps
            << ",\"imu_jumps\":" << clock_monitor.imu_jumps << "}}";
        std_msgs::msg::String qmsg;
        qmsg.data = oss.str();
        pubSlamQuality_->publish(qmsg);
    }

    void timer_callback()
    {
        if(sync_packages(Measures))
        {
            // 数据流中断 / IMU 空洞检测：统一由 StabilityGuard 维护自适应保护窗
            if (flg_first_scan)
            {
                first_lidar_time = Measures.lidar_beg_time;
                p_imu->first_lidar_time = first_lidar_time;
                flg_first_scan = false;
                stability_guard.onScan(Measures.lidar_beg_time, Measures.imu);
                return;
            }

            StabilityGuard::ScanCheck scan_check =
                stability_guard.onScan(Measures.lidar_beg_time, Measures.imu);
            g_frame_trusted = false;   // 仅在本帧确实写入地图后置 true
            if (scan_check.gap > StabilityGuard::GAP_WARN_SEC)
            {
                RCLCPP_WARN(this->get_logger(),
                    "[stability] lidar scan gap %.2f s (expected ~0.14 s, count=%d): "
                    "hold map insertion %.1f s; check CPU load / RViz / monitor subscribers",
                    scan_check.gap, stability_guard.gap_count, scan_check.guard_sec);
            }
            if (scan_check.imu_hole > StabilityGuard::IMU_HOLE_SEC)
            {
                RCLCPP_WARN(this->get_logger(),
                    "[stability] IMU hole %.2f s in frame (count=%d): hold map insertion %.1f s",
                    scan_check.imu_hole, stability_guard.hole_count, scan_check.guard_sec);
            }

            double t0,t1,t2,t3,t4,t5,match_start, solve_start, svd_time;

            match_time = 0;
            kdtree_search_time = 0.0;
            solve_time = 0;
            solve_const_H_time = 0;
            svd_time   = 0;
            t0 = omp_get_wtime();

            nav_msgs::msg::Odometry recovery_prior;
            bool recovery_available = false;
            if (recovery_enabled_ && recovery_needed_)
            {
                std::lock_guard<std::mutex> lock(recovery_mutex_);
                const double prior_age = lidar_end_time - recovery_prior_stamp_;
                if (recovery_prior_valid_ && prior_age >= -0.2 &&
                    prior_age <= recovery_max_prior_age_)
                {
                    recovery_prior = recovery_prior_;
                    recovery_available = true;
                }
            }
            // 无点空帧期间已执行过恢复先验时，不再反复 apply/重置协方差；
            // 先验订阅会持续更新为最新值，待原始点云恢复后立即一次性注入
            const bool raw_scan_has_points =
                (Measures.lidar != nullptr && Measures.lidar->points.size() > 5);
            if (recovery_waiting_valid_scan_ && raw_scan_has_points)
            {
                recovery_waiting_valid_scan_ = false;
                recovery_last_attempt_ = -1e9;
            }
            const bool recovery_attempt = recovery_available && !stability_guard.recoveryBlocked() &&
                !recovery_waiting_valid_scan_ &&
                lidar_end_time - recovery_last_attempt_ >= recovery_retry_interval_;
            bool recovery_applied = false;
            if (recovery_available && stability_guard.recoveryBlocked())
            {
                RCLCPP_ERROR_THROTTLE(this->get_logger(), *this->get_clock(), 2000,
                    "[recovery] blocked by estimator fault: %s; restart required before relocalization",
                    stability_guard.estimator_fault_reason.c_str());
            }
            if (recovery_attempt && apply_recovery_prior(recovery_prior))
            {
                recovery_applied = true;
                recovery_last_attempt_ = lidar_end_time;
                RCLCPP_WARN(this->get_logger(),
                    "[recovery] try preserved map at GPS prior pos=(%.2f,%.2f,%.2f) seq=%d",
                    recovery_prior.pose.pose.position.x,
                    recovery_prior.pose.pose.position.y,
                    recovery_prior.pose.pose.position.z, recovery_attempt_seq_);
            }

            p_imu->Process(Measures, kf, feats_undistort);

            // IMU 初始化窗口内 Process 不产生去畸变点云，静默等待，避免误报 "No point"
            if (p_imu->imuNeedInit())
            {
                publish_quality("initializing", 0, 0.0, true, "INIT");
                return;
            }

            state_point = kf.get_x();
            pos_lid = state_point.pos + state_point.rot * state_point.offset_T_L_I;

            if (feats_undistort->empty() || (feats_undistort == NULL))
            {
                // 空帧也要刷新质量心跳：否则下游只能等超时，且看不出 SLAM 已无观测
                g_frame_eff_num = 0;
                g_frame_degenerate = false;
                g_degeneracy_ratio = 1.0;
                g_frame_mean_residual = 0.0;
                const double empty_span = (last_valid_scan_time_ > 0.0) ?
                    (Measures.lidar_beg_time - last_valid_scan_time_) : 1e9;
                publish_quality(empty_span > 1.0 ? "lost" : "relocalizing",
                                0, 0.0, true, "NO_POINTS");
                recovery_waiting_valid_scan_ = true;
                RCLCPP_WARN_THROTTLE(this->get_logger(), *this->get_clock(), 2000,
                                     "No point, skip this scan!\n");
                return;
            }

            flg_EKF_inited = (Measures.lidar_beg_time - first_lidar_time) < INIT_TIME ? \
                            false : true;
            /*** Segment the map in lidar FOV ***/
            lasermap_fov_segment();

            /*** downsample the feature points in a scan ***/
            downSizeFilterSurf.setInputCloud(feats_undistort);
            downSizeFilterSurf.filter(*feats_down_body);
            t1 = omp_get_wtime();
            feats_down_size = feats_down_body->points.size();
            if (feats_down_size >= 5)
                last_valid_scan_time_ = Measures.lidar_beg_time;
            /*** initialize the map kdtree ***/
            if(ikdtree.Root_Node == nullptr)
            {
                // 地图初始化不检查写图门控：必须先建出初始地图并发布 /Odometry 与
                // /slam/quality，融合节点才能评估 SLAM 质量并打开门控。
                RCLCPP_INFO(this->get_logger(), "Initialize the map kdtree");
                if(feats_down_size > 5)
                {
                    ikdtree.set_downsample_param(filter_size_map_min);
                    feats_down_world->resize(feats_down_size);
                    for(int i = 0; i < feats_down_size; i++)
                    {
                        pointBodyToWorld(&(feats_down_body->points[i]), &(feats_down_world->points[i]));
                    }
                    ikdtree.Build(feats_down_world->points);
                }
                publish_quality("initializing", 0, 0.0, true, "INIT");
                return;
            }
            int featsFromMapNum = ikdtree.validnum();
            kdtree_size_st = ikdtree.size();
            
            // cout<<"[ mapping ]: In num: "<<feats_undistort->points.size()<<" downsamp "<<feats_down_size<<" Map num: "<<featsFromMapNum<<"effect num:"<<effct_feat_num<<endl;

            /*** ICP and iterated Kalman filter update ***/
            if (feats_down_size < 5)
            {
                g_frame_eff_num = 0;
                g_frame_degenerate = false;
                g_degeneracy_ratio = 1.0;
                g_frame_mean_residual = 0.0;
                const double empty_span = (last_valid_scan_time_ > 0.0) ?
                    (Measures.lidar_beg_time - last_valid_scan_time_) : 1e9;
                publish_quality(empty_span > 1.0 ? "lost" : "relocalizing",
                                0, 0.0, true, "NO_POINTS");
                recovery_waiting_valid_scan_ = true;
                RCLCPP_WARN_THROTTLE(this->get_logger(), *this->get_clock(), 2000,
                                     "No point, skip this scan!\n");
                return;
            }
            recovery_waiting_valid_scan_ = false;
            
            normvec->resize(feats_down_size);
            feats_down_world->resize(feats_down_size);

            V3D ext_euler = SO3ToEuler(state_point.offset_R_L_I);
            fout_pre<<setw(20)<<Measures.lidar_beg_time - first_lidar_time<<" "<<euler_cur.transpose()<<" "<< state_point.pos.transpose()<<" "<<ext_euler.transpose() << " "<<state_point.offset_T_L_I.transpose()<< " " << state_point.vel.transpose() \
            <<" "<<state_point.bg.transpose()<<" "<<state_point.ba.transpose()<<" "<<state_point.grav<< endl;

            if(0) // If you need to see map point, change to "if(1)"
            {
                PointVector ().swap(ikdtree.PCL_Storage);
                ikdtree.flatten(ikdtree.Root_Node, ikdtree.PCL_Storage, NOT_RECORD);
                featsFromMap->clear();
                featsFromMap->points = ikdtree.PCL_Storage;
            }

            pointSearchInd_surf.resize(feats_down_size);
            Nearest_Points.resize(feats_down_size);
            int  rematch_num = 0;
            bool nearest_search_en = true; //

            t2 = omp_get_wtime();
            
            /*** iterated state estimation ***/
            double t_update_start = omp_get_wtime();
            double solve_H_time = 0;

            // 发散保护：记录 ICP 更新前的 IMU 预测状态与协方差，更新后校验修正量
            state_ikfom state_pred = state_point;
            esekfom::esekf<state_ikfom, 12, input_ikfom>::cov P_pred = kf.get_P();

            kf.update_iterated_dyn_share_modified(LASER_POINT_COV, solve_H_time);
            state_point = kf.get_x();

            // 配准可信度判定统一交给 StabilityGuard：
            // REJECT=回滚状态（NaN/退化/超限修正）；LARGE=接受状态但暂缓插图
            // （大修正本身可能是合法的断流恢复结果，硬拒绝会让滤波器卡死在错误预测上）
            StabilityGuard::Verdict verdict =
                stability_guard.evaluate(Measures.lidar_beg_time, state_pred, state_point, effct_feat_num,
                                         g_frame_degenerate, g_degeneracy_ratio, g_frame_mean_residual);
            if (verdict.level == StabilityGuard::Verdict::REJECT)
            {
                // 修正量异常（退化/误匹配/NaN）：回滚到 IMU 预测状态，本帧不进入地图，
                // 避免把错误位姿的点云写入地图造成重影/发散
                kf.change_x(state_pred);
                kf.change_P(P_pred);
                state_point = state_pred;
                RCLCPP_ERROR_THROTTLE(this->get_logger(), *this->get_clock(), 1000,
                    "[stability] rejected ICP update (total=%d): dpos=%.2fm drot=%.1fdeg dba=%.2f dbg=%.3f "
                    "eff=%d degenerate=%d ratio=%.4f severe=%d",
                    stability_guard.reject_count, verdict.dpos, verdict.drot * 57.3,
                    verdict.dba, verdict.dbg, effct_feat_num,
                    verdict.degenerate ? 1 : 0, verdict.degeneracy_ratio,
                    (verdict.degenerate && verdict.degeneracy_ratio < StabilityGuard::SEVERE_DEGENERATE_RATIO) ? 1 : 0);
            }
            else if (verdict.level == StabilityGuard::Verdict::LARGE)
            {
                RCLCPP_WARN_THROTTLE(this->get_logger(), *this->get_clock(), 1000,
                    "[stability] large ICP correction (total=%d): dpos=%.2fm drot=%.1fdeg eff=%d; "
                    "hold map insertion %.1f s",
                    stability_guard.large_count, verdict.dpos, verdict.drot * 57.3,
                    effct_feat_num, StabilityGuard::LARGE_HOLD_SEC);
            }
            if (verdict.degenerate)
            {
                RCLCPP_WARN_THROTTLE(this->get_logger(), *this->get_clock(), 1000,
                    "[stability] geometric degeneracy detected (total=%d): ratio=%.4f "
                    "eig=[%.4f, %.4f] eff=%d; hold map insertion %.1f s",
                    stability_guard.degenerate_count, verdict.degeneracy_ratio,
                    g_t_hessian_eig_min, g_t_hessian_eig_max, effct_feat_num,
                    StabilityGuard::LARGE_HOLD_SEC);
            }

            // 零偏限幅：ba/bg 超出物理合理范围说明 ICP 把退化误差灌进了零偏，
            // 继续积累会驱动虚假加速度（虚假爬升→重影），故逐分量钳位后回写滤波器；
            // 限幅事件同时延长保护窗（限幅期间位姿不可信，插图会留下重影种子）
            bool bias_clamped = false;
            for (int i = 0; i < 3; i++)
            {
                if (state_point.ba(i) >  StabilityGuard::BA_LIMIT) { state_point.ba(i) =  StabilityGuard::BA_LIMIT; bias_clamped = true; }
                if (state_point.ba(i) < -StabilityGuard::BA_LIMIT) { state_point.ba(i) = -StabilityGuard::BA_LIMIT; bias_clamped = true; }
                if (state_point.bg(i) >  StabilityGuard::BG_LIMIT) { state_point.bg(i) =  StabilityGuard::BG_LIMIT; bias_clamped = true; }
                if (state_point.bg(i) < -StabilityGuard::BG_LIMIT) { state_point.bg(i) = -StabilityGuard::BG_LIMIT; bias_clamped = true; }
            }
            if (bias_clamped)
            {
                kf.change_x(state_point);
                stability_guard.onBiasClamp(Measures.lidar_beg_time);
                RCLCPP_WARN_THROTTLE(this->get_logger(), *this->get_clock(), 1000,
                    "[stability] IMU bias clamped (total=%d): |ba|=%.2f |bg|=%.3f; hold map insertion %.1f s",
                    stability_guard.clamp_count, state_point.ba.norm(), state_point.bg.norm(),
                    StabilityGuard::CLAMP_HOLD_SEC);
            }
            else
            {
                stability_guard.onBiasStable();
            }

            euler_cur = SO3ToEuler(state_point.rot);
            // 姿态一致性：估计姿态变化率远超 IMU 实测角速度 → 估计器振荡而非真实转动，
            // 振荡期的结构化点云会被按错误姿态反复投影，是重影的主要来源之一
            if (stability_guard.attitudeInconsistent(Measures.lidar_beg_time,
                                                     state_point.rot.toRotationMatrix(),
                                                     scan_check.gap, scan_check.gyro_rate))
            {
                RCLCPP_WARN_THROTTLE(this->get_logger(), *this->get_clock(), 1000,
                    "[stability] attitude inconsistent with IMU (total=%d): hold map insertion %.1f s",
                    stability_guard.attitude_hold_count, StabilityGuard::LARGE_HOLD_SEC);
            }
            pos_lid = state_point.pos + state_point.rot * state_point.offset_T_L_I;
            geoQuat.x = state_point.rot.coeffs()[0];
            geoQuat.y = state_point.rot.coeffs()[1];
            geoQuat.z = state_point.rot.coeffs()[2];
            geoQuat.w = state_point.rot.coeffs()[3];

            double t_update_end = omp_get_wtime();

            // 配准健康度：几何退化或有效匹配点过少时，位姿仍可跟踪但不得写图、不得当作正常跟踪
            const bool reg_low_features = effct_feat_num < StabilityGuard::MAP_MIN_EFFECT_NUM;
            const bool reg_degraded = verdict.degenerate || reg_low_features;

            // 可恢复故障解除前要求连续健康配准，避免刚注入先验就恢复写图
            stability_guard.noteRecoveryHealth(
                verdict.level != StabilityGuard::Verdict::REJECT && !reg_degraded,
                recovery_applied);

            // 重影/叠层在线评估：被拒帧（状态已回滚）不参与统计，避免污染基线
            if (verdict.level != StabilityGuard::Verdict::REJECT)
                g_map_novelty.observe(feats_down_body, state_point);

            /******* Publish SLAM quality metrics (~5Hz) for gps_slam_fusion *******/
            {
                const bool guard_holding = stability_guard.holding(Measures.lidar_beg_time);
                double frame_success = 1.0;
                if (verdict.level == StabilityGuard::Verdict::REJECT)
                {
                    slam_reject_streak_++;
                    frame_success = 0.0;
                }
                else
                {
                    slam_reject_streak_ = 0;
                    if (verdict.level == StabilityGuard::Verdict::LARGE || guard_holding || reg_degraded)
                        frame_success = 0.3;
                }
                slam_success_ema_ = 0.9 * slam_success_ema_ + 0.1 * frame_success;

                const char* state = "tracking";
                if (verdict.level == StabilityGuard::Verdict::REJECT)
                    state = (slam_reject_streak_ >= 5) ? "lost" : "relocalizing";
                else if (guard_holding || reg_degraded)
                    state = "relocalizing";
                const char* verdict_str = stability_guard.estimator_fault ? "ESTIMATOR_FAULT" :
                    (verdict.level == StabilityGuard::Verdict::REJECT ? "REJECT" :
                    (verdict.level == StabilityGuard::Verdict::LARGE ? "LARGE" : "OK"));
                publish_quality(state, effct_feat_num, slam_success_ema_,
                                guard_holding || reg_degraded, verdict_str);
            }

            if (recovery_applied && !stability_guard.recoveryBlocked())
            {
                const bool recovery_frame_failed =
                    verdict.level == StabilityGuard::Verdict::REJECT || reg_degraded;
                if (recovery_frame_failed)
                    ++recovery_failed_attempts_;
                else
                    recovery_failed_attempts_ = 0;

                if (!recovery_frame_failed)
                {
                    RCLCPP_INFO(this->get_logger(),
                        "[recovery] preserved map matched: eff=%d residual=%.3f; wait for continuous TRACKING",
                        effct_feat_num, g_frame_mean_residual);
                }
                else if (recovery_failed_attempts_ >= recovery_rebuild_after_failures_ &&
                         feats_down_body->points.size() > 5)
                {
                    // 原内存地图没有可用匹配时，仅用当前帧和 GPS 位姿重建内存局部地图。
                    // 不写 PCD、不改变原建图入口；后续仍需正常 ICP 和融合连续确认。
                    // 必须先确认先验姿态/位置确实生效，避免用已发散的姿态重建地图。
                    if (apply_recovery_prior(recovery_prior))
                    {
                        feats_down_world->resize(feats_down_size);
                        for (int i = 0; i < feats_down_size; ++i)
                            pointBodyToWorld(&feats_down_body->points[i], &feats_down_world->points[i]);
                        ikdtree.Build(feats_down_world->points);
                        g_map_novelty.reset();
                        slam_reject_streak_ = 0;
                        recovery_failed_attempts_ = 0;
                        recovery_needed_ = true;
                        g_frame_trusted = false;
                        ++frame_num;
                        RCLCPP_WARN(this->get_logger(),
                            "[recovery] preserved map failed %d attempts; rebuilt in-memory local map with %d points",
                            recovery_rebuild_after_failures_, ikdtree.size());
                        publish_quality("relocalizing", effct_feat_num, slam_success_ema_,
                                        true, "RECOVERY_RESET");
                        publish_odometry(pubOdomAftMapped_, tf_broadcaster_);
                        if (path_en) publish_path(pubPath_);
                        if (scan_pub_en) publish_frame_world(pubLaserCloudFull_);
                        if (scan_pub_en && scan_body_pub_en) publish_frame_body(pubLaserCloudFull_body_);
                        return;
                    }
                }
            }

            /******* Publish odometry *******/
            publish_odometry(pubOdomAftMapped_, tf_broadcaster_);

            if (verdict.level == StabilityGuard::Verdict::REJECT)
            {
                // 被拒帧不写图（g_frame_trusted 保持 false），但位姿已回滚到 IMU 预测值，
                // 仍按该位姿发布配准点云/路径，保持 RViz 与监控数据流连续，
                // 避免下游把“配准失败停发”误判为节点卡死/挂起
                if (path_en)                              publish_path(pubPath_);
                if (scan_pub_en)                          publish_frame_world(pubLaserCloudFull_);
                if (scan_pub_en && scan_body_pub_en)      publish_frame_body(pubLaserCloudFull_body_);
                if (effect_pub_en && effct_feat_num > 0)  publish_effect_world(pubLaserCloudEffect_);
                return;
            }

            // 插图门控：保护窗内（断流恢复/零偏限幅/大修正/姿态振荡）不插图，
            // 同时 g_frame_trusted 保持 false → 1Hz 累积存盘与 live_seg 也都不接收该帧，
            // 保证地图与最终 PCD 只来自可信帧；建图模式下 fusion 判定 SLAM 退化/切换 GPS 时
            // 同样关闭写图门控，模型立即停止更新
            const bool stability_hold = stability_guard.holding(Measures.lidar_beg_time);
            const bool mapping_hold = !mapping_scan_usable_.load();
            const bool registration_hold = reg_degraded;
            if (stability_hold || mapping_hold || registration_hold)
            {
                t3 = t5 = omp_get_wtime();
                if (stability_hold || registration_hold)
                {
                    stability_guard.hold_count++;
                    if (stability_hold)
                    {
                        RCLCPP_WARN_THROTTLE(this->get_logger(), *this->get_clock(), 1000,
                            "[stability] hold map insertion (total=%d, remaining=%.1fs): "
                            "gap=%.2fs clamp=%d large=%d att=%d",
                            stability_guard.hold_count,
                            stability_guard.hold_until - Measures.lidar_beg_time,
                            scan_check.gap, stability_guard.clamp_count,
                            stability_guard.large_count, stability_guard.attitude_hold_count);
                    }
                    if (registration_hold)
                    {
                        RCLCPP_WARN_THROTTLE(this->get_logger(), *this->get_clock(), 1000,
                            "[stability] weak registration: low_features=%d eff=%d (<%d) "
                            "degenerate=%d ratio=%.4f; hold map insertion (total=%d)",
                            reg_low_features ? 1 : 0, effct_feat_num,
                            StabilityGuard::MAP_MIN_EFFECT_NUM,
                            verdict.degenerate ? 1 : 0, verdict.degeneracy_ratio,
                            stability_guard.hold_count);
                    }
                }
                if (mapping_hold)
                {
                    RCLCPP_WARN_THROTTLE(this->get_logger(), *this->get_clock(), 1000,
                        "[mapping] scan unusable (mapping mode SLAM gate closed), skip map update");
                }
            }
            else
            {
                /*** add the feature points to map kdtree ***/
                g_frame_trusted = true;
                t3 = omp_get_wtime();
                map_incremental();
                t5 = omp_get_wtime();

                // 诊断：低速场景下若单帧大量点被判定为“新点”，通常是位姿漂移/误匹配的前兆
                // （重影的早期信号），只告警不拦截，便于下次运行定位问题
                double add_ratio = feats_down_size > 0 ? double(add_point_size) / feats_down_size : 0.0;
                if (state_point.vel.norm() < 0.3 && ikdtree.size() > 20000 && add_ratio > 0.5)
                {
                    RCLCPP_WARN_THROTTLE(this->get_logger(), *this->get_clock(), 2000,
                        "[stability] low-speed frame adds %.0f%% new map points (add=%d/%d): "
                        "possible pose drift / misregistration", add_ratio * 100.0,
                        add_point_size, feats_down_size);
                }
            }
            
            /******* Publish points *******/
            double t_pub_start = omp_get_wtime();
            if (path_en)                         publish_path(pubPath_);
            if (scan_pub_en)      publish_frame_world(pubLaserCloudFull_);
            if (scan_pub_en && scan_body_pub_en) publish_frame_body(pubLaserCloudFull_body_);
            if (effect_pub_en) publish_effect_world(pubLaserCloudEffect_);
            // if (map_pub_en) publish_map(pubLaserCloudMap_);
            double t_pub_end = omp_get_wtime();

            // 每 2s 输出一次帧耗时 / 发布耗时，用于判断是否发生订阅端反压或线程阻塞
            static double perf_win_t = 0.0, perf_sum = 0.0, perf_max = 0.0, perf_pub_max = 0.0;
            static int perf_cnt = 0;
            double frame_ms = (t_pub_end - t0) * 1000.0;
            double pub_ms = (t_pub_end - t_pub_start) * 1000.0;
            if (perf_win_t == 0.0) perf_win_t = t0;
            perf_sum += frame_ms; perf_cnt++;
            if (frame_ms > perf_max) perf_max = frame_ms;
            if (pub_ms > perf_pub_max) perf_pub_max = pub_ms;
            if (t0 - perf_win_t >= 2.0)
            {
                printf("[perf] %.1fs frames=%d avg=%.1fms max=%.1fms pub_max=%.1fms eff=%d\n",
                       t0 - perf_win_t, perf_cnt, perf_sum / perf_cnt, perf_max, perf_pub_max, effct_feat_num);
                perf_win_t = t0; perf_sum = perf_max = perf_pub_max = 0.0; perf_cnt = 0;
            }

            /*** Debug variables ***/
            if (runtime_pos_log)
            {
                frame_num ++;
                kdtree_size_end = ikdtree.size();
                aver_time_consu = aver_time_consu * (frame_num - 1) / frame_num + (t5 - t0) / frame_num;
                aver_time_icp = aver_time_icp * (frame_num - 1)/frame_num + (t_update_end - t_update_start) / frame_num;
                aver_time_match = aver_time_match * (frame_num - 1)/frame_num + (match_time)/frame_num;
                aver_time_incre = aver_time_incre * (frame_num - 1)/frame_num + (kdtree_incremental_time)/frame_num;
                aver_time_solve = aver_time_solve * (frame_num - 1)/frame_num + (solve_time + solve_H_time)/frame_num;
                aver_time_const_H_time = aver_time_const_H_time * (frame_num - 1)/frame_num + solve_time / frame_num;
                T1[time_log_counter] = Measures.lidar_beg_time;
                s_plot[time_log_counter] = t5 - t0;
                s_plot2[time_log_counter] = feats_undistort->points.size();
                s_plot3[time_log_counter] = kdtree_incremental_time;
                s_plot4[time_log_counter] = kdtree_search_time;
                s_plot5[time_log_counter] = kdtree_delete_counter;
                s_plot6[time_log_counter] = kdtree_delete_time;
                s_plot7[time_log_counter] = kdtree_size_st;
                s_plot8[time_log_counter] = kdtree_size_end;
                s_plot9[time_log_counter] = aver_time_consu;
                s_plot10[time_log_counter] = add_point_size;
                time_log_counter ++;
                printf("[ mapping ]: time: IMU + Map + Input Downsample: %0.6f ave match: %0.6f ave solve: %0.6f  ave ICP: %0.6f  map incre: %0.6f ave total: %0.6f icp: %0.6f construct H: %0.6f \n",t1-t0,aver_time_match,aver_time_solve,t3-t1,t5-t3,aver_time_consu,aver_time_icp, aver_time_const_H_time);
                ext_euler = SO3ToEuler(state_point.offset_R_L_I);
                fout_out << setw(20) << Measures.lidar_beg_time - first_lidar_time << " " << euler_cur.transpose() << " " << state_point.pos.transpose()<< " " << ext_euler.transpose() << " "<<state_point.offset_T_L_I.transpose()<<" "<< state_point.vel.transpose() \
                <<" "<<state_point.bg.transpose()<<" "<<state_point.ba.transpose()<<" "<<state_point.grav<<" "<<feats_undistort->points.size()<<endl;
                dump_lio_state_to_log(fp);
            }
        }
    }

    void map_publish_callback()
    {
        if (map_pub_en || pcd_save_en)
        {
            double t_map_start = omp_get_wtime();
            publish_map(pubLaserCloudMap_, map_pub_en);
            double map_ms = (omp_get_wtime() - t_map_start) * 1000.0;
            if (map_ms > 100.0)
                RCLCPP_WARN_THROTTLE(this->get_logger(), *this->get_clock(), 2000,
                    "[stability] map accumulate took %.0f ms (map_en=%d pcd_save_en=%d)",
                    map_ms, map_pub_en ? 1 : 0, pcd_save_en ? 1 : 0);
        }
    }

    void map_save_callback(std_srvs::srv::Trigger::Request::ConstSharedPtr req, std_srvs::srv::Trigger::Response::SharedPtr res)
    {
        RCLCPP_INFO(this->get_logger(), "Saving map to %s...", map_file_path.c_str());
        if (pcd_save_en)
        {
            save_to_pcd();
            res->success = true;
            res->message = "Map saved.";
        }
        else
        {
            res->success = false;
            res->message = "Map save disabled.";
        }
    }

private:
    bool apply_recovery_prior(const nav_msgs::msg::Odometry &prior)
    {
        // 持续零偏饱和仍禁止重定位；慢姿态分歧只能由已通过融合门控的 GPS 先验解除。
        if (stability_guard.recoveryBlocked())
            return false;
        const auto &p = prior.pose.pose.position;
        const auto &v = prior.twist.twist.linear;
        if (!std::isfinite(p.x) || !std::isfinite(p.y) || !std::isfinite(p.z) ||
            !std::isfinite(v.x) || !std::isfinite(v.y) || !std::isfinite(v.z))
            return false;
        state_ikfom recovered = kf.get_x();
        M3D recovered_rotation;
        double attitude_error = 0.0;
        std::string attitude_reason;
        if (!p_imu->gravityRecoveryRotation(recovered, recovered_rotation,
                                            attitude_error, attitude_reason)) {
            RCLCPP_WARN_THROTTLE(this->get_logger(), *this->get_clock(), 2000,
                "[stability] recovery rejected: %s", attitude_reason.c_str());
            return false;
        }

        // 先验姿态协方差低（来自独立姿态源）时，绕世界 up 轴把航向修正到先验 yaw，
        // 同时保留 gravityRecoveryRotation 修正后的倾角；高协方差则仅修倾角（向后兼容）
        const double prior_att_cov = std::max(
            std::max(prior.pose.covariance[21], prior.pose.covariance[28]),
            prior.pose.covariance[35]);
        const auto &pq = prior.pose.pose.orientation;
        const double pq_norm = std::sqrt(pq.x * pq.x + pq.y * pq.y +
                                         pq.z * pq.z + pq.w * pq.w);
        const bool prior_attitude_trusted =
            std::isfinite(prior_att_cov) && prior_att_cov <= 1.0 &&
            std::isfinite(pq_norm) && pq_norm > 1e-6;
        double yaw_correction_deg = 0.0;
        if (prior_attitude_trusted)
        {
            const Eigen::Quaterniond q_prior(
                pq.w / pq_norm, pq.x / pq_norm, pq.y / pq_norm, pq.z / pq_norm);
            const M3D prior_rotation = q_prior.toRotationMatrix();
            const V3D gravity(recovered.grav[0], recovered.grav[1], recovered.grav[2]);
            if (prior_rotation.allFinite() && gravity.norm() > 1e-6)
            {
                const V3D up_world = -gravity / gravity.norm();
                V3D cur_fwd = recovered_rotation.col(0);
                V3D prior_fwd = prior_rotation.col(0);
                cur_fwd -= up_world * up_world.dot(cur_fwd);
                prior_fwd -= up_world * up_world.dot(prior_fwd);
                if (cur_fwd.norm() > 0.2 && prior_fwd.norm() > 0.2)
                {
                    cur_fwd.normalize();
                    prior_fwd.normalize();
                    const double yaw_delta = std::atan2(
                        up_world.dot(cur_fwd.cross(prior_fwd)),
                        std::clamp(cur_fwd.dot(prior_fwd), -1.0, 1.0));
                    if (std::isfinite(yaw_delta))
                    {
                        recovered_rotation =
                            Eigen::AngleAxisd(yaw_delta, up_world).toRotationMatrix() *
                            recovered_rotation;
                        yaw_correction_deg = yaw_delta * 57.29577951308232;
                    }
                }
            }
        }
        recovered.rot = recovered_rotation;
        recovered.pos = V3D(p.x, p.y, p.z);
        recovered.vel = V3D(v.x, v.y, v.z);
        kf.change_x(recovered);
        state_point = recovered;

        esekfom::esekf<state_ikfom, 12, input_ikfom>::cov covariance = kf.get_P();
        for (int i = 3; i <= 5; ++i)
            for (int j = 0; j < 23; ++j)
                if (i != j) covariance(i, j) = covariance(j, i) = 0.0;
        covariance(3, 3) = covariance(4, 4) = 0.04;
        covariance(5, 5) = 0.25;
        for (int i = 9; i <= 14; ++i)
            for (int j = 0; j < 23; ++j)
                if (i != j) covariance(i, j) = covariance(j, i) = 0.0;
        covariance(9, 9) = covariance(10, 10) = covariance(11, 11) = 4.0;
        covariance(12, 12) = covariance(13, 13) = covariance(14, 14) = 1.0;
        kf.change_P(covariance);
        // 不在此处直接解除可恢复故障：需连续健康配准确认（见 noteRecoveryHealth）
        stability_guard.recovery_fault_pending = true;
        stability_guard.recovery_healthy_frames = 0;
        // 姿态被重力先验重置后，不能把这次跳变计入姿态振荡/慢漂移检测
        stability_guard.resetAttitudeTravel();
        stability_guard.has_last_rot = false;
        // 恢复后延长保护窗，等待首帧姿态一致性验证通过再允许写图
        stability_guard.hold_until = std::max(stability_guard.hold_until, lidar_end_time + 0.5);
        ++recovery_attempt_seq_;
        RCLCPP_WARN(this->get_logger(),
            "[recovery] applied GPS position and gravity attitude: seq=%d attitude_error_deg=%.2f "
            "yaw_correction_deg=%.2f attitude_source=%s",
            recovery_attempt_seq_, attitude_error * 57.29577951308232,
            yaw_correction_deg, prior_attitude_trusted ? "prior" : "gravity_only");
        return true;
    }

    rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr pubLaserCloudFull_;
    rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr pubLaserCloudFull_body_;
    rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr pubLaserCloudEffect_;
    rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr pubLaserCloudMap_;
    rclcpp::Publisher<nav_msgs::msg::Odometry>::SharedPtr pubOdomAftMapped_;
    rclcpp::Publisher<std_msgs::msg::String>::SharedPtr pubSlamQuality_;
    rclcpp::Publisher<nav_msgs::msg::Path>::SharedPtr pubPath_;
    // M5 在线粗分发布（仅 live_seg.enable=true 时创建）
    rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr pubBridgeSegCloud_;
    rclcpp::Publisher<std_msgs::msg::String>::SharedPtr pubBridgeSegStats_;
    rclcpp::Subscription<sensor_msgs::msg::Imu>::SharedPtr sub_imu_;
    rclcpp::Subscription<sensor_msgs::msg::PointCloud2>::SharedPtr sub_pcl_pc_;
    rclcpp::Subscription<livox_ros_driver2::msg::CustomMsg>::SharedPtr sub_pcl_livox_;
    rclcpp::Subscription<std_msgs::msg::Bool>::SharedPtr sub_mapping_scan_usable_;
    rclcpp::Subscription<nav_msgs::msg::Odometry>::SharedPtr sub_recovery_prior_;
    std::mutex recovery_mutex_;
    nav_msgs::msg::Odometry recovery_prior_;
    double recovery_prior_stamp_ = 0.0;
    bool recovery_prior_valid_ = false;
    bool recovery_enabled_ = false;
    std::string recovery_prior_topic_ = "/slam/recovery_odometry";
    double recovery_max_prior_age_ = 0.5;
    double recovery_retry_interval_ = 1.0;
    int recovery_rebuild_after_failures_ = 2;
    bool recovery_waiting_valid_scan_ = false;
    double recovery_last_attempt_ = -1e9;
    int recovery_failed_attempts_ = 0;
    int recovery_attempt_seq_ = 0;
    bool recovery_needed_ = false;
    double last_valid_scan_time_ = -1e9;
    std::atomic<bool> mapping_scan_usable_{true};
    std::atomic<bool> mapping_gate_warned_{false};

    std::unique_ptr<tf2_ros::TransformBroadcaster> tf_broadcaster_;
    rclcpp::TimerBase::SharedPtr timer_;
    rclcpp::TimerBase::SharedPtr map_pub_timer_;
    rclcpp::Service<std_srvs::srv::Trigger>::SharedPtr map_save_srv_;

    bool effect_pub_en = false, map_pub_en = false;
    double slam_success_ema_ = 0.5;
    double last_slam_quality_pub_ = -1.0;
    int slam_reject_streak_ = 0;
    int effect_feat_num = 0, frame_num = 0;
    double deltaT, deltaR, aver_time_consu = 0, aver_time_icp = 0, aver_time_match = 0, aver_time_incre = 0, aver_time_solve = 0, aver_time_const_H_time = 0;
    bool flg_EKF_converged, EKF_stop_flg = 0;
    double epsi[23] = {0.001};

    FILE *fp;
    ofstream fout_pre, fout_out, fout_dbg;
};

// ============ 地面滤除（RANSAC 平面拟合）============
// 保留距拟合地面平面距离 >= dist_threshold 且 z >= plane_h + z_offset 的点
PointCloudXYZI::Ptr ground_removal(PointCloudXYZI::Ptr cloud,
                                   float dist_threshold,
                                   float z_offset,
                                   int n_iter,
                                   float low_ratio)
{
    PointCloudXYZI::Ptr out(new PointCloudXYZI());
    int n = cloud->points.size();
    if (n < 10)
        return cloud;

    // 取 z 最低 low_ratio 比例的点作为地面候选
    int low_count = std::max(10, (int)(n * low_ratio));
    std::vector<int> idx(n);
    for (int i = 0; i < n; i++) idx[i] = i;
    std::partial_sort(idx.begin(), idx.begin() + low_count, idx.end(),
        [&](int a, int b) { return cloud->points[a].z < cloud->points[b].z; });

    std::mt19937 rng(42);
    std::uniform_int_distribution<int> dist(0, low_count - 1);

    int best_inliers = -1;
    Eigen::Vector3f best_n(0, 0, 1);
    float best_d = 0;

    for (int it = 0; it < n_iter; it++)
    {
        int i0 = idx[dist(rng)], i1 = idx[dist(rng)], i2 = idx[dist(rng)];
        if (i0 == i1 || i0 == i2 || i1 == i2) continue;
        Eigen::Vector3f p1(cloud->points[i0].x, cloud->points[i0].y, cloud->points[i0].z);
        Eigen::Vector3f p2(cloud->points[i1].x, cloud->points[i1].y, cloud->points[i1].z);
        Eigen::Vector3f p3(cloud->points[i2].x, cloud->points[i2].y, cloud->points[i2].z);
        Eigen::Vector3f n_vec = (p2 - p1).cross(p3 - p1);
        if (n_vec.norm() < 1e-10f) continue;
        n_vec.normalize();
        if (std::fabs(n_vec(2)) < 0.3f) continue;   // 只接受近水平平面，避免发散地图里拟合出近垂直“地面”
        float d = -(n_vec.dot(p1));

        int inliers = 0;
        for (int i = 0; i < n; i++)
        {
            const auto &p = cloud->points[i];
            float dd = std::fabs(n_vec(0)*p.x + n_vec(1)*p.y + n_vec(2)*p.z + d);
            if (dd < dist_threshold) inliers++;
        }
        if (inliers > best_inliers)
        {
            best_inliers = inliers;
            best_n = n_vec;
            best_d = d;
        }
    }

    // 无有效近水平候选（地图退化）：回退为“最低点 20% 中位高度”的水平面
    if (best_inliers < 0)
        best_d = -cloud->points[idx[low_count / 2]].z;

    float plane_h = -best_d / (best_n(2) + 1e-12f);

    for (int i = 0; i < n; i++)
    {
        const auto &p = cloud->points[i];
        float dd = std::fabs(best_n(0)*p.x + best_n(1)*p.y + best_n(2)*p.z + best_d);
        if (dd >= dist_threshold && p.z >= plane_h + z_offset)
            out->points.push_back(p);
    }
    out->width = out->points.size();
    out->height = 1;
    out->is_dense = true;

    // 兜底：地面滤除后为空时直接返回原始点云，避免 writeBinary 抛 IOException 导致进程 abort
    if (out->points.empty())
    {
        std::cout << "[save] ground_removal: 0/" << n << " points kept (plane nz=" << best_n(2)
                  << " plane_h=" << plane_h << "), fallback to raw cloud" << std::endl;
        return cloud;
    }
    return out;
}

// ============ 运行归档目录与模型文件命名 ============
// 目录约定（与历史产物一致）: PCD/bridge<N>/   每次运行一个，N = 现有 bridgeN 最大序号 + 1
// 文件约定: bridge<N>/model_<MMDD>_<M>.pcd（滤地版）与 model_<MMDD>_ori_<M>.pcd（原版），
//           分割产物 part{i}_{type}.pcd / segmentation_preview.png 由分割环节写进同一目录
// 序号 M 在 PCD 全树中按同日期递归统计：历史模型分散在各 bridgeN 目录内，
// 只扫根目录会导致重号覆盖旧模型（此前已发生过一次覆盖事故）
static void scan_model_max_index(const string &dir, const string &prefix, int &max_n, int depth)
{
    if (depth > 4) return;
    DIR *dp = opendir(dir.c_str());
    if (dp == nullptr) return;
    struct dirent *entry;
    while ((entry = readdir(dp)) != nullptr)
    {
        string name = entry->d_name;
        if (name == "." || name == "..") continue;
        string full = dir + "/" + name;
        struct stat st;
        if (stat(full.c_str(), &st) != 0) continue;
        if (S_ISDIR(st.st_mode))
        {
            scan_model_max_index(full, prefix, max_n, depth + 1);
            continue;
        }
        if (name.rfind(prefix, 0) != 0 || name.size() <= prefix.size()) continue;
        string num = name.substr(prefix.size());
        if (num.rfind("ori_", 0) == 0)   // 原版序号
            num = num.substr(4);
        size_t dot = num.find(".pcd");
        if (dot != string::npos) num = num.substr(0, dot);
        if (!num.empty() && std::all_of(num.begin(), num.end(), ::isdigit))
            max_n = std::max(max_n, std::stoi(num));
    }
    closedir(dp);
}

void next_model_paths(const string &dir, string &save_path, string &ori_path)
{
    mkdir(dir.c_str(), 0755);  // 新克隆的仓库没有 PCD/，首次运行自动创建
    time_t now = time(nullptr);
    struct tm *tm_info = localtime(&now);
    char date[8];
    strftime(date, sizeof(date), "%m%d", tm_info);  // MMDD

    int max_n = 0;
    scan_model_max_index(dir, string("model_") + date + "_", max_n, 0);
    int n = max_n + 1;

    // 运行归档目录 bridge<N>：取根目录现有 bridgeN 的最大序号 + 1
    int max_bridge = 0;
    DIR *dp = opendir(dir.c_str());
    if (dp)
    {
        struct dirent *entry;
        while ((entry = readdir(dp)) != nullptr)
        {
            string name = entry->d_name;
            if (name.rfind("bridge", 0) != 0 || name.size() <= 6) continue;
            string num = name.substr(6);
            if (!num.empty() && std::all_of(num.begin(), num.end(), ::isdigit))
                max_bridge = std::max(max_bridge, std::stoi(num));
        }
        closedir(dp);
    }
    string run_dir = dir + "/bridge" + std::to_string(max_bridge + 1);
    if (mkdir(run_dir.c_str(), 0755) != 0 && errno != EEXIST)
    {
        cerr << "[save] 创建运行文件夹失败: " << run_dir << "，回退到 " << dir << endl;
        run_dir = dir;
    }
    save_path = run_dir + "/model_" + date + "_" + std::to_string(n) + ".pcd";
    ori_path  = run_dir + "/model_" + date + "_ori_" + std::to_string(n) + ".pcd";
}

int main(int argc, char** argv)
{
    // 单实例保护：避免重复启动导致两个建图进程同时累积/写 PCD（锁在进程退出时自动释放）
    int lock_fd = open("/tmp/fastlio_mapping.lock", O_CREAT | O_RDWR, 0666);
    if (lock_fd >= 0 && flock(lock_fd, LOCK_EX | LOCK_NB) != 0)
    {
        fprintf(stderr, "[stability] another fastlio_mapping instance is already running, abort.\n");
        return 1;
    }

    rclcpp::init(argc, argv);

    signal(SIGINT, SigHandle);

    rclcpp::spin(std::make_shared<LaserMappingNode>());

    if (rclcpp::ok())
        rclcpp::shutdown();
    /**************** save map ****************/
    /* 1. make sure you have enough memories
    /* 2. pcd save will largely influence the real-time performences **/
    if (pcl_wait_pub->size() > 0 && pcd_save_en)
    {
        // 保存目录取 map_file_path 所在目录
        string save_dir = "./";
        size_t slash = map_file_path.rfind('/');
        if (slash != string::npos)
            save_dir = map_file_path.substr(0, slash);

        pcl::PCDWriter pcd_writer;

        // 降采样版与原版共用同一序号（配对命名 model_MMDD_N + model_MMDD_ori_N）；
        // 目录为 PCD/bridge<N>/，分割产物（part{i}_{type}.pcd、预览图）同目录归档
        cout << "[stability] guard totals: gap=" << stability_guard.gap_count
             << " imu_hole=" << stability_guard.hole_count
             << " clamp=" << stability_guard.clamp_count
             << " large=" << stability_guard.large_count
             << " attitude=" << stability_guard.attitude_hold_count
             << " rejected=" << stability_guard.reject_count
             << " held_frames=" << stability_guard.hold_count << endl;
        string save_path, ori_save_path;
        next_model_paths(save_dir, save_path, ori_save_path);

        // 降采样版：地面滤除后保存
        PointCloudXYZI::Ptr save_cloud = ground_removal(pcl_wait_pub);
        bool ground_saved = false;
        if (!save_cloud->empty())
        {
            cout << "Map saved to " << save_path << " (" << save_cloud->size() << " points, ground removed)" << endl;
            pcd_writer.writeBinary(save_path, *save_cloud);
            ground_saved = true;
        }
        else
        {
            // 空点云时不再写盘/不再起精分，保证 ori 原版地图仍能保存
            cout << "[save] ground-removed cloud empty, skip segmented PCD (raw map still saved below)" << endl;
        }

        // 未降采样原版：原样保存（命名 model_MMDD_ori_N.pcd）
        if (pcl_wait_ori->points.size() > 0)
        {
            pcd_writer.writeBinary(ori_save_path, *pcl_wait_ori);
            cout << "Original map saved to " << ori_save_path << " (" << pcl_wait_ori->size() << " points)" << endl;
        }

        // M5 在线粗分结束段：必须等两个模型都落盘后再起 Python 精分——
        // 精分脚本会把两个模型就地覆盖为构件着色版，ori 未写完时着色会被跳过
        if (g_live_seg && ground_saved) g_live_seg->finalize(save_path, save_cloud);
    }

    // 地图保存完成后自动触发桥梁分割流程（无需人工操作）
    // 必须放到后台执行：分割耗时较长，同步阻塞会拖住进程退出，导致 ros2 launch 超时强杀
    // M5：live_seg 启用时由 finalize 内的 Python 精分接管，避免重复产出 bridgeN
    if (!g_live_seg)
    {
        const string seg_script = string(POINTCLOUD_TOOLS_DIR) + "/segmentation_cli.py";
        if (access(seg_script.c_str(), F_OK) == 0)
        {
            string cmd = string("nohup nice -n 19 python3 ") + seg_script + " > /tmp/seg_auto.log 2>&1 &";
            int ret = system(cmd.c_str());
            cout << "[auto] Bridge segmentation started in background (log: /tmp/seg_auto.log, exit=" << ret << ")" << endl;
        }
    }
    else
    {
        cout << "[auto] live_seg 已启用：结束段由 finalize 接管（产物与模型同目录 bridgeN/，日志 /tmp/seg_live_auto.log；未保存地图时无产物）" << endl;
    }

    if (runtime_pos_log)
    {
        vector<double> t, s_vec, s_vec2, s_vec3, s_vec4, s_vec5, s_vec6, s_vec7;    
        FILE *fp2;
        string log_dir = root_dir + "/Log/fast_lio_time_log.csv";
        fp2 = fopen(log_dir.c_str(),"w");
        fprintf(fp2,"time_stamp, total time, scan point size, incremental time, search time, delete size, delete time, tree size st, tree size end, add point size, preprocess time\n");
        for (int i = 0;i<time_log_counter; i++){
            fprintf(fp2,"%0.8f,%0.8f,%d,%0.8f,%0.8f,%d,%0.8f,%d,%d,%d,%0.8f\n",T1[i],s_plot[i],int(s_plot2[i]),s_plot3[i],s_plot4[i],int(s_plot5[i]),s_plot6[i],int(s_plot7[i]),int(s_plot8[i]), int(s_plot10[i]), s_plot11[i]);
            t.push_back(T1[i]);
            s_vec.push_back(s_plot9[i]);
            s_vec2.push_back(s_plot3[i] + s_plot6[i]);
            s_vec3.push_back(s_plot4[i]);
            s_vec5.push_back(s_plot[i]);
        }
        fclose(fp2);
    }

    return 0;
}
