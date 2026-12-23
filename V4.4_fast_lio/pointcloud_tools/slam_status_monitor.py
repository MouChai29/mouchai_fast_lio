#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""SLAM 系统状态监控（激光雷达 + FAST_LIO 实时可视化）

功能:
  - 激光雷达: 连接/话题自动发现、发布频率、消息时延、点数与无效点占比
  - SLAM 建图: fastlio_mapping 节点在线状态、进程 CPU/RSS、建图迭代帧率(/Odometry)、
    /cloud_registered 发布频率、位姿/速度/姿态
  - 建图质量: 点云发散与重影检测（高位点占比 / 基准直方图新层 / zmax 漂移 /
    位姿跳变 / 速度异常），并汇总 FAST_LIO [stability] 事件(/rosout)
  - 2s 定时刷新（可配置）、彩色终端面板、告警与排查指引、历史状态写日志

用法:
    source /opt/ros/humble/setup.bash
    python3 slam_status_monitor.py                        # 默认 2s 刷新
    python3 slam_status_monitor.py --interval 1.0         # 自定义刷新间隔
    python3 slam_status_monitor.py --log /tmp/slam.log    # 指定日志文件
    # 默认日志: ~/ws_ros2/src/pointcloud_tools/slam_status_monitor_log/slam_monitor_<时间>.log（目录自动创建）
    python3 slam_status_monitor.py --lidar-topic /livox/lidar --imu-topic /livox/imu
    # 另一终端: ros2 launch fast_lio mapping_simulation.launch.py

适配:
    - Livox MID360 (livox_ros_driver2): /livox/lidar (CustomMsg) + /livox/imu
    - 仿真(Gazebo): /points + /imu (FAST_LIO simulation.yaml)
    - 通用: Velodyne/Ouster/RoboSense 等 PointCloud2 话题自动发现, 可用 --xxx-topic 覆盖

依赖: 仅 Python 标准库 + ROS2 rclpy；不使用 numpy 或任何第三方包。
"""

import argparse
import json
import math
import os
import shutil
import struct
import sys
import textwrap
import time
from collections import deque
from datetime import datetime

# ---------- ROS2 导入（未 source 环境时仅影响运行，不影响 --help） ----------
ROS_IMPORT_ERROR = None
try:
    import rclpy
    from rclpy.node import Node
    from rclpy.parameter import Parameter
    from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
    from rclpy.executors import ExternalShutdownException
    from sensor_msgs.msg import PointCloud2, Imu
    from nav_msgs.msg import Odometry
    from std_msgs.msg import String as RosString
    from rcl_interfaces.msg import Log as RosLog  # ROS2 的 /rosout 类型（非 ROS1 rosgraph_msgs/Log）
except ImportError as exc:  # pragma: no cover - 环境缺失分支
    ROS_IMPORT_ERROR = exc
    Node = QoSProfile = ReliabilityPolicy = HistoryPolicy = ExternalShutdownException = None
    PointCloud2 = Imu = Odometry = RosString = RosLog = None

try:
    from rosidl_runtime_py.utilities import get_message as _get_message
except ImportError:  # pragma: no cover
    _get_message = None

VERSION = "1.1"
DEFAULT_LOG_DIR = os.path.expanduser("~/ws_ros2/src/pointcloud_tools/slam_status_monitor_log")

# ---------- 终端配色 ----------
_C = {"OK": "32", "WARN": "33", "ERR": "1;31", "INFO": "36", "NA": "90", "TITLE": "1;36", "DIM": "90"}
_SEV_ORDER = {"OK": 0, "INFO": 0, "NA": 1, "WARN": 2, "ERR": 3}


def paint(text, level, enabled):
    if not enabled or level not in _C:
        return text
    return "\033[%sm%s\033[0m" % (_C[level], text)


def worst_level(*levels):
    return max(levels, key=lambda lv: _SEV_ORDER.get(lv, 0))


def bullet(level):
    return {"OK": "●", "WARN": "▲", "ERR": "✖", "INFO": "◆", "NA": "○"}.get(level, "○")


# ---------- 话题候选（mid360 / 仿真 / 通用雷达） ----------
LIDAR_CANDIDATES = ["/livox/lidar", "/points", "/velodyne_points",
                    "/os_cloud_node/points", "/rslidar_points", "/hesai/points"]
IMU_CANDIDATES = ["/livox/imu", "/imu", "/imu/data", "/os_cloud_node/imu"]
CLOUD_EXCLUDE = {"/cloud_registered", "/cloud_registered_body", "/cloud_effected", "/Laser_map"}
PC2_TYPE = "sensor_msgs/msg/PointCloud2"
IMU_TYPE = "sensor_msgs/msg/Imu"
ODOM_TYPE = "nav_msgs/msg/Odometry"
STRING_TYPE = "std_msgs/msg/String"
CUSTOM_TYPES = ("livox_ros_driver2/msg/CustomMsg", "livox_ros_driver/msg/CustomMsg")

# ---------- 点云质量参数 ----------
Z_BIN_MIN, Z_BIN_MAX, Z_BIN = -20.0, 80.0, 0.5
ZBINS = int((Z_BIN_MAX - Z_BIN_MIN) / Z_BIN)
SAMPLE_MAX = 12000          # 每帧最多解析的点数（降采样抽样，控制 CPU）
BASE_NOVEL_EPS = 0.005      # 基准直方图占用阈值（低于该质量占比视为“空白层”）
Z_SPAN_MIN = 2.0            # 当前帧 z 范围小于该值视为点云塌缩，不计算 zmax 漂移

# FAST_LIO 状态事件（订阅 /rosout，捕获 [stability] 日志）
EVENT_PATTERNS = [
    ("rejected ICP update", "ERR", "ICP回滚"),
    ("IMU bias clamped", "WARN", "零偏限幅"),
    ("lidar scan gap", "WARN", "雷达断流"),
    ("IMU hole", "WARN", "IMU空洞"),
    ("large ICP correction accepted", "WARN", "大修正"),
    ("No point, skip this scan", "WARN", "空帧"),
    ("Large IMU Biases", "ERR", "零偏异常"),
    ("Map saved", "INFO", "地图保存"),
    ("Initialize the map kdtree", "INFO", "地图初始化"),
    ("geometric degeneracy detected", "WARN", "几何退化"),
    ("weak registration", "WARN", "配准弱"),
    ("hold map insertion", "WARN", "写图挂起"),
    ("No Effective Points", "ERR", "无有效点"),
    ("attitude inconsistent", "ERR", "姿态异常"),
    ("blocked by estimator fault", "ERR", "估计器故障锁存"),
]


def _parse_args(argv=None):
    p = argparse.ArgumentParser(
        prog="slam_status_monitor.py",
        description="SLAM 状态监控（激光雷达 + FAST_LIO）：频率/时延/点云有效性/"
                    "发散重影检测/进程与节点状态，彩色终端面板 + 日志",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    g = p.add_argument_group("刷新与日志")
    g.add_argument("--interval", type=float, default=2.0, help="刷新间隔（秒）")
    g.add_argument("--log", default="",
                   help="日志文件路径（默认 %s/slam_monitor_<时间>.log）" % DEFAULT_LOG_DIR)
    g.add_argument("--no-log", action="store_true", help="不写日志文件")
    g.add_argument("--duration", type=float, default=0.0, help="运行时长(秒)，0 表示一直运行（自测用）")
    g.add_argument("--no-color", action="store_true", help="关闭 ANSI 颜色")
    g.add_argument("--no-clear", action="store_true", help="不清屏（滚动输出，便于远程日志）")
    g.add_argument("--startup-grace", type=float, default=6.0,
                   help="启动宽限(秒)：等待话题/节点发现与首批数据，宽限内不报缺失类告警")
    g.add_argument("--sim-time", action="store_true", help="使用仿真时钟(use_sim_time)")

    g = p.add_argument_group("话题（留空自动发现）")
    g.add_argument("--lidar-topic", default="", help="雷达点云话题(PointCloud2 或 livox CustomMsg)")
    g.add_argument("--imu-topic", default="", help="IMU 话题")
    g.add_argument("--cloud-topic", default="/cloud_registered", help="FAST_LIO 世界系配准点云")
    g.add_argument("--map-topic", default="/Laser_map", help="FAST_LIO 1Hz 全图（map_en=false 时无输出）")
    g.add_argument("--odom-topic", default="/Odometry", help="FAST_LIO 里程计")
    g.add_argument("--slam-node", default="fastlio_mapping", help="SLAM 节点名(逗号分隔多个)")
    g.add_argument("--fusion-status-topic", default="/localization/status",
                   help="GPS/SLAM 融合状态 JSON 话题")
    g.add_argument("--fusion-timeout", type=float, default=3.0,
                   help="融合状态无更新判定(秒)")
    g.add_argument("--slam-quality-topic", default="/slam/quality",
                   help="FAST_LIO 内部质量 JSON 话题（退化/写图挂起/有效点/保护计数）")
    g.add_argument("--fused-odom-topic", default="/localization/fused_odom",
                   help="融合定位输出里程计（用于展示融合位姿并对比 SLAM 姿态）")

    g = p.add_argument_group("阈值")
    g.add_argument("--lidar-timeout", type=float, default=1.5, help="雷达无数据判定(秒)")
    g.add_argument("--imu-timeout", type=float, default=0.6, help="IMU 无数据判定(秒)")
    g.add_argument("--odom-timeout", type=float, default=1.5, help="Odometry 无数据判定(秒)")
    g.add_argument("--lidar-hz-warn", type=float, default=6.0, help="雷达频率告警下限(Hz)")
    g.add_argument("--imu-hz-warn", type=float, default=60.0, help="IMU 频率告警下限(Hz)")
    g.add_argument("--odom-hz-warn", type=float, default=6.0, help="建图迭代帧率告警下限(Hz)")
    g.add_argument("--latency-warn", type=float, default=0.3, help="话题时延告警(秒)")
    g.add_argument("--latency-err", type=float, default=1.0, help="话题时延异常(秒)")
    g.add_argument("--z-high", type=float, default=22.0,
                   help="高位点阈值(m)；桥面约18.4m，默认22m用于检出虚假高度层(重影)")
    g.add_argument("--high-warn", type=float, default=0.03, help="高位点占比告警阈值")
    g.add_argument("--high-err", type=float, default=0.10, help="高位点占比异常阈值")
    g.add_argument("--novel-warn", type=float, default=0.25, help="新层占比(重影)告警阈值")
    g.add_argument("--novel-err", type=float, default=0.30, help="新层占比(重影)异常阈值")
    g.add_argument("--baseline-frames", type=int, default=8, help="重影基准直方图采样帧数")
    g.add_argument("--zmax-drift-warn", type=float, default=3.0, help="zmax 相对基线漂移告警(m)")
    g.add_argument("--zmax-drift-err", type=float, default=6.0, help="zmax 相对基线漂移异常(m)")
    g.add_argument("--v-warn", type=float, default=4.0, help="水平速度告警(m/s)")
    g.add_argument("--vz-warn", type=float, default=1.5, help="垂直速度告警(m/s)")
    g.add_argument("--jump-dist", type=float, default=1.0, help="位姿跳变判定(m)")
    g.add_argument("--proc-match", default="fastlio_mapping", help="进程命令行匹配串")
    g.add_argument("--slam-eff-warn", type=float, default=60.0,
                   help="SLAM 有效匹配点告警下限（与 FAST_LIO weak registration 口径一致）")
    g.add_argument("--slam-ratio-warn", type=float, default=0.02,
                   help="SLAM 几何退化比例告警阈值（ratio 低于该值判退化）")
    g.add_argument("--slam-ratio-err", type=float, default=0.01,
                   help="SLAM 严重几何退化阈值（ratio 低于该值升 ERR）")
    g.add_argument("--att-diff-warn", type=float, default=10.0,
                   help="SLAM 姿态相对融合姿态的偏差告警阈值(度)")
    p.add_argument("--version", action="version", version="slam_status_monitor " + VERSION)
    return p.parse_args(argv)

class LogWriter:
    """历史状态持久化：每次刷新一行快照，另有告警/事件/恢复行。"""

    def __init__(self, path):
        self.path = path
        self.fh = open(path, "w", encoding="utf-8")

    def write(self, line):
        ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        self.fh.write("%s | %s\n" % (ts, line))
        self.fh.flush()

    def raw(self, line):
        self.fh.write(line + "\n")
        self.fh.flush()

    def close(self):
        try:
            self.fh.write("--- 监控结束 %s ---\n" % datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
            self.fh.close()
        except Exception:
            pass


class StreamStat:
    """通用话题流统计：频率(到达时间窗)、时延(头时间戳 vs 节点时钟)、最后到达时间。"""

    def __init__(self, role, topic=""):
        self.role = role
        self.topic = topic
        self.t_arrival = deque(maxlen=4000)
        self.count = 0
        self.last_arrival = None   # time.monotonic()
        self.last_arrival_wall = None  # 最后消息到达的墙钟时间(epoch 秒)
        self.last_stamp = None     # 消息头时间(秒)
        self.clock_invalid = False # 时间戳与时钟域不一致(仿真/未同步)
        # 断流可观测：当前断流起点/历史断流时长与次数
        self.gap_started = None    # 当前断流起点(monotonic，取断流前最后到达时间)
        self.gap_active = False
        self.gap_count = 0
        self.last_gap = None       # 最近一次已恢复断流的时长(秒)
        self.max_gap = 0.0
        self.last_gap_end_wall = None

    def on_msg(self, stamp_sec):
        now = time.monotonic()
        self.last_arrival_wall = time.time()
        self.t_arrival.append(now)
        self.count += 1
        self.last_arrival = now
        if stamp_sec is not None:
            self.last_stamp = stamp_sec

    def hz(self, win, now):
        while self.t_arrival and self.t_arrival[0] < now - win:
            self.t_arrival.popleft()
        if len(self.t_arrival) < 2:
            return None
        span = self.t_arrival[-1] - self.t_arrival[0]
        if span < 1.0:  # 采样不足 1s 不给频率
            return None
        return (len(self.t_arrival) - 1) / span

    def since_last(self, now):
        if self.last_arrival is None:
            return None
        return now - self.last_arrival

    def age(self, node_now):
        """消息时延 = 节点时钟 - 头时间戳；时钟域异常返回 None 并置位。"""
        if node_now is None or self.last_stamp is None or node_now <= 0.0:
            return None
        age = node_now - self.last_stamp
        if age < -0.5 or age > 300.0:
            self.clock_invalid = True
            return None
        self.clock_invalid = False
        return age


class QualityAnalyzer:
    """建图质量：点云发散/重影的在线启发式检测。

    - high_frac: z > z_high 的抽样点占比（虚假高度层/重影的直接指标）
    - novel_frac: 与早期基准 z 直方图相比的“新层质量占比”（重影=结构被重复投影）
    - zmax_drift: 当前 zmax 相对基准 zmax 的漂移（发散/重影导致竖向范围异常）
    """

    def __init__(self, args):
        self.args = args
        self.pending = []          # 基准校准阶段的归一化直方图
        self.baseline = [0.0] * ZBINS
        self.baseline_n = 0
        self.baseline_zmax = None
        self.last = None
        self.frames = 0

    def feed(self, zs, n_total, n_bad, n_sampled):
        """zs: 已过滤有限值的抽样 z 列表。"""
        if not zs:
            return
        hist = [0.0] * ZBINS
        zmin = zs[0]
        zmax = zs[0]
        above = 0
        n = len(zs)
        for z in zs:
            if z < zmin:
                zmin = z
            if z > zmax:
                zmax = z
            b = int((z - Z_BIN_MIN) / Z_BIN)
            if 0 <= b < ZBINS:
                hist[b] += 1.0
            if z > self.args.z_high:
                above += 1
        cur = [h / n for h in hist]
        high_frac = above / n
        novel = None
        if self.baseline_n >= max(1, self.args.baseline_frames):
            novel = 0.0
            for b in range(ZBINS):
                if self.baseline[b] < BASE_NOVEL_EPS:
                    novel += cur[b]
        else:
            self.pending.append(cur)
            self.baseline_n = len(self.pending)
            if self.baseline_n >= max(1, self.args.baseline_frames):
                for b in range(ZBINS):
                    self.baseline[b] = sum(h[b] for h in self.pending) / self.baseline_n
                self.baseline_zmax = zmax
        drift = None
        if self.baseline_zmax is not None and (zmax - zmin) >= Z_SPAN_MIN:
            drift = zmax - self.baseline_zmax
        self.frames += 1
        self.last = dict(n_total=n_total, n_bad=n_bad, n_sampled=n_sampled,
                         invalid=(n_bad / n_sampled if n_sampled else 0.0),
                         zmin=zmin, zmax=zmax, high_frac=high_frac,
                         novel=novel, drift=drift, calibrated=self.baseline_n >= max(1, self.args.baseline_frames),
                         progress="%d/%d" % (min(self.baseline_n, self.args.baseline_frames), self.args.baseline_frames))

def _ang_diff(a, b):
    """两角度的最小夹角(度)，处理 ±180 回绕。"""
    return abs((a - b + 180.0) % 360.0 - 180.0)


class OdomStat:
    """位姿/速度统计：位姿跳变与速度异常（发散的直接证据）。"""

    def __init__(self, jump_dist):
        self.jump_dist = jump_dist
        self.last_pos = None
        self.last_wall = None
        self.pos = None
        self.v = None
        self.vz = None
        self.roll = None
        self.pitch = None
        self.yaw = None
        self.jumps = deque(maxlen=200)  # 跳变发生的 monotonic 时间
        self.jump_total = 0

    def on_msg(self, pos, vel, quat, stamp_sec):
        wall = time.monotonic()
        self.pos = pos
        self.vel = vel
        self.v = math.sqrt(vel[0] ** 2 + vel[1] ** 2)
        self.vz = vel[2]
        w, x, y, z = quat
        self.roll = math.degrees(math.atan2(2.0 * (w * x + y * z), 1.0 - 2.0 * (x * x + y * y)))
        self.pitch = math.degrees(math.asin(max(-1.0, min(1.0, 2.0 * (w * y - z * x)))))
        self.yaw = math.degrees(math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z)))
        if self.last_pos is not None and self.last_wall is not None:
            dist = math.sqrt(sum((pos[i] - self.last_pos[i]) ** 2 for i in range(3)))
            if dist > self.jump_dist:
                self.jumps.append(wall)
                self.jump_total += 1
        self.last_pos = pos
        self.last_wall = wall

    def jumps_recent(self, now, win):
        while self.jumps and self.jumps[0] < now - win:
            self.jumps.popleft()
        return len(self.jumps)

# ---------- 故障排查指引（告警码 -> 建议） ----------
HINTS = {
    "LIDAR_TOPIC_MISSING": "检查 mid360 驱动是否启动(ros2 node list|grep livox)、网口/网段(默认192.168.1.1xx)、"
                           "ros2 topic list|grep -i lidar；仿真场景应有 /points",
    "LIDAR_NO_DATA": "话题存在但无消息：雷达未上电/网络丢包/驱动未出流；ros2 topic hz 复核；"
                      "订阅需 Best Effort QoS",
    "LIDAR_GAP": "断流：查看 FAST_LIO [stability] lidar scan gap；多为 CPU 过载或驱动阻塞；"
                  "先关 RViz/其他订阅端再复飞",
    "LIDAR_LOW_HZ": "帧率低于预期：检查 CPU 占用、RViz/监控订阅端反压、网络带宽；"
                     "mid360 正常 10Hz",
    "LIDAR_LATENCY": "时延偏大：驱动时间戳/系统时钟不同步；仿真用 --sim-time；"
                      "检查 PTP/时间同步",
    "LIDAR_INVALID": "无效点占比高：检查雷达脏污/遮挡、驱动点格式；全零点通常是解析或驱动异常",
    "IMU_TOPIC_MISSING": "mid360 内置 IMU 话题 /livox/imu；确认驱动 xfer_format 与 FAST_LIO imu_topic 一致",
    "IMU_NO_DATA": "IMU 无消息：驱动未发布/网络中断；ros2 topic hz /livox/imu 复核",
    "IMU_LOW_HZ": "IMU 频率低：mid360 通常 200Hz；检查网络/USB 带宽与驱动负载",
    "IMU_ACC_BAD": "|acc| 偏离 9.8：静止标定零偏；检查单位(g vs m/s^2)与安装坐标轴",
    "SLAM_NODE_MISSING": "fast_lio 未运行：ros2 launch fast_lio mapping_simulation.launch.py；"
                          "或用 --slam-node 指定节点名",
    "SLAM_PROC_MISSING": "节点存在但未找到进程：检查是否被 launch 包裹/重命名；--proc-match 调整",
    "ODOM_NO_DATA": "无 /Odometry：FAST_LIO 卡在 IMU 初始化(前0.1s)或点云无输入(No point)；"
                     "查看 [IMU] init 与雷达数据",
    "ODOM_LOW_HZ": "建图迭代帧率低：CPU 过载/ICP 迭代耗时；看 [perf] avg/frames；"
                    "可降 scan_line 或增大 point_filter_num",
    "CLOUD_NO_PUB": "Odometry 正常但无配准点云：scan_pub_en 或发布节流(PUBFRAME_PERIOD)；检查配置",
    "QUAL_HIGH_BAND": "高位点(疑似重影/虚假高度层)：核对 Log/mat_pre.txt 的 ba_z 与 state z 是否爬升；"
                       "断流后勿立即恢复飞行；存盘后核对 PCD zmax",
    "QUAL_NEW_LAYER": "出现新层(重影)：结构被按错误位姿重复投影；检查 ba/bg 是否被限幅、姿态是否失真；"
                       "悬停观测后重启建图",
    "QUAL_ZMAX_DRIFT": "点云竖向范围漂移：位姿发散/重影前兆；检查 [stability] 回滚与断流记录；"
                        "降低速度并悬停复观",
    "QUAL_DIVERGE": "位姿跳变/速度异常：ICP 误匹配或几何退化；检查场景几何(长直/单面)、外参、断流；"
                     "重启建图并减少订阅端负载",
    "EV_SCAN_GAP": "已发生雷达断流：保护窗口会短暂禁插图；持续出现需排查驱动/CPU/网络",
    "EV_REJECTED": "ICP 更新被保护回滚：单帧修正过大或零偏突变；若连续出现说明匹配持续异常，"
                    "应悬停并检查场景/外参",
    "EV_BIAS_CLAMP": "IMU 零偏被限幅：零偏曾超物理范围，多为断流/退化导致；检查 mat_pre ba/bg 曲线",
    "EV_LARGE_CORR": "存在较大 ICP 修正：接近回滚门限(0.5m/0.17rad)，关注是否发展为连续回滚",
    "EV_ZERO_BIAS": "FAST_LIO 报零偏过大：静止重新初始化 IMU，检查 IMU 安装与振动",
    "EV_DEGENERATE": "检测到几何退化(ratio<0.02)：单面/长直/远距离场景有效法向约束不足；"
                     "退化期间写图被暂缓，姿态与面内位移可能不可观",
    "EV_HOLD_MAP": "FAST_LIO 写图挂起：退化/保护窗/有效点少时暂不把扫描点写入地图，避免按错误位姿产生重影；"
                   "这是保护机制而非节点挂起",
    "EV_NO_EFF": "无有效匹配点：地图与当前视角/位姿已失配，后续帧会持续被拒；需飞回有结构场景重启节点恢复",
    "EV_WEAK_REG": "配准有效点偏少(eff<60)：单面几何或点云覆盖下降；持续存在会导致 eff 衰减直至跟踪丢失",
    "EV_ATT_INCON": "估计姿态与 IMU 不一致：姿态可能被退化/断流带偏，写图已暂缓；应悬停切 GPS 并检查退化记录",
    "SLAM_DEGENERATE": "几何退化（ratio/eig/eff 见面板）：退化并不等于节点挂起，FAST_LIO 仍输出里程计但会暂缓写图；"
                       "持续退化时姿态与面内位移不可观，融合保持 GPS 才安全；不要在本就退化的位置原地旋转/起飞",
    "SLAM_HOLD_MAP": "FAST_LIO 写图挂起(hold)：退化/保护窗/有效点少时不向地图加点以防重影；"
                     "RViz 的 /cloud_registered 仍为实时单帧配准点云；长时间 hold 会让地图停止更新、eff 衰减，"
                     "应回到结构化场景",
    "SLAM_WEAK_REG": "有效匹配点低于阈值：距结构过远/单面几何/地图覆盖不足；检查场景几何与点云质量",
    "SLAM_LOST": "SLAM 跟踪丢失：多由持续退化/输入断流后匹配耗尽导致，FAST_LIO 无重定位；"
                 "融合会切 GPS；需飞回有结构处重启节点恢复 SLAM",
    "SLAMQ_STALE": "未收到 /slam/quality：确认 FAST_LIO 已包含质量发布、话题名一致（可用 --slam-quality-topic）",
    "MAPPING_SUSPENDED": "建图模式挂起：SLAM 不可用时切 GPS 并暂停写图，SLAM 恢复后自动继续；"
                         "正常飞行模式(mapping_mode=false)不应出现此告警",
    "ATT_DIVERGENCE": "SLAM 姿态与融合姿态不一致：融合已冻结最后有效姿态（因 SLAM 退化/降级），"
                      "FAST_LIO 自身姿态可能被退化或断流带偏，导致 RViz 点云看起来歪斜；"
                      "以融合输出/飞控为准，检查几何退化与断流事件",
    "ZERO_POSE": "融合输出为无效/零位姿：检查重锚定(reanchor)与后端 reset 路径；"
                 "零位姿会被 PX4 EKF 当作原点位置，严禁发布",
    "CLOUD_STALE": "Odometry 仍在发布但配准点云停发：配准结果被拒/无有效点未出图；"
                   "核对 /slam/quality 与 [stability] 日志",
}

_NODE_BASE = Node if Node is not None else object


class SlamMonitor(_NODE_BASE):
    """rclpy 监控节点：订阅雷达/IMU/里程计/配准点云/rosout 并定时评估渲染。"""

    def __init__(self, args):
        super().__init__("slam_status_monitor",
                         parameter_overrides=[Parameter("use_sim_time", value=args.sim_time)])
        self.args = args
        self.color = (not args.no_color) and sys.stdout.isatty()
        self.qos = QoSProfile(depth=5,
                              reliability=ReliabilityPolicy.BEST_EFFORT,
                              history=HistoryPolicy.KEEP_LAST)
        # 数据流统计
        self.lidar = StreamStat("雷达", args.lidar_topic)
        self.imu = StreamStat("IMU", args.imu_topic)
        self.cloud = StreamStat("配准点云", args.cloud_topic)
        self.mapstat = StreamStat("全图", args.map_topic)
        self.odom = StreamStat("里程计", args.odom_topic)
        self.odil = OdomStat(args.jump_dist)
        self.fused = StreamStat("融合里程计", args.fused_odom_topic)
        self.fusedil = OdomStat(1e9)
        #region debug-point recovery-prior-observation
        self.recovery = StreamStat("重定位先验", "/slam/recovery_odometry")
        self.recoveryil = OdomStat(1e9)
        #endregion debug-point recovery-prior-observation
        self.qa = QualityAnalyzer(args)
        # FAST_LIO 内部质量（/slam/quality JSON）
        self.slamq = None
        self.slamq_rx = None
        # 订阅状态
        self.subs = {}
        self.lidar_kind = None       # pc2 / custom
        self.lidar_info = None       # dict(n_total, bad_frac, zmin, zmax)
        self.acc = None              # |acc| 滑动平均
        self.detect_note = ""
        # 融合状态（GPS/SLAM 源切换）
        self.fusion_status = None
        self.fusion_status_rx = None
        self.fusion_last_selected = None
        self._fusion_switch_key = None
        self.fusion_last_switch = None
        self.fusion_last_switch_rx = None
        # 融合诊断事件去抖状态（仅状态变化时写日志，避免刷屏）
        self._align_key = None
        self._consistency_key = None
        self._reset_seq_prev = None
        self._gps_flags_prev = None
        self._fallback_prev = None
        self.rosout_sub = self.create_subscription(RosLog, "/rosout", self.on_rosout, self.qos)
        # 事件与告警
        self.events = deque(maxlen=600)
        self.ev_last_log = {}
        self.active = {}
        self._pending = {}           # 连续越界次数（去抖后才 ALERT）
        self._absent = {}            # 连续恢复正常次数（去抖后才 CLEAR）
        # 进程状态
        self.pid = None
        self.cpu = None
        self.rss_mb = None
        self._cpu_prev = None
        # 运行信息
        self.started_wall = time.monotonic()
        self.started_at = datetime.now()
        self.tick_no = 0
        self.slam_nodes = [s.strip() for s in args.slam_node.split(",") if s.strip()]
        if "fastlio_mapping" in self.slam_nodes:
            for alias in ("laser_mapping", "laserMapping"):
                if alias not in self.slam_nodes:
                    self.slam_nodes.append(alias)
        self.log = LogWriter(args.log_path) if args.log_path else None
        if self.log:
            self.log.raw("# SLAM 状态监控 v%s  启动 %s" %
                         (VERSION, self.started_at.strftime("%Y-%m-%d %H:%M:%S")))
            self.log.raw("# interval=%.1fs lidar=%s imu=%s cloud=%s map=%s odom=%s z_high=%.1fm log=%s"
                         % (args.interval, args.lidar_topic or "auto", args.imu_topic or "auto",
                            args.cloud_topic, args.map_topic, args.odom_topic, args.z_high, args.log_path))
            self.log.raw("# slamq=%s fused_odom=%s fusion_status=%s"
                         % (args.slam_quality_topic, args.fused_odom_topic, args.fusion_status_topic))

    # ---------- 话题发现与订阅 ----------
    def _detect(self, override, candidates, accept, table, exclude=()):
        if override:
            types = table.get(override)
            if types:
                for t in types:
                    if t in accept:
                        return override, t
                self.detect_note = "指定话题类型不支持: %s" % ",".join(types)
                return None, None
            return None, None
        for c in candidates:
            if c in table:
                for t in sorted(table[c]):
                    if t in accept:
                        return c, t
        for name, types in table.items():
            if name in exclude:
                continue
            low = name.lower()
            if not any(k in low for k in ("lidar", "points", "cloud", "scan")):
                continue
            for t in types:
                if t in accept:
                    return name, t
        return None, None

    def _ensure_subs(self):
        table = {n: set(t) for n, t in self.get_topic_names_and_types()}
        if "lidar" not in self.subs:
            topic, typ = self._detect(self.args.lidar_topic, LIDAR_CANDIDATES,
                                      {PC2_TYPE} | set(CUSTOM_TYPES), table, CLOUD_EXCLUDE)
            if topic and typ:
                if typ == PC2_TYPE:
                    self.subs["lidar"] = self.create_subscription(
                        PointCloud2, topic, self.on_lidar_cloud, self.qos)
                    self.lidar_kind = "pc2"
                elif _get_message is not None:
                    try:
                        cls = _get_message(typ)
                        self.subs["lidar"] = self.create_subscription(
                            cls, topic, self.on_lidar_custom, self.qos)
                        self.lidar_kind = "custom"
                    except Exception as exc:  # 驱动消息包不可导入
                        self.detect_note = "无法加载消息类型 %s: %s" % (typ, exc)
                if "lidar" in self.subs:  # 订阅成功才记录话题，避免失败时每拍重复写日志
                    self.lidar.topic = topic
                    self._log_topic("lidar", topic, typ)
        if "imu" not in self.subs:
            topic, typ = self._detect(self.args.imu_topic, IMU_CANDIDATES, {IMU_TYPE}, table)
            if topic:
                self.subs["imu"] = self.create_subscription(Imu, topic, self.on_imu, self.qos)
                self.imu.topic = topic
                self._log_topic("imu", topic, typ)
        if "cloud" not in self.subs:
            topic, typ = self._detect(self.args.cloud_topic, [self.args.cloud_topic], {PC2_TYPE}, table)
            if topic:
                self.subs["cloud"] = self.create_subscription(
                    PointCloud2, topic, self.on_cloud, self.qos)
                self.cloud.topic = topic
                self._log_topic("cloud", topic, typ)
        if "map" not in self.subs:
            topic, typ = self._detect(self.args.map_topic, [self.args.map_topic], {PC2_TYPE}, table)
            if topic:
                self.subs["map"] = self.create_subscription(
                    PointCloud2, topic, self.on_map, self.qos)
                self.mapstat.topic = topic
        if "odom" not in self.subs:
            topic, typ = self._detect(self.args.odom_topic, [self.args.odom_topic], {ODOM_TYPE}, table)
            if topic:
                self.subs["odom"] = self.create_subscription(
                    Odometry, topic, self.on_odom, self.qos)
                self.odom.topic = topic
        if "fused" not in self.subs:
            topic, typ = self._detect(self.args.fused_odom_topic,
                                      [self.args.fused_odom_topic], {ODOM_TYPE}, table)
            if topic:
                self.subs["fused"] = self.create_subscription(
                    Odometry, topic, self.on_fused_odom, self.qos)
                self.fused.topic = topic
                self._log_topic("fused", topic, typ)
        #region debug-point recovery-prior-observation
        if "recovery" not in self.subs:
            topic = "/slam/recovery_odometry"
            typ = table.get(topic)
            if typ and ODOM_TYPE in typ:
                self.subs["recovery"] = self.create_subscription(
                    Odometry, topic, self.on_recovery_odometry, self.qos)
                self._log_topic("recovery", topic, ODOM_TYPE)
        #endregion debug-point recovery-prior-observation
        if "slamq" not in self.subs:
            topic = self.args.slam_quality_topic
            typ = table.get(topic)
            if typ and STRING_TYPE in typ:
                self.subs["slamq"] = self.create_subscription(
                    RosString, topic, self.on_slam_quality, self.qos)
                self._log_topic("slamq", topic, STRING_TYPE)
        if "fusion" not in self.subs:
            topic = self.args.fusion_status_topic
            typ = table.get(topic)
            if typ and STRING_TYPE in typ:
                self.subs["fusion"] = self.create_subscription(
                    RosString, topic, self.on_fusion_status, self.qos)
                self._log_topic("fusion", topic, STRING_TYPE)

    def _log_topic(self, key, topic, typ):
        if self.log:
            self.log.write("[TOPIC] %s=%s (%s)" % (key, topic, typ))

    # ---------- 消息解析 ----------
    @staticmethod
    def _stamp_sec(header):
        try:
            return float(header.stamp.sec) + float(header.stamp.nanosec) * 1e-9
        except Exception:
            return None

    @staticmethod
    def _parse_pc2(msg):
        offs = {}
        for f in msg.fields:
            offs[f.name] = f.offset
        if not all(k in offs for k in ("x", "y", "z")):
            return None
        n = int(msg.width) * int(msg.height)
        step = int(msg.point_step)
        if n <= 0 or step <= 0:
            return None
        data = msg.data
        length = len(data)
        fmt = (">" if msg.is_bigendian else "<") + "f"
        stride = max(1, n // SAMPLE_MAX)
        zs = []
        nbad = 0
        ns = 0
        zmin = float("inf")
        zmax = float("-inf")
        for i in range(0, n, stride):
            base = i * step
            if base + max(offs["x"], offs["y"], offs["z"]) + 4 > length:
                break
            x = struct.unpack_from(fmt, data, base + offs["x"])[0]
            y = struct.unpack_from(fmt, data, base + offs["y"])[0]
            z = struct.unpack_from(fmt, data, base + offs["z"])[0]
            ns += 1
            if not (math.isfinite(x) and math.isfinite(y) and math.isfinite(z)):
                nbad += 1
                continue
            if x == 0.0 and y == 0.0 and z == 0.0:
                nbad += 1
                continue
            zs.append(z)
            if z < zmin:
                zmin = z
            if z > zmax:
                zmax = z
        if not zs:
            return None
        return dict(n_total=n, n_sample=ns, n_bad=nbad, zs=zs, zmin=zmin, zmax=zmax)

    @staticmethod
    def _parse_custom(msg):
        n = int(getattr(msg, "point_num", 0))
        pts = getattr(msg, "points", None)
        if n <= 0 or pts is None:
            return None
        if len(pts) < n:
            n = len(pts)
        stride = max(1, n // SAMPLE_MAX)
        zs = []
        nbad = 0
        ns = 0
        zmin = float("inf")
        zmax = float("-inf")
        for i in range(0, n, stride):
            p = pts[i]
            x = float(p.x)
            y = float(p.y)
            z = float(p.z)
            ns += 1
            if not (math.isfinite(x) and math.isfinite(y) and math.isfinite(z)):
                nbad += 1
                continue
            if x == 0.0 and y == 0.0 and z == 0.0:
                nbad += 1
                continue
            zs.append(z)
            if z < zmin:
                zmin = z
            if z > zmax:
                zmax = z
        if not zs:
            return None
        return dict(n_total=n, n_sample=ns, n_bad=nbad, zs=zs, zmin=zmin, zmax=zmax)

    # ---------- 订阅回调 ----------
    def on_lidar_cloud(self, msg):
        self.lidar.on_msg(self._stamp_sec(msg.header))
        parsed = self._parse_pc2(msg)
        if parsed:
            self.lidar_info = dict(n_total=parsed["n_total"],
                                   bad_frac=parsed["n_bad"] / max(1, parsed["n_sample"]),
                                   zmin=parsed["zmin"], zmax=parsed["zmax"])

    def on_lidar_custom(self, msg):
        self.lidar.on_msg(self._stamp_sec(msg.header))
        parsed = self._parse_custom(msg)
        if parsed:
            self.lidar_info = dict(n_total=parsed["n_total"],
                                   bad_frac=parsed["n_bad"] / max(1, parsed["n_sample"]),
                                   zmin=parsed["zmin"], zmax=parsed["zmax"])

    def on_imu(self, msg):
        self.imu.on_msg(self._stamp_sec(msg.header))
        a = msg.linear_acceleration
        norm = math.sqrt(a.x * a.x + a.y * a.y + a.z * a.z)
        if math.isfinite(norm):
            self.acc = norm if self.acc is None else (0.8 * self.acc + 0.2 * norm)

    def on_odom(self, msg):
        stamp = self._stamp_sec(msg.header)
        self.odom.on_msg(stamp)
        p = msg.pose.pose
        v = msg.twist.twist.linear
        q = p.orientation
        self.odil.on_msg((p.position.x, p.position.y, p.position.z),
                         (v.x, v.y, v.z), (q.w, q.x, q.y, q.z), stamp)

    def on_fused_odom(self, msg):
        stamp = self._stamp_sec(msg.header)
        self.fused.on_msg(stamp)
        p = msg.pose.pose
        v = msg.twist.twist.linear
        q = p.orientation
        self.fusedil.on_msg((p.position.x, p.position.y, p.position.z),
                            (v.x, v.y, v.z), (q.w, q.x, q.y, q.z), stamp)

    #region debug-point recovery-prior-observation
    def on_recovery_odometry(self, msg):
        stamp = self._stamp_sec(msg.header)
        self.recovery.on_msg(stamp)
        p = msg.pose.pose
        v = msg.twist.twist.linear
        q = p.orientation
        self.recoveryil.on_msg((p.position.x, p.position.y, p.position.z),
                               (v.x, v.y, v.z), (q.w, q.x, q.y, q.z), stamp)
        if self.log:
            self.log.write("[RECOVERY_PRIOR] stamp=%.9f pos=%s vel=%s quat=%s" % (
                stamp, json.dumps([p.position.x, p.position.y, p.position.z]),
                json.dumps([v.x, v.y, v.z]),
                json.dumps([q.w, q.x, q.y, q.z])))

    #endregion debug-point recovery-prior-observation
    def on_slam_quality(self, msg):
        try:
            data = json.loads(msg.data)
        except (TypeError, ValueError):
            return
        if not isinstance(data, dict):
            return
        self.slamq = data
        self.slamq_rx = time.monotonic()

    def on_cloud(self, msg):
        self.cloud.on_msg(self._stamp_sec(msg.header))
        parsed = self._parse_pc2(msg)
        if parsed:
            self.qa.feed(parsed["zs"], parsed["n_total"], parsed["n_bad"], parsed["n_sample"])

    def on_map(self, msg):
        self.mapstat.on_msg(self._stamp_sec(msg.header))

    def on_fusion_status(self, msg):
        try:
            data = json.loads(msg.data)
        except (TypeError, ValueError):
            return
        if not isinstance(data, dict):
            return
        now = time.monotonic()
        self.fusion_status = data
        self.fusion_status_rx = now
        selected = data.get("selected_source")
        if self.fusion_last_selected is not None and selected != self.fusion_last_selected:
            if self.log:
                self.log.write("[SWITCH] 定位源 %s→%s 原因: %s" % (
                    self.fusion_last_selected, selected, data.get("reason", "")))
                #region debug-point transition-observation
                self.log.write("[TRANSITION_OBSERVED] selected=%s output=%s observed=%s" % (
                    selected, json.dumps(data.get("output", {})),
                    json.dumps(data.get("observed", {}))))
                #endregion debug-point transition-observation
        self.fusion_last_selected = selected
        ls = data.get("last_switch")
        if isinstance(ls, dict):
            key = (ls.get("stamp"), ls.get("from"), ls.get("to"), ls.get("reason"))
            if key != self._fusion_switch_key:
                self._fusion_switch_key = key
                self.fusion_last_switch = ls
                self.fusion_last_switch_rx = now
        if self.log:
            self._log_fusion_events(data)

    def _log_fusion_events(self, data):
        """将融合诊断中的关键状态变化写为独立事件行（对齐/一致性门控/重锚定/GPS重捕获）。"""
        obs = data.get("observed") if isinstance(data.get("observed"), dict) else {}
        reset_seq = data.get("position_reset_seq")
        if reset_seq != self._reset_seq_prev:
            self.log.write("[REANCHOR] reset_seq %s→%s src=%s sel=%s reason=%s" % (
                self._reset_seq_prev, reset_seq, data.get("source", "?"),
                data.get("selected_source", "?"), data.get("reason", "-")))
            self._reset_seq_prev = reset_seq
        align = data.get("alignment")
        if isinstance(align, dict):
            key = (bool(align.get("enabled")), bool(align.get("calibrated")),
                   align.get("reason"))
            if key != self._align_key:
                self._align_key = key
                self.log.write(
                    "[ALIGN] enabled=%d calibrated=%d yaw_deg=%s offset=%s pairs=%s "
                    "baseline=%s residual=%s yaw_conf=%s reason=%s" % (
                        key[0], key[1], align.get("yaw_deg"),
                        json.dumps(align.get("offset")),
                        align.get("pairs"), align.get("baseline"),
                        align.get("residual"), align.get("yaw_confidence"),
                        align.get("reason", "-")))
        cons = data.get("consistency")
        if isinstance(cons, dict):
            key = (bool(cons.get("enabled")), bool(cons.get("gated")),
                   bool(cons.get("gate_active")), cons.get("reason"))
            if key != self._consistency_key:
                self._consistency_key = key
                self.log.write(
                    "[CONSISTENCY] enabled=%d gated=%d gate_active=%d residual=%s "
                    "max=%s release=%s reason=%s" % (
                        key[0], key[1], key[2], cons.get("residual"),
                        cons.get("max_residual"), cons.get("release_residual"),
                        cons.get("reason", "-")))
        fallback = bool(data.get("slam_uncalibrated_fallback"))
        if fallback != self._fallback_prev:
            if self._fallback_prev is not None or fallback:
                self.log.write("[FALLBACK] slam_uncalibrated_fallback=%d" % fallback)
            self._fallback_prev = fallback
        gps_flags = (bool(obs.get("gps_jump_rejected")),
                     bool(obs.get("gps_reacquire_started")))
        if gps_flags != self._gps_flags_prev:
            if self._gps_flags_prev is not None or any(gps_flags):
                self.log.write(
                    "[GPS] jump_rejected=%d jump_dist=%s reacquire=%d samples=%s "
                    "fix=%s vel=%s" % (
                        gps_flags[0], obs.get("gps_jump_distance"),
                        gps_flags[1], obs.get("gps_reacquire_samples"),
                        json.dumps(obs.get("gps_position")),
                        json.dumps(obs.get("gps_velocity"))))
            self._gps_flags_prev = gps_flags

    def on_rosout(self, msg):
        text = msg.msg or ""
        low = text.lower()
        for kw, sev, cat in EVENT_PATTERNS:
            if kw.lower() in low:
                self.events.append(dict(t=time.monotonic(), cat=cat, sev=sev,
                                        text=text[:200], node=msg.name or ""))
                if sev in ("WARN", "ERR") and self.log:
                    last = self.ev_last_log.get(cat, -10.0)
                    if time.monotonic() - last >= 1.0:
                        self.ev_last_log[cat] = time.monotonic()
                        self.log.write("[EVENT][%s][%s] %s: %s" % (sev, cat, msg.name, text[:160]))
                break

    # ---------- SLAM 进程 ----------
    def _find_proc(self):
        try:
            entries = os.listdir("/proc")
        except OSError:
            return None
        for pid_s in entries:
            if not pid_s.isdigit():
                continue
            try:
                with open("/proc/%s/cmdline" % pid_s, "rb") as fh:
                    cmd = fh.read().replace(b"\x00", b" ").decode("utf-8", "ignore")
            except OSError:
                continue
            if self.args.proc_match in cmd and "slam_status_monitor" not in cmd:
                return int(pid_s)
        return None

    def _read_proc(self, now):
        if self.pid is None or not os.path.isdir("/proc/%d" % self.pid):
            self.pid = self._find_proc()
            self._cpu_prev = None
            self.cpu = None
            self.rss_mb = None
            if self.pid is None:
                return
        try:
            with open("/proc/%d/stat" % self.pid, "r") as fh:
                stat = fh.read()
            rest = stat.rsplit(")", 1)[1].split()
            total_ticks = int(rest[11]) + int(rest[12])
            if self._cpu_prev is not None:
                d_wall = max(1e-6, now - self._cpu_prev[0])
                d_ticks = total_ticks - self._cpu_prev[1]
                self.cpu = 100.0 * d_ticks / (d_wall * os.sysconf("SC_CLK_TCK"))
            self._cpu_prev = (now, total_ticks)
            with open("/proc/%d/statm" % self.pid, "r") as fh:
                rss_pages = int(fh.read().split()[1])
            self.rss_mb = rss_pages * os.sysconf("SC_PAGE_SIZE") / 1e6
        except (OSError, IndexError, ValueError):
            self.pid = None

    # ---------- 周期评估 ----------
    def _eval_stream(self, st, timeout, hz_warn, node_now, win, grace=False):
        now = time.monotonic()
        hz = st.hz(win, now)
        since = st.since_last(now)
        age = st.age(node_now)
        # 断流检测与恢复统计：记录断流开始/持续时长/最大时长/最后消息墙钟时间
        if since is not None:
            if since > timeout:
                if st.gap_started is None:
                    st.gap_started = st.last_arrival
                    st.gap_count += 1
                st.gap_active = True
            elif st.gap_started is not None:
                dur = max(0.0, st.last_arrival - st.gap_started)
                st.last_gap = dur
                st.max_gap = max(st.max_gap, dur)
                st.last_gap_end_wall = st.last_arrival_wall
                st.gap_started = None
                st.gap_active = False
        level, notes = "OK", []
        lat_bad = False
        if not st.topic:
            level, notes = ("NA", ["等待话题发现"]) if grace else ("ERR", ["未发现话题"])
        elif st.count == 0:
            level, notes = ("NA", ["等待数据"]) if grace else ("ERR", ["无数据"])
        else:
            if since is not None and since > timeout:
                level = worst_level(level, "ERR")
                notes.append("断流 %.1fs" % since)
            if hz is not None and hz < hz_warn:
                level = worst_level(level, "WARN")
                notes.append("频率 %.1f < %.1f Hz" % (hz, hz_warn))
            if age is not None:
                if age > self.args.latency_err:
                    level = worst_level(level, "ERR")
                    notes.append("时延 %.2fs" % age)
                    lat_bad = True
                elif age > self.args.latency_warn:
                    level = worst_level(level, "WARN")
                    notes.append("时延 %.2fs" % age)
                    lat_bad = True
            elif st.clock_invalid:
                notes.append("时钟域不一致(时延不可用, 可加 --sim-time)")
        return dict(level=level, hz=hz, age=age, since=since, notes=notes, lat_bad=lat_bad,
                    gap_active=st.gap_active, gap_count=st.gap_count,
                    gap_last=st.last_gap, gap_max=st.max_gap,
                    gap_end_wall=st.last_gap_end_wall,
                    last_msg_wall=st.last_arrival_wall)

    def _eval_fusion(self, now):
        if self.fusion_status is None:
            return dict(available=False, level="NA", age=None, notes=[],
                        st={}, gps={}, slam={}, weights={}, mapping={},
                        alignment={}, consistency={},
                        last_switch=None, last_switch_age=None)
        age = None if self.fusion_status_rx is None else now - self.fusion_status_rx
        st = self.fusion_status
        gps = st.get("gps") if isinstance(st.get("gps"), dict) else {}
        slam = st.get("slam") if isinstance(st.get("slam"), dict) else {}
        weights = st.get("weights") if isinstance(st.get("weights"), dict) else {}
        mapping = st.get("mapping") if isinstance(st.get("mapping"), dict) else {}
        alignment = st.get("alignment") if isinstance(st.get("alignment"), dict) else {}
        consistency = st.get("consistency") if isinstance(st.get("consistency"), dict) else {}
        level, notes = "OK", []
        if age is not None and age > self.args.fusion_timeout:
            level = worst_level(level, "WARN")
            notes.append("状态停更 %.1fs" % age)
        if st.get("hold") or st.get("source") == "HOLD":
            level = worst_level(level, "WARN")
            notes.append("HOLD")
        if st.get("source") == "NONE":
            level = worst_level(level, "ERR")
            notes.append("无效/零位姿")
        ls_age = None
        if self.fusion_last_switch_rx is not None:
            ls_age = now - self.fusion_last_switch_rx
        return dict(available=True, level=level, age=age, notes=notes, st=st,
                    gps=gps, slam=slam, weights=weights, mapping=mapping,
                    alignment=alignment, consistency=consistency,
                    last_switch=self.fusion_last_switch,
                    last_switch_age=ls_age)

    def _eval_slamq(self, now):
        """解析 /slam/quality：FAST_LIO 内部退化/写图挂起/有效点/保护计数。"""
        out = dict(available=False, age=None, stale=False, state="?",
                   verdict="", eff=None, matched=None, track=None,
                   degenerate=False, holding=False, ratio=None,
                   min_eig=None, max_eig=None, residual=None,
                   novel_frac=None, zmax_drift=None,
                   guard={}, hold_reason="", estimator_fault=False,
                   estimator_fault_reason="")
        if self.slamq is None:
            return out
        data = self.slamq

        def num(key):
            try:
                return float(data.get(key))
            except (TypeError, ValueError):
                return None

        def integer(key):
            try:
                return int(data.get(key))
            except (TypeError, ValueError):
                return None

        age = None if self.slamq_rx is None else now - self.slamq_rx
        eff = integer("effective_features")
        matched = integer("features_matched")
        ratio = num("degeneracy_ratio")
        degenerate = bool(data.get("degenerate"))
        if ratio is not None and (eff is None or eff >= 30) \
                and ratio < self.args.slam_ratio_warn:
            degenerate = True
        holding = bool(data.get("holding"))
        guard_raw = data.get("guard") if isinstance(data.get("guard"), dict) else {}
        guard = {k: int(guard_raw.get(k) or 0) for k in
                 ("gap_count", "hole_count", "reject_count", "large_count",
                  "clamp_count", "degenerate_count", "hold_count")}
        estimator_fault = bool(data.get("estimator_fault"))
        estimator_fault_reason = data.get("estimator_fault_reason", "")
        # /slam/quality 的 novel_frac（<0 表示未校准）与 zmax_drift 与融合门控同源
        novel_raw = num("novel_frac")
        novel_frac = novel_raw if novel_raw is not None and novel_raw >= 0.0 else None
        zmax_drift = num("zmax_drift")
        hold_reason = ""
        if holding:
            if estimator_fault:
                hold_reason = "估计器故障锁存：%s；需落地检查并重启" % estimator_fault_reason
            elif degenerate:
                hold_reason = "几何退化"
            elif eff is not None and eff < self.args.slam_eff_warn:
                hold_reason = "有效点少"
            else:
                hold_reason = "保护窗"
        out.update(
            available=True, age=age,
            stale=(age is not None and age > self.args.fusion_timeout),
            state=data.get("relocalization_state", "?"),
            verdict=data.get("verdict", ""),
            eff=eff, matched=matched, track=num("tracking_success_rate"),
            degenerate=degenerate, holding=holding, ratio=ratio,
            min_eig=num("min_eig"), max_eig=num("max_eig"),
            residual=num("mean_residual"), guard=guard,
            novel_frac=novel_frac, zmax_drift=zmax_drift,
            hold_reason=hold_reason, estimator_fault=estimator_fault,
            estimator_fault_reason=estimator_fault_reason)
        return out

    def _eval_att_diff(self, odom_alive, fused_alive):
        """SLAM 与融合姿态倾角差(度)：融合系由 SLAM 系仅绕 z 偏航旋转得到，
        健康时两者 roll/pitch 应一致；不一致说明融合冻结姿态而 SLAM 姿态已被带偏。"""
        if not (odom_alive and fused_alive):
            return None
        if self.odil.roll is None or self.fusedil.roll is None:
            return None
        droll = _ang_diff(self.odil.roll, self.fusedil.roll)
        dpitch = _ang_diff(self.odil.pitch, self.fusedil.pitch)
        return dict(mag=math.hypot(droll, dpitch), roll=droll, pitch=dpitch)

    def _eval_yaw_diff(self, odom_alive, fused_alive):
        """原始 SLAM 与融合输出(ENU)的偏航差(度)，对应在线对齐估计的 yaw offset。"""
        if not (odom_alive and fused_alive):
            return None
        if self.odil.yaw is None or self.fusedil.yaw is None:
            return None
        return (self.odil.yaw - self.fusedil.yaw + 180.0) % 360.0 - 180.0

    def refresh(self):
        self.tick_no += 1
        self._ensure_subs()
        now = time.monotonic()
        grace = (now - self.started_wall) < self.args.startup_grace
        node_now = self.get_clock().now().nanoseconds / 1e9
        if node_now <= 0.0:
            node_now = None  # sim-time 但 /clock 尚未发布
        win = max(5.0, 3.0 * self.args.interval)
        self._read_proc(now)

        nodes = self.get_node_names()
        slam_online = any(n in self.slam_nodes for n in nodes)
        livox_online = any("livox" in n.lower() for n in nodes)

        radar = self._eval_stream(self.lidar, self.args.lidar_timeout,
                                  self.args.lidar_hz_warn, node_now, win, grace)
        imu = self._eval_stream(self.imu, self.args.imu_timeout,
                                self.args.imu_hz_warn, node_now, win, grace)
        odom = self._eval_stream(self.odom, self.args.odom_timeout,
                                 self.args.odom_hz_warn, node_now, win, grace)
        cloud = self._eval_stream(self.cloud, self.args.odom_timeout, 0.3, node_now, win, grace)
        mapst = self._eval_stream(self.mapstat, 3.0, 0.0, node_now, win, grace)
        fused = self._eval_stream(self.fused, self.args.odom_timeout, 0.0,
                                  node_now, win, grace)
        fusion = self._eval_fusion(now)
        ql = self._eval_slamq(now)

        # ---- 告警收集（code -> 严重度/描述/排查建议） ----
        cands = {}
        mods = {"雷达": "OK", "IMU": "OK", "SLAM": "OK", "质量": "OK",
                "事件": "OK", "定位": "OK"}

        def add(code, mod, sev, msg):
            item = dict(code=code, sev=sev, msg=msg, hint=HINTS.get(code, ""))
            cands[code] = item
            mods[mod] = worst_level(mods[mod], sev)

        # 雷达
        note = ("；" + self.detect_note) if self.detect_note else ""
        if not self.lidar.topic:
            if not grace:
                add("LIDAR_TOPIC_MISSING", "雷达", "ERR",
                    "未发现雷达点云话题（候选 %s）%s" % (",".join(LIDAR_CANDIDATES), note))
        elif self.lidar.count == 0:
            if not grace:
                add("LIDAR_NO_DATA", "雷达", "ERR", "%s 话题无消息%s" % (self.lidar.topic, note))
        else:
            if radar["since"] is not None and radar["since"] > self.args.lidar_timeout:
                add("LIDAR_GAP", "雷达", "ERR", "已 %.2fs 无新消息（阈值 %.1fs）"
                    % (radar["since"], self.args.lidar_timeout))
            if radar["hz"] is not None and radar["hz"] < self.args.lidar_hz_warn:
                add("LIDAR_LOW_HZ", "雷达", "WARN", "频率 %.1f Hz < %.1f Hz"
                    % (radar["hz"], self.args.lidar_hz_warn))
            if radar["lat_bad"] and radar["since"] is not None \
                    and radar["since"] <= self.args.lidar_timeout:
                # 只在数据仍在流入时判“时延”；断流本身由 LIDAR_GAP 负责
                add("LIDAR_LATENCY", "雷达", radar["level"],
                    "时延 %.2fs（阈值 %.1f/%.1f s）"
                    % (radar["age"], self.args.latency_warn, self.args.latency_err))
            if self.lidar_info and self.lidar_info["bad_frac"] > 0.2:
                add("LIDAR_INVALID", "雷达", "WARN", "无效点占比 %.1f%%"
                    % (self.lidar_info["bad_frac"] * 100))
        mods["雷达"] = worst_level(mods["雷达"], radar["level"])

        # IMU
        if not self.imu.topic:
            if not grace:
                add("IMU_TOPIC_MISSING", "IMU", "ERR",
                    "未发现 IMU 话题（候选 %s）" % ",".join(IMU_CANDIDATES))
        elif self.imu.count == 0:
            if not grace:
                add("IMU_NO_DATA", "IMU", "ERR", "%s 话题无消息" % self.imu.topic)
        else:
            if imu["since"] is not None and imu["since"] > self.args.imu_timeout:
                add("IMU_NO_DATA", "IMU", "ERR", "断流 %.2fs" % imu["since"])
            if imu["hz"] is not None and imu["hz"] < self.args.imu_hz_warn:
                add("IMU_LOW_HZ", "IMU", "WARN", "频率 %.1f Hz < %.1f Hz"
                    % (imu["hz"], self.args.imu_hz_warn))
            if self.acc is not None and (self.acc < 3.0 or self.acc > 15.0):
                add("IMU_ACC_BAD", "IMU", "WARN", "|acc| %.2f m/s² 偏离重力"
                    % self.acc)
        mods["IMU"] = worst_level(mods["IMU"], imu["level"])

        # SLAM 节点 / 进程 / 里程计
        if not slam_online:
            if not grace:
                add("SLAM_NODE_MISSING", "SLAM", "ERR",
                    "未发现节点 %s" % "/".join(self.slam_nodes))
        elif self.pid is None:
            add("SLAM_PROC_MISSING", "SLAM", "WARN", "节点在线但未找到进程")
        if slam_online or self.pid is not None:
            if self.odom.count == 0:
                if not grace:
                    add("ODOM_NO_DATA", "SLAM", "ERR", "%s 无数据（建图未运行或卡在初始化）"
                        % self.args.odom_topic)
            else:
                if odom["since"] is not None and odom["since"] > self.args.odom_timeout:
                    add("ODOM_NO_DATA", "SLAM", "ERR", "Odometry 断流 %.2fs" % odom["since"])
                if odom["hz"] is not None and odom["hz"] < self.args.odom_hz_warn:
                    add("ODOM_LOW_HZ", "SLAM", "WARN", "建图迭代 %.1f Hz < %.1f Hz"
                        % (odom["hz"], self.args.odom_hz_warn))
            if self.cloud.count == 0 and self.odom.count > 0 and not grace:
                add("CLOUD_NO_PUB", "SLAM", "WARN", "%s 未发布（scan_pub_en / PUBFRAME_PERIOD）"
                    % self.args.cloud_topic)
            if ql["available"]:
                if ql["stale"]:
                    add("SLAMQ_STALE", "SLAM", "WARN",
                        "%s 停更 %.1fs" % (self.args.slam_quality_topic, ql["age"]))
                else:
                    if ql["estimator_fault"]:
                        add("SLAM_ESTIMATOR_FAULT", "SLAM", "ERR", ql["hold_reason"])
                    if ql["state"] == "LOST":
                        add("SLAM_LOST", "SLAM", "ERR",
                            "跟踪丢失 verdict=%s eff=%s"
                            % (ql["verdict"] or "-",
                               ql["eff"] if ql["eff"] is not None else "n/a"))
                    if ql["degenerate"]:
                        sev = "ERR" if (ql["ratio"] is not None and
                                        ql["ratio"] < self.args.slam_ratio_err) else "WARN"
                        add("SLAM_DEGENERATE", "SLAM", sev,
                            "几何退化 ratio=%s eig=[%s,%s] eff=%s%s" % (
                                self._num(ql["ratio"], 5),
                                self._num(ql["min_eig"], 5),
                                self._num(ql["max_eig"], 4),
                                ql["eff"] if ql["eff"] is not None else "n/a",
                                "；写图挂起(%s)" % ql["hold_reason"] if ql["holding"] else ""))
                    elif ql["holding"] and not ql["estimator_fault"]:
                        add("SLAM_HOLD_MAP", "SLAM", "WARN",
                            "写图挂起(%s) eff=%s" % (
                                ql["hold_reason"],
                                ql["eff"] if ql["eff"] is not None else "n/a"))
                    elif ql["eff"] is not None and ql["eff"] < self.args.slam_eff_warn:
                        add("SLAM_WEAK_REG", "SLAM", "WARN",
                            "有效匹配点 eff=%d < %g" % (ql["eff"], self.args.slam_eff_warn))
        if self.pid is not None:
            cur_level = "OK"
            if not slam_online and not grace:
                cur_level = "ERR"
            mods["SLAM"] = worst_level(mods["SLAM"], cur_level)

        # 融合定位与建图挂起（仅建图模式下才可能出现 suspended）
        if fusion["available"]:
            mi = fusion["mapping"]
            if mi.get("suspended"):
                add("MAPPING_SUSPENDED", "定位", "WARN",
                    "建图挂起(mode=%s) 原因: %s"
                    % (mi.get("mode", "?"), mi.get("suspend_reason", "-")))
            mods["定位"] = worst_level(mods["定位"], fusion["level"])
        else:
            mods["定位"] = "NA"

        # 建图质量：重影 / 发散（只信正在更新的数据流，避免停更后沿用冻结值）
        ghost_level, diverge_level = "NA", "NA"
        cloud_alive = (self.cloud.count > 0 and cloud["since"] is not None
                       and cloud["since"] <= self.args.odom_timeout)
        odom_alive = (self.odom.count > 0 and odom["since"] is not None
                      and odom["since"] <= self.args.odom_timeout)
        fused_alive = (self.fused.count > 0 and fused["since"] is not None
                       and fused["since"] <= self.args.odom_timeout)
        if odom_alive and self.cloud.count > 0 and cloud["since"] is not None \
                and cloud["since"] > self.args.odom_timeout:
            add("CLOUD_STALE", "SLAM", "WARN",
                "%s 停发 %.2fs（%s 仍在发布）"
                % (self.args.cloud_topic, cloud["since"], self.args.odom_topic))
        att = self._eval_att_diff(odom_alive, fused_alive)
        att_diff = att["mag"] if att is not None else None
        yaw_diff = self._eval_yaw_diff(odom_alive, fused_alive)
        if att is not None and att_diff > self.args.att_diff_warn:
            add("ATT_DIVERGENCE", "SLAM", "WARN",
                "SLAM/融合姿态差 %.1f°(roll %+.1f° pitch %+.1f°) > %.1f°"
                "（SLAM roll %s° pitch %s°；融合 roll %s° pitch %s°）"
                % (att_diff, att["roll"], att["pitch"], self.args.att_diff_warn,
                   self._num(self.odil.roll), self._num(self.odil.pitch),
                   self._num(self.fusedil.roll), self._num(self.fusedil.pitch)))
        if fusion["available"]:
            fst = fusion["st"]
            fpos = (fst.get("output") or {}).get("position") or []
            bad_finite = any(
                (not isinstance(v, (int, float))) or not math.isfinite(float(v))
                for v in fpos)
            if fst.get("source") == "NONE" or bad_finite:
                add("ZERO_POSE", "定位", "ERR",
                    "融合输出无效/非有限位姿 source=%s pos=%s reset_seq=%s"
                    % (fst.get("source"), fpos, fst.get("position_reset_seq")))
        lv = self.qa.last if cloud_alive else None
        # 优先使用 /slam/quality 的 novel_frac/zmax_drift（与融合门控同源），
        # 缺失时回退本地点云直方图统计，避免监控与融合口径不一致。
        ql_fresh = ql["available"] and not ql["stale"]
        ql_novel = ql.get("novel_frac") if ql_fresh else None
        ql_zdrift = ql.get("zmax_drift") if ql_fresh else None
        if lv is not None or ql_novel is not None or ql_zdrift is not None:
            ghost_level, diverge_level = "OK", "OK"
            if lv is not None:
                if lv["high_frac"] > self.args.high_err:
                    ghost_level = worst_level(ghost_level, "ERR")
                    add("QUAL_HIGH_BAND", "质量", "ERR",
                        "高位点(z>%.1fm)占比 %.1f%% > %.1f%%"
                        % (self.args.z_high, lv["high_frac"] * 100, self.args.high_err * 100))
                elif lv["high_frac"] > self.args.high_warn:
                    ghost_level = worst_level(ghost_level, "WARN")
                    add("QUAL_HIGH_BAND", "质量", "WARN",
                        "高位点(z>%.1fm)占比 %.1f%% > %.1f%%"
                        % (self.args.z_high, lv["high_frac"] * 100, self.args.high_warn * 100))
            novel_val = ql_novel if ql_novel is not None else (
                lv["novel"] if lv is not None else None)
            novel_src = "slam_quality" if ql_novel is not None else "local_cloud"
            if novel_val is not None:
                if novel_val > self.args.novel_err:
                    ghost_level = worst_level(ghost_level, "ERR")
                    add("QUAL_NEW_LAYER", "质量", "ERR",
                        "新层占比 %.1f%%(%s) > %.1f%%"
                        % (novel_val * 100, novel_src, self.args.novel_err * 100))
                elif novel_val > self.args.novel_warn:
                    ghost_level = worst_level(ghost_level, "WARN")
                    add("QUAL_NEW_LAYER", "质量", "WARN",
                        "新层占比 %.1f%%(%s) > %.1f%%"
                        % (novel_val * 100, novel_src, self.args.novel_warn * 100))
            drift_val = ql_zdrift if ql_zdrift is not None else (
                lv["drift"] if lv is not None else None)
            drift_src = "slam_quality" if ql_zdrift is not None else "local_cloud"
            if drift_val is not None:
                dz = abs(drift_val)
                if dz > self.args.zmax_drift_err:
                    diverge_level = worst_level(diverge_level, "ERR")
                    add("QUAL_ZMAX_DRIFT", "质量", "ERR",
                        "zmax 漂移 %+.1fm(%s) > %.1fm"
                        % (drift_val, drift_src, self.args.zmax_drift_err))
                elif dz > self.args.zmax_drift_warn:
                    diverge_level = worst_level(diverge_level, "WARN")
                    add("QUAL_ZMAX_DRIFT", "质量", "WARN",
                        "zmax 漂移 %+.1fm(%s) > %.1fm"
                        % (drift_val, drift_src, self.args.zmax_drift_warn))
        jump_cnt = self.odil.jumps_recent(now, 10.0) if odom_alive else 0
        if jump_cnt > 0:
            diverge_level = "OK" if diverge_level == "NA" else diverge_level
            diverge_level = worst_level(diverge_level, "ERR")
            add("QUAL_DIVERGE", "质量", "ERR",
                "位姿跳变 %d 次/10s（单帧位移 > %.1fm）" % (jump_cnt, self.args.jump_dist))
        if odom_alive and self.odil.v is not None and self.odil.v > self.args.v_warn:
            diverge_level = "OK" if diverge_level == "NA" else diverge_level
            diverge_level = worst_level(diverge_level, "WARN")
            add("QUAL_DIVERGE", "质量", "WARN",
                "水平速度 %.1f m/s > %.1f m/s" % (self.odil.v, self.args.v_warn))
        if odom_alive and self.odil.vz is not None and abs(self.odil.vz) > self.args.vz_warn:
            diverge_level = "OK" if diverge_level == "NA" else diverge_level
            diverge_level = worst_level(diverge_level, "WARN")
            add("QUAL_DIVERGE", "质量", "WARN",
                "垂直速度 %.1f m/s > %.1fm/s（疑似虚假爬升）" % (self.odil.vz, self.args.vz_warn))
        if lv is None and mods["质量"] == "OK":
            mods["质量"] = "NA"  # 配准点云未到达，质量无从评估（区别于“正常”）

        # 事件（近 10s 内的 FAST_LIO 稳定性日志）
        ev_codes = {"雷达断流": ("EV_SCAN_GAP", "WARN"), "ICP回滚": ("EV_REJECTED", "ERR"),
                    "零偏限幅": ("EV_BIAS_CLAMP", "WARN"), "大修正": ("EV_LARGE_CORR", "WARN"),
                    "零偏异常": ("EV_ZERO_BIAS", "ERR"),
                    "几何退化": ("EV_DEGENERATE", "WARN"),
                    "写图挂起": ("EV_HOLD_MAP", "WARN"),
                    "无有效点": ("EV_NO_EFF", "ERR"),
                    "配准弱": ("EV_WEAK_REG", "WARN"),
                    "姿态异常": ("EV_ATT_INCON", "ERR")}
        ev_recent = {}
        for e in self.events:
            if now - e["t"] <= 60.0:
                ev_recent[e["cat"]] = ev_recent.get(e["cat"], 0) + 1
        for e in self.events:
            if now - e["t"] <= 10.0 and e["cat"] in ev_codes:
                code, sev = ev_codes[e["cat"]]
                add(code, "事件", sev, "近10s %d 次：%s" % (ev_recent.get(e["cat"], 1), e["text"][:90]))
        for cat in ("雷达断流", "ICP回滚", "零偏限幅", "大修正", "空帧", "零偏异常",
                    "几何退化", "写图挂起", "无有效点", "配准弱", "姿态异常"):
            ev_recent.setdefault(cat, 0)

        overall = worst_level(*mods.values())

        m = dict(time=datetime.now(), uptime=now - self.started_wall,
                 radar=radar, imu=imu, odom=odom, cloud=cloud, mapst=mapst,
                 fusion=fusion, fused=fused, ql=ql, att_diff=att_diff,
                 yaw_diff=yaw_diff,
                 fused_alive=fused_alive,
                 slam_online=slam_online, livox_online=livox_online,
                 ghost_level=ghost_level, diverge_level=diverge_level,
                 lv=lv, mods=mods, overall=overall,
                 events=ev_recent,
                 last_ev=(self.events[-1] if self.events else None),
                 alerts=sorted(cands.values(), key=lambda a: -_SEV_ORDER.get(a["sev"], 0)))

        # 告警状态迁移：首帧立即 ALERT；之后连续 2 次越界才 ALERT、连续 2 次正常才 CLEAR，
        # 避免阈值抖动反复刷屏；已告警项严重度升级(WARN→ERR)补写一行
        cur = {a["code"]: a for a in m["alerts"]}
        for code, a in cur.items():
            self._absent.pop(code, None)
            old = self.active.get(code)
            if old is not None:
                if _SEV_ORDER.get(a["sev"], 0) > _SEV_ORDER.get(old["sev"], 0) and self.log:
                    self.log.write("[ALERT][%s][%s] 级别升级(%s→%s) %s | 排查: %s"
                                   % (a["sev"], code, old["sev"], a["sev"], a["msg"], a["hint"]))
                self.active[code] = a
                continue
            self._pending[code] = self._pending.get(code, 0) + 1
            if self.tick_no <= 1 or self._pending[code] >= 2:
                if self.log:
                    self.log.write("[ALERT][%s][%s] %s | 排查: %s"
                                   % (a["sev"], code, a["msg"], a["hint"]))
                self.active[code] = a
                self._pending.pop(code, None)
        for code, a in list(self.active.items()):
            if code in cur:
                continue
            self._pending.pop(code, None)
            self._absent[code] = self._absent.get(code, 0) + 1
            if self._absent[code] >= 2:
                if self.log:
                    self.log.write("[CLEAR][%s] %s 已恢复" % (a["sev"], code))
                self.active.pop(code)
                self._absent.pop(code)
        self._log_snapshot(m)
        self._render(m)

    # ---------- 渲染 ----------
    @staticmethod
    def _num(v, nd=1, suffix=""):
        if v is None:
            return "n/a"
        return ("%%.%df%s" % (nd, suffix.replace("%", "%%"))) % v

    def _badge(self, level):
        return paint("%s %s" % (bullet(level), level), level, self.color)

    def _render(self, m):
        cols = max(80, min(120, shutil.get_terminal_size((90, 24)).columns))
        radar, imu = m["radar"], m["imu"]
        odom, cloud, mapst = m["odom"], m["cloud"], m["mapst"]
        out = []
        head = "%s   %s · 运行 %s · 刷新 %.1fs" % (
            paint("SLAM 状态监控 v%s" % VERSION, "TITLE", self.color),
            m["time"].strftime("%Y-%m-%d %H:%M:%S"),
            time.strftime("%H:%M:%S", time.gmtime(int(m["uptime"]))), self.args.interval)
        out.append(head)
        summary = " │ ".join("%s %s" % (k, self._badge(v)) for k, v in m["mods"].items())
        errs = sum(1 for a in m["alerts"] if a["sev"] == "ERR")
        warns = sum(1 for a in m["alerts"] if a["sev"] == "WARN")
        out.append("[汇总] %s │ 告警 %d (ERR %d / WARN %d)" % (summary, errs + warns, errs, warns))
        out.append("-" * min(cols, 100))
        # 雷达
        kind = {"pc2": "PointCloud2", "custom": "CustomMsg"}.get(self.lidar_kind, "unknown")
        if self.lidar.topic:
            line = "[雷达] %s  %s (%s)  频率 %s Hz  时延 %s  最后消息 %s前" % (
                self._badge(radar["level"]), self.lidar.topic, kind,
                self._num(radar["hz"]), self._num(radar["age"], 2, "s"),
                self._num(radar["since"], 2, "s"))
        else:
            line = "[雷达] %s  未发现话题 · 候选 %s" % (
                self._badge(radar["level"]), ",".join(LIDAR_CANDIDATES[:3]))
        out.append(line)
        if radar["notes"]:
            out.append(paint("       备注: " + "; ".join(radar["notes"]), "DIM", self.color))
        if self.lidar_info:
            li = self.lidar_info
            out.append("       点数 %d  无效点 %.1f%%  帧内 z[%.1f, %.1f] m" % (
                li["n_total"], li["bad_frac"] * 100, li["zmin"], li["zmax"]))
        # IMU
        out.append("[IMU ] %s  %s  频率 %s Hz  |acc| %s m/s²" % (
            self._badge(imu["level"]), self.imu.topic or "未发现话题",
            self._num(imu["hz"]), self._num(self.acc, 2)))
        # SLAM
        proc_txt = "PID %d  CPU %s%%  RSS %s MB" % (
            self.pid, self._num(self.cpu), self._num(self.rss_mb)) if self.pid else "进程未找到"
        out.append("[SLAM] %s  节点 %s  %s  驱动节点 %s" % (
            self._badge(m["mods"]["SLAM"]),
            "在线" if m["slam_online"] else "离线",
            proc_txt, "在线" if m["livox_online"] else "未发现"))
        out.append("       建图迭代 %s Hz(%s)  配准点云 %s Hz  全图 %s Hz" % (
            self._num(odom["hz"]), self.args.odom_topic,
            self._num(cloud["hz"]), self._num(mapst["hz"])))
        if self.odil.pos is not None:
            pos = self.odil.pos
            out.append("       SLAM位姿 pos(%.1f, %.1f, %.1f)  |v| %s m/s  vz %s  "
                       "roll %s°  pitch %s°  yaw %s°" % (
                           pos[0], pos[1], pos[2], self._num(self.odil.v), self._num(self.odil.vz),
                           self._num(self.odil.roll), self._num(self.odil.pitch),
                           self._num(self.odil.yaw)))
        gap_bits = []
        for name, info in (("雷达", radar), ("IMU", imu), ("里程计", odom),
                           ("点云", cloud), ("融合", m["fused"])):
            if info.get("gap_count"):
                gap_bits.append("%s 断流%d次(最近%s 最长%s%s)" % (
                    name, info["gap_count"],
                    self._num(info.get("gap_last"), 1, "s"),
                    self._num(info.get("gap_max"), 1, "s"),
                    "，进行中" if info.get("gap_active") else ""))
        if gap_bits:
            out.append(paint("[断流] " + "；".join(gap_bits), "DIM", self.color))
        ql = m["ql"]
        if ql["available"]:
            if ql["stale"]:
                out.append("[SLAM质量] %s  %s 停更 %s s" % (
                    self._badge("WARN"), self.args.slam_quality_topic,
                    self._num(ql["age"], 1)))
            else:
                qlv = "OK"
                if ql["degenerate"] or ql["holding"] or ql["state"] == "LOST" or (
                        ql["eff"] is not None and ql["eff"] < self.args.slam_eff_warn):
                    qlv = "WARN"
                if ql["estimator_fault"] or ql["state"] == "LOST" or (
                        ql["degenerate"] and ql["ratio"] is not None
                        and ql["ratio"] < self.args.slam_ratio_err):
                    qlv = "ERR"
                out.append("[SLAM质量] %s  状态 %s/%s  eff %s(匹配 %s)  track %s%%" % (
                    self._badge(qlv), ql["state"], ql["verdict"] or "-",
                    ql["eff"] if ql["eff"] is not None else "n/a",
                    ql["matched"] if ql["matched"] is not None else "n/a",
                    self._num(ql["track"] * 100 if ql["track"] is not None else None)))
                out.append("       几何 %s ratio %s eig[%s,%s]  写图 %s  res %s  novel %s zdrift %s" % (
                    "退化" if ql["degenerate"] else "正常",
                    self._num(ql["ratio"], 5),
                    self._num(ql["min_eig"], 5), self._num(ql["max_eig"], 4),
                    ("挂起(%s)" % ql["hold_reason"]) if ql["holding"] else "正常",
                    self._num(ql["residual"], 4),
                    self._num(ql["novel_frac"] * 100 if ql["novel_frac"] is not None else None, 1, "%"),
                    self._num(ql["zmax_drift"], 1, "m")))
                g = ql["guard"]
                if any(g.values()):
                    out.append(paint(
                        "       guard累计: 断流 %d · IMU空洞 %d · 拒绝 %d · 大修正 %d · "
                        "零偏限幅 %d · 退化 %d · 挂起 %d" % (
                            g["gap_count"], g["hole_count"], g["reject_count"],
                            g["large_count"], g["clamp_count"],
                            g["degenerate_count"], g["hold_count"]), "DIM", self.color))
        else:
            out.append("[SLAM质量] %s  等待 %s 数据" % (
                self._badge("NA"), self.args.slam_quality_topic))
        # 定位（GPS/SLAM 融合与源切换）
        fu = m["fusion"]
        if fu["available"]:
            fst = fu["st"]
            g, s, w = fu["gps"], fu["slam"], fu["weights"]
            out.append("[定位] %s  源 %s(选中 %s, 模式 %s)  GPS %s %s/%s  SLAM %s %s/%s  权重 GPS %s / SLAM %s" % (
                self._badge(fu["level"]),
                fst.get("source", "?"), fst.get("selected_source", "?"),
                fst.get("fusion_mode", "?"),
                self._num(g.get("score"), 2), g.get("level", "-"),
                "可用" if g.get("usable") else "不可用",
                self._num(s.get("score"), 2), s.get("level", "-"),
                "可用" if s.get("usable") else "不可用",
                self._num(w.get("gps"), 2), self._num(w.get("slam"), 2)))
            ls = fu["last_switch"]
            if isinstance(ls, dict):
                last_txt = "%s→%s (%s前) 原因: %s" % (
                    ls.get("from", "?"), ls.get("to", "?"),
                    self._num(fu["last_switch_age"], 1, "s"), ls.get("reason", "-"))
            else:
                last_txt = "无"
            out.append("       当前原因: %s | 最近切换: %s" % (
                fst.get("reason", "-"), last_txt))
            extra = []
            tr = fst.get("transition")
            if isinstance(tr, dict) and tr.get("active"):
                extra.append("过渡 %.0f%%" % (float(tr.get("progress") or 0.0) * 100))
            ps = fst.get("pending_switch")
            if isinstance(ps, dict) and ps.get("target"):
                extra.append("待确认 %s %.1f/%.1fs" % (
                    ps["target"], float(ps.get("elapsed") or 0.0),
                    float(ps.get("confirm_time") or 0.0)))
            if g.get("reason") and not g.get("usable"):
                extra.append("GPS不可用: %s" % g["reason"])
            if s.get("reason") and not s.get("usable"):
                extra.append("SLAM不可用: %s" % s["reason"])
            al = fu["alignment"]
            if al:
                if al.get("enabled"):
                    extra.append("对齐:%s yaw %s° off %s pairs %s res %s" % (
                        "已标定" if al.get("calibrated") else "标定中",
                        self._num(al.get("yaw_deg")),
                        json.dumps(al.get("offset")), al.get("pairs", "-"),
                        self._num(al.get("residual"), 2)))
                elif al.get("calibrated"):
                    extra.append("对齐:静态偏移")
                else:
                    extra.append("对齐:未启用")
            co = fu["consistency"]
            if co:
                extra.append("一致性:%s res %s max %s%s" % (
                    "门控" if co.get("gate_active") else (
                        "保持门控" if co.get("gated") else "正常"),
                    self._num(co.get("residual"), 2),
                    self._num(co.get("max_residual"), 1),
                    (" 原因:%s" % co.get("reason")) if co.get("reason") else ""))
            if fst.get("slam_uncalibrated_fallback"):
                extra.append("SLAM未标定回退")
            if fu["notes"]:
                extra.extend(fu["notes"])
            if extra:
                out.append(paint("       " + " | ".join(extra), "DIM", self.color))
            mi = fu["mapping"]
            if mi:
                out.append("       建图模式 %s  scan可用 %s  挂起 %s" % (
                    mi.get("mode", "?"), "是" if mi.get("scan_usable") else "否",
                    ("是(%s)" % mi.get("suspend_reason", "-")) if mi.get("suspended") else "否"))
            if m["fused_alive"] and self.fusedil.pos is not None:
                fp = self.fusedil.pos
                out.append("       融合位姿 pos(%.1f, %.1f, %.1f)  roll %s°  pitch %s°  "
                           "yaw %s°  倾角差 %s°  偏航差 %s°" % (
                               fp[0], fp[1], fp[2], self._num(self.fusedil.roll),
                               self._num(self.fusedil.pitch), self._num(self.fusedil.yaw),
                               self._num(m["att_diff"], 1), self._num(m["yaw_diff"], 1)))
        else:
            out.append("[定位] %s  等待 %s 数据（融合节点未启动?）" % (
                self._badge(fu["level"]), self.args.fusion_status_topic))
        # 质量
        lv = m["lv"]
        if lv is not None:
            novel_txt = "新层 %s%%" % self._num(lv["novel"] * 100 if lv["novel"] is not None else None) \
                if lv["novel"] is not None else "新层 校准%s" % lv["progress"]
            drift_txt = "%+.1f" % lv["drift"] if lv["drift"] is not None else "n/a"
            out.append("[质量] 重影 %s  发散 %s  高位点(z>%.1fm) %.1f%%  %s  zmax %.1fm(基线%s)" % (
                self._badge(m["ghost_level"]), self._badge(m["diverge_level"]),
                self.args.z_high, lv["high_frac"] * 100, novel_txt, lv["zmax"], drift_txt))
        else:
            why = "无/已停更"
            if m["ql"]["available"] and m["ql"]["holding"]:
                why = "FAST_LIO 写图挂起(%s)" % m["ql"]["hold_reason"]
            out.append("[质量] 重影 %s  发散 %s  等待 %s 数据（%s）" % (
                self._badge(m["ghost_level"]), self._badge(m["diverge_level"]),
                self.args.cloud_topic, why))
        # 事件
        ev = m["events"]
        out.append("[事件] 近60s: 断流 %d · 几何退化 %d · 写图挂起 %d · 配准弱 %d · 无有效点 %d · "
                   "姿态异常 %d · ICP回滚 %d · 零偏限幅 %d · 大修正 %d · 零偏异常 %d" % (
                       ev["雷达断流"], ev["几何退化"], ev["写图挂起"], ev["配准弱"],
                       ev["无有效点"], ev["姿态异常"], ev["ICP回滚"], ev["零偏限幅"],
                       ev["大修正"], ev["零偏异常"]))
        last_ev = m["last_ev"]
        if last_ev is not None:
            ago = time.monotonic() - last_ev["t"]
            out.append("       最近 [%s][%s] %s (%.0fs前)" % (
                last_ev["sev"], last_ev["cat"], last_ev["text"][:78], ago))
        # 告警 + 排查
        out.append("-" * min(cols, 100))
        if m["alerts"]:
            out.append(paint("告警 %d 项：" % len(m["alerts"]), "ERR" if errs else "WARN", self.color))
            for a in m["alerts"][:5]:
                out.append("  [%s] %s: %s" % (paint(a["sev"], a["sev"], self.color), a["code"], a["msg"]))
                if a["hint"]:
                    wrapped = textwrap.wrap("排查: " + a["hint"], width=max(30, min(cols - 8, 96)))
                    for i, w in enumerate(wrapped):
                        out.append(("        " if i == 0 else "              ") + paint(w, "DIM", self.color))
            if len(m["alerts"]) > 5:
                out.append("  … 其余 %d 项见日志" % (len(m["alerts"]) - 5))
        else:
            out.append(paint("告警: 无 —— 全部监控项正常", "OK", self.color))
        text = "\n".join(out)
        if sys.stdout.isatty() and not self.args.no_clear:
            sys.stdout.write("\033[2J\033[H")
        elif not sys.stdout.isatty():
            print("-" * 20, "refresh #%d" % self.tick_no, "-" * 20)
        print(text)
        sys.stdout.flush()

    def _log_snapshot(self, m):
        if not self.log:
            return
        radar, imu = m["radar"], m["imu"]
        odom, cloud = m["odom"], m["cloud"]
        parts = ["汇总=%s" % m["overall"]]
        parts.append("RADAR=%s hz=%s age=%s n=%s inv=%s z=[%s,%s]" % (
            radar["level"], self._num(radar["hz"]), self._num(radar["age"], 2),
            self.lidar_info["n_total"] if self.lidar_info else "n/a",
            self._num(self.lidar_info["bad_frac"] * 100 if self.lidar_info else None, 1, "%"),
            self._num(self.lidar_info["zmin"] if self.lidar_info else None, 2),
            self._num(self.lidar_info["zmax"] if self.lidar_info else None, 2)))
        parts.append("IMU=%s hz=%s acc=%s" % (
            imu["level"], self._num(imu["hz"]), self._num(self.acc, 2)))
        parts.append("SLAM=%s node=%s pid=%s cpu=%s rss=%s odom_hz=%s cloud_hz=%s" % (
            m["mods"]["SLAM"], 1 if m["slam_online"] else 0,
            self.pid or "n/a", self._num(self.cpu), self._num(self.rss_mb),
            self._num(odom["hz"]), self._num(cloud["hz"])))
        if self.odil.pos is not None:
            #region debug-point transition-observation
            parts.append("RAW_SLAM=pos(%.3f,%.3f,%.3f) yaw=%s stamp=%s age=%s" % (
                self.odil.pos[0], self.odil.pos[1], self.odil.pos[2],
                self._num(self.odil.yaw), self._num(self.odom.last_stamp, 6),
                self._num(odom["age"], 3)))
            #endregion debug-point transition-observation
            parts.append("v=%s vz=%s roll=%s pitch=%s" % (
                self._num(self.odil.v), self._num(self.odil.vz),
                self._num(self.odil.roll), self._num(self.odil.pitch)))
        if m["fused_alive"] and self.fusedil.pos is not None:
            fp = self.fusedil.pos
            fv = self.fusedil.vel if self.fusedil.vel is not None else (0.0, 0.0, 0.0)
            parts.append("FUSED_POSE=pos(%.1f,%.1f,%.1f) v=(%.2f,%.2f,%.2f) "
                         "roll=%s pitch=%s yaw=%s" % (
                             fp[0], fp[1], fp[2], fv[0], fv[1], fv[2],
                             self._num(self.fusedil.roll),
                             self._num(self.fusedil.pitch), self._num(self.fusedil.yaw)))
        if m["att_diff"] is not None:
            parts.append("ATT_DIFF=%sdeg" % self._num(m["att_diff"], 1))
        if m["yaw_diff"] is not None:
            parts.append("YAW_DIFF=%+.1fdeg" % m["yaw_diff"])
        fu = m["fusion"]
        if fu["available"]:
            fst, g, s, w = fu["st"], fu["gps"], fu["slam"], fu["weights"]
            ls = fu["last_switch"] if isinstance(fu["last_switch"], dict) else {}
            parts.append(
                "FUSION=%s src=%s sel=%s mode=%s gps=%s/%s/%s sat=%s hdop=%s age=%s "
                "slam=%s/%s/%s raw_usable=%s gated=%s "
                "w=%.2f/%.2f reset_seq=%s fallback=%s reason=%s last_switch=%s>%s(%s)" % (
                    fu["level"], fst.get("source", "?"), fst.get("selected_source", "?"),
                    fst.get("fusion_mode", "?"),
                    self._num(g.get("score"), 2), g.get("level", "-"),
                    g.get("reason", "-"),
                    g.get("satellites"), self._num(g.get("hdop"), 2),
                    self._num(g.get("age"), 2),
                    self._num(s.get("score"), 2), s.get("level", "-"),
                    s.get("reason", "-"),
                    1 if s.get("raw_usable") else 0,
                    1 if s.get("position_gated") else 0,
                    float(w.get("gps") or 0.0), float(w.get("slam") or 0.0),
                    fst.get("position_reset_seq"),
                    1 if fst.get("slam_uncalibrated_fallback") else 0,
                    fst.get("reason", "-"),
                    ls.get("from", "-"), ls.get("to", "-"), ls.get("reason", "-")))
            al = fu["alignment"]
            if al:
                parts.append(
                    "ALIGN=cal=%d yaw_deg=%s off=%s pairs=%s baseline=%s res=%s "
                    "yaw_conf=%s reason=%s" % (
                        1 if al.get("calibrated") else 0, al.get("yaw_deg"),
                        json.dumps(al.get("offset")), al.get("pairs"),
                        self._num(al.get("baseline"), 2),
                        self._num(al.get("residual"), 3),
                        self._num(al.get("yaw_confidence"), 3),
                        al.get("reason", "-")))
            co = fu["consistency"]
            if co:
                parts.append(
                    "CONSISTENCY=enabled=%d gated=%d gate_active=%d res=%s max=%s "
                    "release=%s reason=%s" % (
                        1 if co.get("enabled") else 0,
                        1 if co.get("gated") else 0,
                        1 if co.get("gate_active") else 0,
                        self._num(co.get("residual"), 3),
                        self._num(co.get("max_residual"), 2),
                        self._num(co.get("release_residual"), 2),
                        co.get("reason", "-") or "-"))
            mi = fu["mapping"]
            parts.append("MAPPING=mode=%s scan_usable=%d suspended=%d reason=%s" % (
                mi.get("mode", "?"), 1 if mi.get("scan_usable") else 0,
                1 if mi.get("suspended") else 0, mi.get("suspend_reason", "-") or "-"))
            #region debug-point transition-observation
            parts.append("OBSERVED=%s" % json.dumps(
                fst.get("observed", {}), separators=(",", ":")))
            parts.append("RECOVERY=active=%s seq=%s prior_pos=%s prior_stamp=%s" % (
                fst.get("recovery_prior_active"), fst.get("recovery_prior_seq"),
                json.dumps(list(self.recoveryil.pos) if self.recoveryil.pos is not None else None),
                self._num(self.recovery.last_stamp, 6)))
            #endregion debug-point transition-observation
        else:
            parts.append("FUSION=NA 无融合状态")
        ql = m["ql"]
        if ql["available"]:
            g = ql["guard"]
            parts.append(
                "SLAMQ=%s/%s eff=%s matched=%s track=%s deg=%d ratio=%s eig=[%s,%s] "
                "holding=%d hold_reason=%s res=%s age=%s" % (
                    ql["state"], ql["verdict"] or "-",
                    ql["eff"] if ql["eff"] is not None else "n/a",
                    ql["matched"] if ql["matched"] is not None else "n/a",
                    self._num(ql["track"]), 1 if ql["degenerate"] else 0,
                    self._num(ql["ratio"], 5),
                    self._num(ql["min_eig"], 5), self._num(ql["max_eig"], 4),
                    1 if ql["holding"] else 0, ql["hold_reason"] or "-",
                    self._num(ql["residual"], 4), self._num(ql["age"], 2)))
            parts.append(
                "SLAM_GUARD=gap:%d hole:%d reject:%d large:%d clamp:%d deg:%d hold:%d" % (
                    g["gap_count"], g["hole_count"], g["reject_count"], g["large_count"],
                    g["clamp_count"], g["degenerate_count"], g["hold_count"]))
        else:
            parts.append("SLAMQ=NA 无 %s 数据" % self.args.slam_quality_topic)
        lv = m["lv"]
        if lv is not None:
            parts.append("QUAL=%s high=%s novel=%s zmax=%s drift=%s calib=%s" % (
                m["mods"]["质量"], self._num(lv["high_frac"] * 100, 1, "%"),
                self._num(lv["novel"] * 100 if lv["novel"] is not None else None, 1, "%"),
                self._num(lv["zmax"], 1), self._num(lv["drift"], 1), lv["progress"]))
        else:
            why = "无配准点云或已停更"
            if ql["available"]:
                if ql["state"] == "LOST":
                    why += "(SLAM LOST/无有效点)"
                elif ql["holding"]:
                    why += "(FAST_LIO 写图挂起:%s)" % ql["hold_reason"]
                elif ql["degenerate"]:
                    why += "(SLAM 几何退化)"
            parts.append("QUAL=NA %s" % why)
        def _wall_hms(epoch):
            return (time.strftime("%H:%M:%S", time.localtime(epoch))
                    if epoch is not None else "n/a")
        gap_parts = []
        for name, info in (("radar", radar), ("imu", imu), ("odom", odom),
                           ("cloud", cloud), ("fused", m["fused"])):
            if info.get("gap_count"):
                gap_parts.append(
                    "%s(act=%d n=%d end=%s last=%ss max=%ss last_msg=%s)" % (
                        name, 1 if info.get("gap_active") else 0,
                        info["gap_count"], _wall_hms(info.get("gap_end_wall")),
                        self._num(info.get("gap_last"), 2),
                        self._num(info.get("gap_max"), 2),
                        _wall_hms(info.get("last_msg_wall"))))
        parts.append("STREAM_GAPS=%s" % (" ".join(gap_parts) if gap_parts else "none"))
        parts.append("EVENTS=gap:%d rejected:%d clamp:%d large:%d blank:%d zero:%d "
                     "deg:%d hold:%d weak:%d noeff:%d att:%d" % (
                         m["events"]["雷达断流"], m["events"]["ICP回滚"], m["events"]["零偏限幅"],
                         m["events"]["大修正"], m["events"]["空帧"], m["events"]["零偏异常"],
                         m["events"]["几何退化"], m["events"]["写图挂起"],
                         m["events"]["配准弱"], m["events"]["无有效点"],
                         m["events"]["姿态异常"]))
        parts.append("ALERTS=%s" % (",".join(a["code"] for a in m["alerts"]) or "none"))
        self.log.write(" | ".join(parts))

    def finish(self):
        dur = time.monotonic() - self.started_wall
        if self.log:
            self.log.write("[END] 运行 %.1fs，快照 %d 次" % (dur, self.tick_no))
            self.log.close()
        print("\n监控结束：运行 %.1fs，快照 %d 次%s" % (
            dur, self.tick_no, "，日志: %s" % self.args.log_path if self.args.log_path else ""))

def main(argv=None):
    args = _parse_args(argv)
    if args.interval < 0.2:
        print("[错误] --interval 过小（最小 0.2s）", file=sys.stderr)
        return 2
    if ROS_IMPORT_ERROR is not None:
        print("[错误] 未找到 rclpy，需要先加载 ROS2 环境：", file=sys.stderr)
        print("  source /opt/ros/humble/setup.bash    # 按实际 ROS2 发行版调整路径", file=sys.stderr)
        print("  原始错误: %s" % ROS_IMPORT_ERROR, file=sys.stderr)
        return 2
    if args.no_log:
        args.log_path = ""
    else:
        args.log_path = os.path.expanduser(args.log) if args.log else os.path.join(
            DEFAULT_LOG_DIR, "slam_monitor_%s.log" % datetime.now().strftime("%Y%m%d_%H%M%S"))
        log_dir = os.path.dirname(os.path.abspath(args.log_path))
        if log_dir:
            try:
                os.makedirs(log_dir, exist_ok=True)  # 默认目录首次运行时自动创建
            except OSError as exc:
                print("[错误] 无法创建日志目录 %s: %s" % (log_dir, exc), file=sys.stderr)
                return 2
    try:
        rclpy.init()
    except Exception as exc:  # pragma: no cover
        print("[错误] rclpy.init 失败: %s" % exc, file=sys.stderr)
        return 2
    node = None
    stop_types = (KeyboardInterrupt,)
    if ExternalShutdownException is not None:
        stop_types = stop_types + (ExternalShutdownException,)
    try:
        node = SlamMonitor(args)
        node.refresh()
        next_t = time.monotonic() + args.interval
        while rclpy.ok():
            rclpy.spin_once(node, timeout_sec=0.05)
            now = time.monotonic()
            if now >= next_t:
                node.refresh()
                next_t = now + args.interval
            if args.duration > 0.0 and now - node.started_wall >= args.duration:
                break
    except stop_types:
        pass
    except Exception as exc:  # pragma: no cover
        print("\n[错误] 监控异常退出: %s" % exc, file=sys.stderr)
    finally:
        if node is not None:
            try:
                node.finish()
            except Exception:
                pass
            node.destroy_node()
        try:
            rclpy.try_shutdown()
        except Exception:
            pass
    return 0


if __name__ == "__main__":
    sys.exit(main())




