# -*- coding: utf-8 -*-
"""
滤波器模块
实现 One Euro Filter 和滑动平均滤波器
用于消除手部追踪的高频抖动

One Euro Filter 论文:
Géry Casiez, Nicolas Roussel, Daniel Vogel. 
"1€ Filter: A Simple Speed-based Low-pass Filter for Noisy Input in Interactive Systems"
CHI 2012
"""

import math
import time
import numpy as np
from typing import Optional, Tuple, Union
from dataclasses import dataclass, field


@dataclass
class FilterConfig:
    """滤波器配置参数"""
    min_cutoff: float = 1.0      # 最小截止频率 (Hz)，控制静止时的平滑程度
    beta: float = 0.007          # 速度系数，控制快速移动时的响应速度
    d_cutoff: float = 1.0        # 导数滤波器截止频率 (Hz)
    
    def __post_init__(self):
        """验证参数有效性"""
        if self.min_cutoff <= 0:
            raise ValueError(f"min_cutoff 必须为正数，当前值: {self.min_cutoff}")
        if self.beta < 0:
            raise ValueError(f"beta 不能为负数，当前值: {self.beta}")
        if self.d_cutoff <= 0:
            raise ValueError(f"d_cutoff 必须为正数，当前值: {self.d_cutoff}")


class LowPassFilter:
    """
    一阶低通滤波器
    
    实现指数平滑：y[i] = α * x[i] + (1 - α) * y[i-1]
    
    其中 α = 1 / (1 + τ/Te)
    τ = 1 / (2π * fc)  # 时间常数
    Te = 1 / rate      # 采样周期
    """
    
    def __init__(self, alpha: float = 1.0):
        """
        初始化低通滤波器
        
        Args:
            alpha: 平滑因子，范围 (0, 1]
                   alpha=1 表示无滤波
                   alpha 越小，平滑程度越高
        """
        self._alpha = alpha
        self._initialized = False
        self._prev_value: Optional[np.ndarray] = None
    
    @staticmethod
    def compute_alpha(cutoff: float, rate: float) -> float:
        """
        根据截止频率和采样率计算 alpha
        
        Args:
            cutoff: 截止频率 (Hz)
            rate: 采样率 (Hz)
            
        Returns:
            平滑因子 alpha
        """
        if rate <= 0:
            return 1.0
        
        tau = 1.0 / (2.0 * math.pi * cutoff)  # 时间常数
        te = 1.0 / rate                        # 采样周期
        
        return 1.0 / (1.0 + tau / te)
    
    def reset(self):
        """重置滤波器状态"""
        self._initialized = False
        self._prev_value = None
    
    def filter(self, value: np.ndarray, alpha: Optional[float] = None) -> np.ndarray:
        """
        对输入值进行滤波
        
        Args:
            value: 输入值（标量或向量）
            alpha: 可选的动态 alpha 值
            
        Returns:
            滤波后的值
        """
        if alpha is not None:
            self._alpha = alpha
        
        if not self._initialized:
            self._prev_value = value.copy() if isinstance(value, np.ndarray) else np.array(value)
            self._initialized = True
            return self._prev_value.copy()
        
        # 指数平滑
        result = self._alpha * value + (1.0 - self._alpha) * self._prev_value
        self._prev_value = result.copy()
        
        return result
    
    @property
    def has_previous(self) -> bool:
        """是否有历史值"""
        return self._initialized


class OneEuroFilter:
    """
    One Euro Filter (1€ 滤波器)
    
    一种自适应低通滤波器，专为交互式系统设计。
    核心思想：根据信号变化速度动态调整截止频率
    - 慢速移动时：使用低截止频率，强平滑，减少抖动
    - 快速移动时：使用高截止频率，弱平滑，减少延迟
    
    公式:
        fc = min_cutoff + β * |dx/dt|
        
    其中:
        fc: 动态截止频率
        min_cutoff: 最小截止频率（控制静止时的平滑度）
        β: 速度系数（控制对速度的敏感度）
        dx/dt: 信号变化率（速度）
    
    参数调优指南:
        - 如果抖动太多 → 降低 min_cutoff
        - 如果延迟太大 → 增加 beta
        - 如果速度估计不稳定 → 降低 d_cutoff
    
    使用示例:
        filter = OneEuroFilter(min_cutoff=1.0, beta=0.007)
        
        while True:
            raw_position = get_hand_position()
            smooth_position = filter.filter(raw_position)
            draw(smooth_position)
    """
    
    # 预设配置
    PRESET_HAND_TRACKING = FilterConfig(min_cutoff=1.0, beta=0.007, d_cutoff=1.0)
    PRESET_AGGRESSIVE = FilterConfig(min_cutoff=0.5, beta=0.001, d_cutoff=1.0)
    PRESET_RESPONSIVE = FilterConfig(min_cutoff=2.0, beta=0.02, d_cutoff=1.0)
    
    def __init__(
        self,
        min_cutoff: float = 1.0,
        beta: float = 0.007,
        d_cutoff: float = 1.0,
        initial_rate: float = 120.0,
    ):
        """
        初始化 One Euro Filter
        
        Args:
            min_cutoff: 最小截止频率 (Hz)
                        控制静止时的平滑程度，值越小越平滑
                        推荐范围: 0.5 ~ 3.0
            beta: 速度系数
                  控制快速移动时的响应速度，值越大响应越快
                  推荐范围: 0.001 ~ 0.1
            d_cutoff: 导数（速度）滤波器的截止频率 (Hz)
                      用于平滑速度估计
                      推荐值: 1.0
            initial_rate: 初始采样率 (Hz)
                         用于第一帧的计算
        """
        # 验证参数
        self._config = FilterConfig(min_cutoff=min_cutoff, beta=beta, d_cutoff=d_cutoff)
        
        self._min_cutoff = min_cutoff
        self._beta = beta
        self._d_cutoff = d_cutoff
        self._rate = initial_rate
        
        # 位置滤波器（每个维度一个）
        self._x_filter: Optional[LowPassFilter] = None
        
        # 速度滤波器（用于平滑速度估计）
        self._dx_filter: Optional[LowPassFilter] = None
        
        # 状态
        self._prev_value: Optional[np.ndarray] = None
        self._prev_timestamp: Optional[float] = None
        self._initialized = False
        
        # 统计信息
        self._filter_count = 0
        self._total_speed = 0.0
    
    @classmethod
    def from_config(cls, config: FilterConfig, initial_rate: float = 120.0) -> "OneEuroFilter":
        """
        从配置对象创建滤波器
        
        Args:
            config: 滤波器配置
            initial_rate: 初始采样率
            
        Returns:
            OneEuroFilter 实例
        """
        return cls(
            min_cutoff=config.min_cutoff,
            beta=config.beta,
            d_cutoff=config.d_cutoff,
            initial_rate=initial_rate,
        )
    
    @classmethod
    def for_hand_tracking(cls) -> "OneEuroFilter":
        """创建适用于手部追踪的预设滤波器"""
        return cls.from_config(cls.PRESET_HAND_TRACKING)
    
    def reset(self):
        """
        重置滤波器状态
        
        当需要开始新的轨迹时调用此方法，
        例如用户松开后重新捏合。
        """
        self._x_filter = None
        self._dx_filter = None
        self._prev_value = None
        self._prev_timestamp = None
        self._initialized = False
        self._filter_count = 0
        self._total_speed = 0.0
    
    def _compute_dynamic_cutoff(self, speed: float) -> float:
        """
        计算动态截止频率
        
        Args:
            speed: 当前速度（速度模长）
            
        Returns:
            动态截止频率
        """
        return self._min_cutoff + self._beta * speed
    
    def filter(
        self,
        value: Union[np.ndarray, list, tuple],
        timestamp: Optional[float] = None,
    ) -> np.ndarray:
        """
        对输入值进行滤波
        
        Args:
            value: 输入坐标 (x, y, z) 或任意维度向量
            timestamp: 时间戳（秒），如果不提供则使用当前时间
            
        Returns:
            滤波后的坐标
        """
        # 转换为 numpy 数组
        value = np.asarray(value, dtype=np.float64)
        
        # 获取时间戳
        if timestamp is None:
            timestamp = time.time()
        
        # 第一次调用：初始化滤波器
        if not self._initialized:
            self._x_filter = LowPassFilter()
            self._dx_filter = LowPassFilter()
            self._prev_value = value.copy()
            self._prev_timestamp = timestamp
            self._initialized = True
            
            # 初始速度为 0
            dx = np.zeros_like(value)
            self._dx_filter.filter(dx, LowPassFilter.compute_alpha(self._d_cutoff, self._rate))
            
            return self._x_filter.filter(value, 1.0)  # alpha=1 表示无滤波
        
        # 计算采样率
        dt = timestamp - self._prev_timestamp
        if dt <= 0:
            dt = 1.0 / self._rate  # 使用默认采样率
        
        rate = 1.0 / dt
        
        # 计算速度（导数）
        dx = (value - self._prev_value) / dt
        
        # 对速度进行低通滤波以获得平滑的速度估计
        alpha_d = LowPassFilter.compute_alpha(self._d_cutoff, rate)
        dx_smooth = self._dx_filter.filter(dx, alpha_d)
        
        # 计算速度模长
        speed = np.linalg.norm(dx_smooth)
        
        # 更新统计信息
        self._filter_count += 1
        self._total_speed += speed
        
        # 计算动态截止频率
        fc = self._compute_dynamic_cutoff(speed)
        
        # 对位置进行滤波
        alpha = LowPassFilter.compute_alpha(fc, rate)
        result = self._x_filter.filter(value, alpha)
        
        # 更新状态
        self._prev_value = value.copy()
        self._prev_timestamp = timestamp
        
        return result
    
    def filter_batch(self, values: np.ndarray, timestamps: Optional[np.ndarray] = None) -> np.ndarray:
        """
        批量滤波
        
        Args:
            values: 形状为 (N, D) 的数组，N 是样本数，D 是维度
            timestamps: 可选的时间戳数组，形状为 (N,)
            
        Returns:
            滤波后的数组，形状与输入相同
        """
        n_samples = len(values)
        results = np.zeros_like(values)
        
        for i in range(n_samples):
            ts = timestamps[i] if timestamps is not None else None
            results[i] = self.filter(values[i], ts)
        
        return results
    
    @property
    def average_speed(self) -> float:
        """平均速度"""
        if self._filter_count == 0:
            return 0.0
        return self._total_speed / self._filter_count
    
    @property
    def is_initialized(self) -> bool:
        """滤波器是否已初始化"""
        return self._initialized
    
    @property
    def config(self) -> FilterConfig:
        """当前配置"""
        return self._config


class OneEuroFilter3D:
    """
    3D 坐标专用 One Euro Filter
    
    针对 3D 手部追踪优化的封装，提供更便捷的接口。
    """
    
    def __init__(
        self,
        min_cutoff: float = 1.0,
        beta: float = 0.007,
        d_cutoff: float = 1.0,
    ):
        """
        初始化 3D One Euro Filter
        
        Args:
            min_cutoff: 最小截止频率
            beta: 速度系数
            d_cutoff: 导数滤波器截止频率
        """
        self._filter = OneEuroFilter(
            min_cutoff=min_cutoff,
            beta=beta,
            d_cutoff=d_cutoff,
        )
    
    def __call__(self, x: float, y: float, z: float, timestamp: Optional[float] = None) -> Tuple[float, float, float]:
        """
        滤波单个 3D 点
        
        Args:
            x, y, z: 3D 坐标
            timestamp: 可选时间戳
            
        Returns:
            滤波后的 (x, y, z)
        """
        result = self._filter.filter(np.array([x, y, z]), timestamp)
        return float(result[0]), float(result[1]), float(result[2])
    
    def filter(self, point: np.ndarray, timestamp: Optional[float] = None) -> np.ndarray:
        """
        滤波 3D 点（numpy 接口）
        
        Args:
            point: 3D 坐标数组
            timestamp: 可选时间戳
            
        Returns:
            滤波后的坐标
        """
        return self._filter.filter(point, timestamp)
    
    def reset(self):
        """重置滤波器"""
        self._filter.reset()


class SlidingAverageFilter:
    """
    滑动平均滤波器
    
    使用固定窗口大小的移动平均进行平滑。
    比 One Euro Filter 简单，但延迟更大。
    
    适用场景:
        - 对延迟不敏感的应用
        - 需要极高平滑度的场景
        - 作为 One Euro Filter 的备选方案
    """
    
    def __init__(self, window_size: int = 5):
        """
        初始化滑动平均滤波器
        
        Args:
            window_size: 滑动窗口大小，必须为正整数
        """
        if window_size < 1:
            raise ValueError(f"window_size 必须为正整数，当前值: {window_size}")
        
        self._window_size = window_size
        self._buffer: list[np.ndarray] = []
    
    def reset(self):
        """重置滤波器"""
        self._buffer.clear()
    
    def filter(self, value: Union[np.ndarray, list, tuple]) -> np.ndarray:
        """
        对输入值进行滤波
        
        Args:
            value: 输入坐标
            
        Returns:
            滤波后的坐标
        """
        value = np.asarray(value, dtype=np.float64)
        
        # 添加到缓冲区
        self._buffer.append(value)
        
        # 保持窗口大小
        if len(self._buffer) > self._window_size:
            self._buffer.pop(0)
        
        # 计算平均值
        return np.mean(self._buffer, axis=0)
    
    def filter_batch(self, values: np.ndarray) -> np.ndarray:
        """
        批量滤波
        
        Args:
            values: 形状为 (N, D) 的数组
            
        Returns:
            滤波后的数组
        """
        results = np.zeros_like(values)
        for i, v in enumerate(values):
            results[i] = self.filter(v)
        return results
    
    @property
    def window_size(self) -> int:
        """窗口大小"""
        return self._window_size
    
    @property
    def buffer_size(self) -> int:
        """当前缓冲区大小"""
        return len(self._buffer)


class ExponentialMovingAverage:
    """
    指数移动平均滤波器 (EMA)
    
    比滑动平均更节省内存，不需要存储历史数据。
    y[n] = α * x[n] + (1 - α) * y[n-1]
    """
    
    def __init__(self, alpha: float = 0.3):
        """
        初始化 EMA 滤波器
        
        Args:
            alpha: 平滑因子，范围 (0, 1]
                   alpha 越大，对新值的响应越快
        """
        if not 0 < alpha <= 1:
            raise ValueError(f"alpha 必须在 (0, 1] 范围内，当前值: {alpha}")
        
        self._alpha = alpha
        self._value: Optional[np.ndarray] = None
    
    def reset(self):
        """重置滤波器"""
        self._value = None
    
    def filter(self, value: Union[np.ndarray, list, tuple]) -> np.ndarray:
        """
        对输入值进行滤波
        
        Args:
            value: 输入坐标
            
        Returns:
            滤波后的坐标
        """
        value = np.asarray(value, dtype=np.float64)
        
        if self._value is None:
            self._value = value.copy()
        else:
            self._value = self._alpha * value + (1.0 - self._alpha) * self._value
        
        return self._value.copy()
    
    @property
    def alpha(self) -> float:
        """平滑因子"""
        return self._alpha


class DoubleExponentialFilter:
    """
    双指数平滑滤波器
    
    同时平滑位置和趋势（速度），提供更好的预测能力。
    适用于需要预测下一帧位置的场景。
    """
    
    def __init__(self, alpha: float = 0.5, gamma: float = 0.5):
        """
        初始化双指数滤波器
        
        Args:
            alpha: 位置平滑因子
            gamma: 趋势平滑因子
        """
        self._alpha = alpha
        self._gamma = gamma
        self._level: Optional[np.ndarray] = None   # 平滑后的位置
        self._trend: Optional[np.ndarray] = None   # 平滑后的趋势
    
    def reset(self):
        """重置滤波器"""
        self._level = None
        self._trend = None
    
    def filter(self, value: Union[np.ndarray, list, tuple]) -> np.ndarray:
        """
        对输入值进行滤波
        
        Args:
            value: 输入坐标
            
        Returns:
            滤波后的坐标
        """
        value = np.asarray(value, dtype=np.float64)
        
        if self._level is None:
            self._level = value.copy()
            self._trend = np.zeros_like(value)
        else:
            prev_level = self._level.copy()
            
            # 更新 level
            self._level = self._alpha * value + (1 - self._alpha) * (self._level + self._trend)
            
            # 更新 trend
            self._trend = self._gamma * (self._level - prev_level) + (1 - self._gamma) * self._trend
        
        return self._level.copy()
    
    def predict(self, steps: int = 1) -> np.ndarray:
        """
        预测未来位置
        
        Args:
            steps: 预测步数
            
        Returns:
            预测的位置
        """
        if self._level is None:
            return np.zeros(3)
        return self._level + steps * self._trend


# ============================================================
# 测试代码
# ============================================================

def _generate_noisy_trajectory(n_points: int = 200, noise_level: float = 0.02) -> Tuple[np.ndarray, np.ndarray]:
    """
    生成带噪声的测试轨迹
    
    Returns:
        (clean_trajectory, noisy_trajectory)
    """
    t = np.linspace(0, 2 * np.pi, n_points)
    
    # 干净的圆形轨迹
    clean = np.column_stack([
        np.sin(t) * 0.2,           # X
        np.cos(t) * 0.2 + 0.3,     # Y (偏移到上方)
        np.sin(2 * t) * 0.05,      # Z
    ])
    
    # 添加高斯噪声
    noise = np.random.randn(n_points, 3) * noise_level
    noisy = clean + noise
    
    return clean, noisy


def _compute_rmse(a: np.ndarray, b: np.ndarray) -> float:
    """计算均方根误差"""
    return np.sqrt(np.mean((a - b) ** 2))


def test_one_euro_filter():
    """测试 One Euro Filter"""
    print("=" * 60)
    print("One Euro Filter 测试")
    print("=" * 60)
    
    # 生成测试数据
    clean, noisy = _generate_noisy_trajectory(n_points=200, noise_level=0.02)
    
    # 测试不同参数配置
    configs = [
        ("默认配置", 1.0, 0.007),
        ("强平滑", 0.5, 0.001),
        ("快响应", 2.0, 0.02),
    ]
    
    print(f"\n原始噪声水平 (RMSE vs 干净轨迹): {_compute_rmse(noisy, clean):.4f}")
    print("-" * 40)
    
    for name, min_cutoff, beta in configs:
        filter_obj = OneEuroFilter(min_cutoff=min_cutoff, beta=beta)
        
        # 模拟时间戳 (120Hz)
        timestamps = np.arange(len(noisy)) / 120.0
        
        # 滤波
        filtered = filter_obj.filter_batch(noisy, timestamps)
        
        # 计算误差
        rmse_to_clean = _compute_rmse(filtered, clean)
        rmse_to_noisy = _compute_rmse(filtered, noisy)
        
        print(f"{name:12s} (min_cutoff={min_cutoff}, beta={beta})")
        print(f"  - RMSE vs 干净轨迹: {rmse_to_clean:.4f}")
        print(f"  - RMSE vs 噪声轨迹: {rmse_to_noisy:.4f}")
        print(f"  - 平均速度: {filter_obj.average_speed:.4f} m/s")
    
    print("\n✓ One Euro Filter 测试完成")


def test_sliding_average():
    """测试滑动平均滤波器"""
    print("\n" + "=" * 60)
    print("滑动平均滤波器测试")
    print("=" * 60)
    
    clean, noisy = _generate_noisy_trajectory(n_points=100, noise_level=0.02)
    
    for window_size in [3, 5, 10]:
        filter_obj = SlidingAverageFilter(window_size=window_size)
        filtered = filter_obj.filter_batch(noisy)
        
        rmse = _compute_rmse(filtered, clean)
        print(f"窗口大小 {window_size:2d}: RMSE = {rmse:.4f}")
    
    print("\n✓ 滑动平均滤波器测试完成")


def test_real_time_simulation():
    """模拟实时使用场景"""
    print("\n" + "=" * 60)
    print("实时使用模拟")
    print("=" * 60)
    
    filter_3d = OneEuroFilter3D(min_cutoff=1.0, beta=0.007)
    
    # 模拟 10 帧数据
    print("\n模拟手部移动 (10 帧):")
    print("-" * 50)
    
    base_pos = np.array([0.1, 0.2, -0.05])
    
    for i in range(10):
        # 添加随机抖动
        noise = np.random.randn(3) * 0.01
        raw = base_pos + noise + np.array([i * 0.01, 0, 0])  # 缓慢向右移动
        
        # 滤波
        filtered = filter_3d.filter(raw)
        
        print(f"帧 {i+1:2d}: 原始 ({raw[0]:+.3f}, {raw[1]:+.3f}, {raw[2]:+.3f}) "
              f"→ 滤波 ({filtered[0]:+.3f}, {filtered[1]:+.3f}, {filtered[2]:+.3f})")
    
    print("\n✓ 实时模拟完成")


# ============================================================
# 视图变换工具
# ============================================================

class ViewTransform:
    """
    视图变换工具
    
    处理相机变换，将手部坐标从相机空间转换到世界空间
    实现"所见即所拉"的坐标解耦
    """
    
    def __init__(self):
        self.yaw = 0.0      # 水平旋转（弧度）
        self.pitch = 0.0    # 垂直旋转（弧度）
        
        self._view_matrix = np.eye(4)
        self._inverse_view_matrix = np.eye(4)
        self._update_matrices()
    
    def set_angles(self, yaw_deg: float, pitch_deg: float):
        """设置旋转角度（度）"""
        self.yaw = np.radians(yaw_deg)
        self.pitch = np.radians(pitch_deg)
        self._update_matrices()
    
    def _update_matrices(self):
        """更新视图矩阵"""
        cy, sy = np.cos(self.yaw), np.sin(self.yaw)
        cp, sp = np.cos(self.pitch), np.sin(self.pitch)
        
        # Yaw 旋转矩阵 (绕 Y 轴)
        R_yaw = np.array([
            [cy, 0, sy],
            [0, 1, 0],
            [-sy, 0, cy]
        ])
        
        # Pitch 旋转矩阵 (绕 X 轴)
        R_pitch = np.array([
            [1, 0, 0],
            [0, cp, -sp],
            [0, sp, cp]
        ])
        
        R = R_pitch @ R_yaw
        
        self._view_matrix = np.eye(4)
        self._view_matrix[:3, :3] = R
        
        self._inverse_view_matrix = np.eye(4)
        self._inverse_view_matrix[:3, :3] = R.T
    
    def transform_direction(self, direction: np.ndarray) -> np.ndarray:
        """
        将视图空间的方向转换到世界空间
        用于"所见即所拉"：手部移动方向会根据相机旋转进行补偿
        """
        return self._inverse_view_matrix[:3, :3] @ direction
    
    @property
    def inverse_view_matrix(self) -> np.ndarray:
        return self._inverse_view_matrix.copy()


# ============================================================
# 锚点控制器（HoloLens 2 风格）
# ============================================================

class DualAxisAnchorController:
    """
    双轴锚点控制器（HoloLens 2 风格）
    
    实现锚点交互：
    - 捏合瞬间锁定起始点作为锚点
    - 之后的移动都是相对于锚点的增量
    - 松开时保持当前状态
    """
    
    def __init__(self, sensitivity_x: float = 200.0, sensitivity_y: float = 200.0):
        self.anchor_pos: Optional[np.ndarray] = None
        self.anchor_yaw: float = 0.0
        self.anchor_pitch: float = 0.0
        self.is_anchored = False
        
        self.sensitivity_x = sensitivity_x
        self.sensitivity_y = sensitivity_y
        
        self.current_yaw = 0.0
        self.current_pitch = 0.0
    
    def start_anchor(self, pos: np.ndarray, current_yaw: float, current_pitch: float):
        """开始锚定（捏合时调用）"""
        self.anchor_pos = pos.copy()
        self.anchor_yaw = current_yaw
        self.anchor_pitch = current_pitch
        self.is_anchored = True
    
    def update(self, pos: np.ndarray) -> Tuple[float, float]:
        """
        更新并返回新的 yaw 和 pitch
        
        Returns:
            (new_yaw, new_pitch)
        """
        if not self.is_anchored or self.anchor_pos is None:
            return self.current_yaw, self.current_pitch
        
        delta = pos - self.anchor_pos
        
        new_yaw = self.anchor_yaw + delta[0] * self.sensitivity_x
        new_pitch = self.anchor_pitch - delta[1] * self.sensitivity_y
        new_pitch = np.clip(new_pitch, -85, 85)
        
        self.current_yaw = new_yaw
        self.current_pitch = new_pitch
        
        return new_yaw, new_pitch
    
    def end_anchor(self):
        """结束锚定（松开时调用）"""
        self.anchor_yaw = self.current_yaw
        self.anchor_pitch = self.current_pitch
        self.anchor_pos = None
        self.is_anchored = False
    
    def reset(self):
        """重置到初始状态"""
        self.anchor_pos = None
        self.anchor_yaw = 0.0
        self.anchor_pitch = 0.0
        self.current_yaw = 0.0
        self.current_pitch = 0.0
        self.is_anchored = False
    
    def set_angles(self, yaw: float, pitch: float):
        """直接设置角度"""
        self.current_yaw = yaw
        self.current_pitch = pitch
        self.anchor_yaw = yaw
        self.anchor_pitch = pitch


class ZoomAnchorController:
    """
    缩放锚点控制器
    
    双手距离控制缩放，锚点模式
    """
    
    def __init__(self, sensitivity: float = 2.0):
        self.anchor_distance: float = 0.0
        self.anchor_zoom: float = 0.35
        self.is_anchored = False
        self.sensitivity = sensitivity
        self.current_zoom = 0.35
        self.min_zoom = 0.15
        self.max_zoom = 1.0
    
    def start_anchor(self, distance: float, current_zoom: float):
        """开始锚定"""
        self.anchor_distance = distance
        self.anchor_zoom = current_zoom
        self.is_anchored = True
    
    def update(self, distance: float) -> float:
        """更新并返回新的缩放值"""
        if not self.is_anchored:
            return self.current_zoom
        
        delta = distance - self.anchor_distance
        new_zoom = self.anchor_zoom * (1 - delta * self.sensitivity)
        new_zoom = np.clip(new_zoom, self.min_zoom, self.max_zoom)
        self.current_zoom = new_zoom
        return new_zoom
    
    def end_anchor(self):
        """结束锚定"""
        self.anchor_zoom = self.current_zoom
        self.anchor_distance = 0.0
        self.is_anchored = False
    
    def reset(self):
        """重置"""
        self.anchor_distance = 0.0
        self.anchor_zoom = 0.35
        self.current_zoom = 0.35
        self.is_anchored = False


if __name__ == "__main__":
    np.random.seed(42)
    
    test_one_euro_filter()
    test_sliding_average()
    test_real_time_simulation()
    
    print("\n" + "=" * 60)
    print("所有测试完成！")
    print("=" * 60)
