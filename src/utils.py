# -*- coding: utf-8 -*-
"""
通用工具模块
包含坐标映射、数学工具等基础功能
"""

import numpy as np
from typing import Optional, Tuple
from dataclasses import dataclass


@dataclass
class CoordinateSystem:
    """坐标系配置"""
    origin: np.ndarray = None           # 世界坐标系原点
    scale: float = 1.0                   # 缩放因子
    rotation_matrix: np.ndarray = None  # 旋转矩阵
    
    def __post_init__(self):
        if self.origin is None:
            self.origin = np.zeros(3)
        if self.rotation_matrix is None:
            self.rotation_matrix = np.eye(3)


class CoordinateMapper:
    """
    坐标映射器
    
    实现 Leap Motion 坐标系到 Open3D 世界坐标系的转换。
    支持"首触重置"功能：第一次捏合时的坐标设为世界坐标系原点 (0, 0, 0)。
    
    Leap Motion 坐标系:
        - X: 左右（右为正）
        - Y: 上下（上为正）
        - Z: 前后（靠近屏幕为负）
        
    Open3D 坐标系:
        - X: 右
        - Y: 上
        - Z: 向外（朝向用户）
    """
    
    def __init__(
        self,
        scale: float = 2.0,
        auto_reset_origin: bool = True,
    ):
        """
        初始化坐标映射器
        
        Args:
            scale: 坐标缩放因子，用于调整显示大小
            auto_reset_origin: 是否启用首触重置功能
        """
        self.scale = scale
        self.auto_reset_origin = auto_reset_origin
        
        # 原点位置（Leap Motion 坐标系下）
        self._origin: Optional[np.ndarray] = None
        self._origin_set = False
        
        # 坐标变换矩阵（Leap -> Open3D）
        # Leap Motion 的 Z 轴与 Open3D 相反
        self._transform_matrix = np.array([
            [1.0, 0.0, 0.0],   # X -> X
            [0.0, 1.0, 0.0],   # Y -> Y
            [0.0, 0.0, -1.0],  # Z -> -Z
        ])
    
    def set_origin(self, point: np.ndarray):
        """
        手动设置世界坐标系原点
        
        Args:
            point: 原点位置（Leap Motion 坐标系下）
        """
        self._origin = point.copy()
        self._origin_set = True
        print(f"[CoordinateMapper] 原点已设置: ({point[0]:.3f}, {point[1]:.3f}, {point[2]:.3f})")
    
    def reset_origin(self):
        """重置原点（下次捏合时重新设置）"""
        self._origin = None
        self._origin_set = False
        print("[CoordinateMapper] 原点已重置")
    
    def map(
        self,
        point: np.ndarray,
        is_pinching: bool = False,
    ) -> Tuple[np.ndarray, bool]:
        """
        将 Leap Motion 坐标映射到世界坐标
        
        Args:
            point: Leap Motion 坐标系下的点
            is_pinching: 当前是否捏合（用于首触重置）
            
        Returns:
            (映射后的世界坐标, 是否刚刚重置了原点)
        """
        origin_just_set = False
        
        # 首触重置逻辑
        if self.auto_reset_origin and is_pinching and not self._origin_set:
            self.set_origin(point)
            origin_just_set = True
        
        # 如果原点未设置，使用零点
        if self._origin is None:
            origin = np.zeros(3)
        else:
            origin = self._origin
        
        # 相对于原点的位移
        relative_pos = point - origin
        
        # 应用坐标变换
        transformed = self._transform_matrix @ relative_pos
        
        # 应用缩放
        world_pos = transformed * self.scale
        
        return world_pos, origin_just_set
    
    def map_batch(
        self,
        points: np.ndarray,
    ) -> np.ndarray:
        """
        批量映射坐标
        
        Args:
            points: 形状为 (N, 3) 的点集
            
        Returns:
            映射后的点集
        """
        if self._origin is None:
            origin = np.zeros(3)
        else:
            origin = self._origin
        
        relative_pos = points - origin
        transformed = (self._transform_matrix @ relative_pos.T).T
        return transformed * self.scale
    
    def inverse_map(self, world_point: np.ndarray) -> np.ndarray:
        """
        将世界坐标反向映射到 Leap Motion 坐标
        
        Args:
            world_point: 世界坐标系下的点
            
        Returns:
            Leap Motion 坐标系下的点
        """
        if self._origin is None:
            origin = np.zeros(3)
        else:
            origin = self._origin
        
        # 逆缩放
        scaled = world_point / self.scale
        
        # 逆变换（正交矩阵的逆等于转置）
        relative_pos = self._transform_matrix.T @ scaled
        
        # 加回原点偏移
        return relative_pos + origin
    
    @property
    def is_origin_set(self) -> bool:
        """原点是否已设置"""
        return self._origin_set
    
    @property
    def origin(self) -> Optional[np.ndarray]:
        """当前原点位置"""
        return self._origin.copy() if self._origin is not None else None


def normalize_vector(v: np.ndarray) -> np.ndarray:
    """
    归一化向量
    
    Args:
        v: 输入向量
        
    Returns:
        归一化后的单位向量，如果输入为零向量则返回零向量
    """
    norm = np.linalg.norm(v)
    if norm < 1e-10:
        return np.zeros_like(v)
    return v / norm


def compute_velocity(
    positions: list[np.ndarray],
    timestamps: list[float],
) -> np.ndarray:
    """
    计算瞬时速度
    
    Args:
        positions: 位置列表（至少 2 个点）
        timestamps: 对应的时间戳
        
    Returns:
        速度向量 (m/s)
    """
    if len(positions) < 2:
        return np.zeros(3)
    
    dt = timestamps[-1] - timestamps[-2]
    if dt < 1e-10:
        return np.zeros(3)
    
    dp = positions[-1] - positions[-2]
    return dp / dt


def compute_acceleration(
    velocities: list[np.ndarray],
    timestamps: list[float],
) -> np.ndarray:
    """
    计算瞬时加速度
    
    Args:
        velocities: 速度列表（至少 2 个）
        timestamps: 对应的时间戳
        
    Returns:
        加速度向量 (m/s²)
    """
    if len(velocities) < 2:
        return np.zeros(3)
    
    dt = timestamps[-1] - timestamps[-2]
    if dt < 1e-10:
        return np.zeros(3)
    
    dv = velocities[-1] - velocities[-2]
    return dv / dt


def smooth_path(
    points: np.ndarray,
    window_size: int = 5,
) -> np.ndarray:
    """
    使用滑动平均平滑路径
    
    Args:
        points: 形状为 (N, 3) 的点集
        window_size: 滑动窗口大小
        
    Returns:
        平滑后的点集
    """
    if len(points) < window_size:
        return points.copy()
    
    # 使用卷积实现滑动平均
    kernel = np.ones(window_size) / window_size
    
    smoothed = np.zeros_like(points)
    for i in range(3):
        # mode='same' 保持输出长度与输入相同
        smoothed[:, i] = np.convolve(points[:, i], kernel, mode='same')
    
    return smoothed


def points_to_segments(points: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    将点序列转换为线段表示
    
    Args:
        points: 形状为 (N, 3) 的点集
        
    Returns:
        (points, lines) 其中 lines 是形状为 (N-1, 2) 的索引数组
    """
    n = len(points)
    if n < 2:
        return points, np.array([], dtype=np.int32).reshape(-1, 2)
    
    lines = np.column_stack([
        np.arange(n - 1),
        np.arange(1, n)
    ]).astype(np.int32)
    
    return points, lines


def compute_bounding_box(
    points: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    计算点集的包围盒
    
    Args:
        points: 形状为 (N, 3) 的点集
        
    Returns:
        (min_bound, max_bound)
    """
    if len(points) == 0:
        return np.zeros(3), np.zeros(3)
    
    return np.min(points, axis=0), np.max(points, axis=0)


def generate_colors_by_height(
    points: np.ndarray,
    colormap: str = "viridis",
) -> np.ndarray:
    """
    根据高度生成颜色
    
    Args:
        points: 形状为 (N, 3) 的点集
        colormap: matplotlib 色彩映射名称
        
    Returns:
        形状为 (N, 3) 的 RGB 颜色数组
    """
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        # 如果没有 matplotlib，使用简单的渐变
        if len(points) == 0:
            return np.array([]).reshape(-1, 3)
        
        heights = points[:, 1]
        h_min, h_max = heights.min(), heights.max()
        
        if h_max - h_min < 1e-10:
            normalized = np.zeros_like(heights)
        else:
            normalized = (heights - h_min) / (h_max - h_min)
        
        # 简单的蓝->红渐变
        colors = np.zeros((len(points), 3))
        colors[:, 0] = normalized        # R
        colors[:, 2] = 1.0 - normalized  # B
        return colors
    
    if len(points) == 0:
        return np.array([]).reshape(-1, 3)
    
    heights = points[:, 1]
    h_min, h_max = heights.min(), heights.max()
    
    if h_max - h_min < 1e-10:
        normalized = np.zeros_like(heights)
    else:
        normalized = (heights - h_min) / (h_max - h_min)
    
    cmap = plt.get_cmap(colormap)
    colors = cmap(normalized)[:, :3]  # 去掉 alpha 通道
    
    return colors


# 测试代码
if __name__ == "__main__":
    print("=" * 50)
    print("坐标映射器测试")
    print("=" * 50)
    
    mapper = CoordinateMapper(scale=2.0, auto_reset_origin=True)
    
    # 模拟第一次捏合
    first_point = np.array([0.1, 0.2, -0.05])
    world_pos, origin_set = mapper.map(first_point, is_pinching=True)
    print(f"\n首次捏合点: {first_point}")
    print(f"世界坐标: {world_pos}")
    print(f"原点已设置: {origin_set}")
    
    # 后续点
    second_point = np.array([0.15, 0.25, -0.03])
    world_pos2, _ = mapper.map(second_point, is_pinching=True)
    print(f"\n第二个点: {second_point}")
    print(f"世界坐标: {world_pos2}")
    
    # 反向映射
    recovered = mapper.inverse_map(world_pos2)
    print(f"反向映射: {recovered}")
    print(f"误差: {np.linalg.norm(recovered - second_point):.6f}")
    
    print("\n测试完成")
