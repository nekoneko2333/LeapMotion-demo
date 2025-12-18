# -*- coding: utf-8 -*-
"""
网格形变模块
实现基于手势的网格实时形变（捏拉交互）

功能特性:
1. 可变形网格管理
2. KD-Tree 加速顶点查询
3. 拉普拉斯平滑约束
4. 实时形变更新
"""

import numpy as np
import open3d as o3d
from scipy.spatial import cKDTree
from typing import Optional, List, Tuple, Set
from dataclasses import dataclass, field
from enum import Enum, auto
import time


class DeformMode(Enum):
    """形变模式"""
    PULL = auto()      # 拉伸
    PUSH = auto()      # 推压
    SMOOTH = auto()    # 平滑
    INFLATE = auto()   # 膨胀


@dataclass
class DeformState:
    """形变状态"""
    is_active: bool = False              # 是否正在形变
    mode: DeformMode = DeformMode.PULL   # 形变模式
    affected_vertices: Set[int] = field(default_factory=set)  # 受影响的顶点
    anchor_point: Optional[np.ndarray] = None  # 锚点（开始形变时的位置）
    current_point: Optional[np.ndarray] = None # 当前位置


class DeformableMesh:
    """
    可变形网格
    
    管理网格的顶点数据，支持实时形变操作。
    使用 KD-Tree 加速邻近顶点查询。
    
    使用示例:
        mesh = DeformableMesh.create_sphere(radius=0.15, resolution=4)
        
        while running:
            if is_pinching:
                mesh.start_deform(finger_pos, radius=0.05)
                mesh.apply_deform(finger_pos, strength=0.5)
            else:
                mesh.end_deform()
            
            mesh.apply_laplacian_smoothing(iterations=1)
            scene.update_mesh(mesh.get_mesh())
    """
    
    # 默认参数
    DEFAULT_INFLUENCE_RADIUS = 0.05     # 影响半径 (米)
    DEFAULT_DEFORM_STRENGTH = 0.8       # 形变强度
    DEFAULT_FALLOFF_POWER = 2.0         # 衰减指数
    DEFAULT_SMOOTH_FACTOR = 0.3         # 平滑因子
    
    def __init__(
        self,
        mesh: o3d.geometry.TriangleMesh,
        influence_radius: float = DEFAULT_INFLUENCE_RADIUS,
        deform_strength: float = DEFAULT_DEFORM_STRENGTH,
        falloff_power: float = DEFAULT_FALLOFF_POWER,
    ):
        """
        初始化可变形网格
        
        Args:
            mesh: Open3D 三角网格
            influence_radius: 影响半径
            deform_strength: 形变强度 (0-1)
            falloff_power: 距离衰减指数
        """
        self._mesh = mesh
        self.influence_radius = influence_radius
        self.deform_strength = deform_strength
        self.falloff_power = falloff_power
        
        # 提取顶点数据
        self._vertices = np.asarray(mesh.vertices).copy()
        self._original_vertices = self._vertices.copy()
        self._triangles = np.asarray(mesh.triangles).copy()
        
        # 构建 KD-Tree
        self._kdtree: Optional[cKDTree] = None
        self._rebuild_kdtree()
        
        # 构建邻接表（用于拉普拉斯平滑）
        self._adjacency: List[Set[int]] = []
        self._build_adjacency()
        
        # 形变状态
        self._state = DeformState()
        self._deform_history: List[np.ndarray] = []  # 形变历史（用于撤销）
        
        # 统计
        self._deform_count = 0
    
    @classmethod
    def create_sphere(
        cls,
        radius: float = 0.15,
        resolution: int = 4,
        center: np.ndarray = None,
        color: np.ndarray = None,
        **kwargs,
    ) -> "DeformableMesh":
        """
        创建球形可变形网格（粘土原型）
        
        Args:
            radius: 球体半径
            resolution: 细分级别（越高顶点越多）
            center: 球心位置
            color: 颜色
            
        Returns:
            可变形网格实例
        """
        if center is None:
            center = np.array([0.0, 0.0, 0.0])
        if color is None:
            color = np.array([0.8, 0.6, 0.4])  # 粘土色
        
        # 创建二十面体并细分
        mesh = o3d.geometry.TriangleMesh.create_icosahedron(radius=radius)
        mesh = mesh.subdivide_midpoint(number_of_iterations=resolution)
        
        # 移动到指定位置
        mesh.translate(center)
        
        # 计算法向量
        mesh.compute_vertex_normals()
        
        # 设置颜色
        mesh.paint_uniform_color(color)
        
        print(f"[DeformableMesh] 创建球形网格: "
              f"顶点={len(mesh.vertices)}, 面={len(mesh.triangles)}")
        
        return cls(mesh, **kwargs)
    
    @classmethod
    def create_cube(
        cls,
        size: float = 0.2,
        resolution: int = 3,
        center: np.ndarray = None,
        color: np.ndarray = None,
        **kwargs,
    ) -> "DeformableMesh":
        """创建立方体可变形网格"""
        if center is None:
            center = np.array([0.0, 0.0, 0.0])
        if color is None:
            color = np.array([0.7, 0.7, 0.8])
        
        mesh = o3d.geometry.TriangleMesh.create_box(
            width=size, height=size, depth=size
        )
        mesh.translate(center - np.array([size/2, size/2, size/2]))
        mesh = mesh.subdivide_midpoint(number_of_iterations=resolution)
        mesh.compute_vertex_normals()
        mesh.paint_uniform_color(color)
        
        return cls(mesh, **kwargs)
    
    @classmethod
    def create_cylinder(
        cls,
        radius: float = 0.1,
        height: float = 0.3,
        resolution: int = 30,
        center: np.ndarray = None,
        color: np.ndarray = None,
        **kwargs,
    ) -> "DeformableMesh":
        """创建圆柱体可变形网格"""
        if center is None:
            center = np.array([0.0, 0.0, 0.0])
        if color is None:
            color = np.array([0.6, 0.8, 0.7])
        
        mesh = o3d.geometry.TriangleMesh.create_cylinder(
            radius=radius, height=height, resolution=resolution
        )
        mesh.translate(center)
        mesh = mesh.subdivide_midpoint(number_of_iterations=2)
        mesh.compute_vertex_normals()
        mesh.paint_uniform_color(color)
        
        return cls(mesh, **kwargs)
    
    def _rebuild_kdtree(self):
        """重建 KD-Tree"""
        self._kdtree = cKDTree(self._vertices)
    
    def _build_adjacency(self):
        """构建顶点邻接表"""
        n_vertices = len(self._vertices)
        self._adjacency = [set() for _ in range(n_vertices)]
        
        for tri in self._triangles:
            v0, v1, v2 = tri
            self._adjacency[v0].update([v1, v2])
            self._adjacency[v1].update([v0, v2])
            self._adjacency[v2].update([v0, v1])
    
    def get_distance_to_surface(self, point: np.ndarray) -> Tuple[float, int]:
        """
        计算点到网格表面的距离
        
        Args:
            point: 查询点
            
        Returns:
            (距离, 最近顶点索引)
        """
        distance, idx = self._kdtree.query(point)
        return distance, idx
    
    def get_vertices_in_radius(
        self,
        point: np.ndarray,
        radius: Optional[float] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        获取指定半径内的顶点
        
        Args:
            point: 中心点
            radius: 搜索半径
            
        Returns:
            (顶点索引数组, 距离数组)
        """
        if radius is None:
            radius = self.influence_radius
        
        indices = self._kdtree.query_ball_point(point, radius)
        
        if len(indices) == 0:
            return np.array([], dtype=int), np.array([])
        
        indices = np.array(indices)
        distances = np.linalg.norm(self._vertices[indices] - point, axis=1)
        
        return indices, distances
    
    def compute_weights(
        self,
        distances: np.ndarray,
        max_distance: Optional[float] = None,
    ) -> np.ndarray:
        """
        计算距离权重（用于平滑衰减）
        
        Args:
            distances: 距离数组
            max_distance: 最大距离
            
        Returns:
            权重数组 (0-1)
        """
        if max_distance is None:
            max_distance = self.influence_radius
        
        # 归一化距离
        normalized = distances / max_distance
        
        # 平滑衰减：使用余弦函数或指数衰减
        # weights = np.cos(normalized * np.pi / 2) ** self.falloff_power
        weights = (1 - normalized) ** self.falloff_power
        
        return np.clip(weights, 0, 1)
    
    def start_deform(
        self,
        point: np.ndarray,
        radius: Optional[float] = None,
        mode: DeformMode = DeformMode.PULL,
    ) -> bool:
        """
        开始形变操作
        
        Args:
            point: 起始点（指尖位置）
            radius: 影响半径
            mode: 形变模式
            
        Returns:
            是否成功开始形变
        """
        if radius is None:
            radius = self.influence_radius
        
        # 查找影响范围内的顶点
        indices, distances = self.get_vertices_in_radius(point, radius)
        
        if len(indices) == 0:
            return False
        
        # 保存当前状态（用于撤销）
        self._deform_history.append(self._vertices.copy())
        if len(self._deform_history) > 20:  # 限制历史数量
            self._deform_history.pop(0)
        
        # 更新状态
        self._state.is_active = True
        self._state.mode = mode
        self._state.affected_vertices = set(indices)
        self._state.anchor_point = point.copy()
        self._state.current_point = point.copy()
        
        self._deform_count += 1
        
        return True
    
    def apply_deform(
        self,
        point: np.ndarray,
        strength: Optional[float] = None,
    ):
        """
        应用形变
        
        Args:
            point: 当前点（指尖位置）
            strength: 形变强度
        """
        if not self._state.is_active:
            return
        
        if strength is None:
            strength = self.deform_strength
        
        # 计算位移
        displacement = point - self._state.current_point
        
        if np.linalg.norm(displacement) < 1e-6:
            return
        
        # 获取影响范围内的顶点
        indices, distances = self.get_vertices_in_radius(
            self._state.current_point,
            self.influence_radius
        )
        
        if len(indices) == 0:
            self._state.current_point = point.copy()
            return
        
        # 计算权重
        weights = self.compute_weights(distances)
        
        # 根据模式应用形变
        if self._state.mode == DeformMode.PULL:
            # 拉伸：顶点跟随移动
            for i, idx in enumerate(indices):
                self._vertices[idx] += displacement * weights[i] * strength
                self._state.affected_vertices.add(idx)
        
        elif self._state.mode == DeformMode.PUSH:
            # 推压：沿法向量方向移动
            normals = np.asarray(self._mesh.vertex_normals)
            for i, idx in enumerate(indices):
                push_dir = -normals[idx]  # 向内推
                push_amount = np.dot(displacement, push_dir)
                self._vertices[idx] += push_dir * push_amount * weights[i] * strength
                self._state.affected_vertices.add(idx)
        
        elif self._state.mode == DeformMode.SMOOTH:
            # 平滑：对影响区域执行拉普拉斯平滑
            for idx in indices:
                self._state.affected_vertices.add(idx)
            # 立即应用局部平滑
            self.apply_laplacian_smoothing(
                iterations=1,
                factor=0.5 * strength,
                vertex_subset=set(indices),
            )
        
        elif self._state.mode == DeformMode.INFLATE:
            # 膨胀：沿法向量向外移动
            normals = np.asarray(self._mesh.vertex_normals)
            move_amount = np.linalg.norm(displacement)
            for i, idx in enumerate(indices):
                self._vertices[idx] += normals[idx] * move_amount * weights[i] * strength
                self._state.affected_vertices.add(idx)
        
        # 更新当前点
        self._state.current_point = point.copy()
        
        # 标记需要重建 KD-Tree
        self._rebuild_kdtree()
    
    def end_deform(self):
        """结束形变操作"""
        if self._state.is_active:
            # 对受影响区域应用额外平滑
            if len(self._state.affected_vertices) > 0:
                self.apply_laplacian_smoothing(
                    iterations=2,
                    vertex_subset=self._state.affected_vertices,
                    factor=0.3,
                )
        
        self._state.is_active = False
        self._state.affected_vertices.clear()
        self._state.anchor_point = None
        self._state.current_point = None
    
    def apply_laplacian_smoothing(
        self,
        iterations: int = 1,
        factor: float = DEFAULT_SMOOTH_FACTOR,
        vertex_subset: Optional[Set[int]] = None,
    ):
        """
        应用拉普拉斯平滑
        
        防止拉伸时网格撕裂或出现尖锐突起。
        
        Args:
            iterations: 迭代次数
            factor: 平滑因子 (0-1)，越大越平滑
            vertex_subset: 只对指定顶点进行平滑（None 表示全部）
        """
        if vertex_subset is not None:
            # 扩展到邻居
            extended_subset = set(vertex_subset)
            for v in vertex_subset:
                extended_subset.update(self._adjacency[v])
            indices = list(extended_subset)
        else:
            indices = range(len(self._vertices))
        
        for _ in range(iterations):
            new_positions = self._vertices.copy()
            
            for idx in indices:
                neighbors = self._adjacency[idx]
                if len(neighbors) == 0:
                    continue
                
                # 计算邻居的平均位置
                neighbor_positions = self._vertices[list(neighbors)]
                centroid = np.mean(neighbor_positions, axis=0)
                
                # 向心移动
                new_positions[idx] = (
                    self._vertices[idx] * (1 - factor) + centroid * factor
                )
            
            self._vertices = new_positions
        
        self._rebuild_kdtree()
    
    def apply_global_smoothing(self, iterations: int = 1, factor: float = 0.2):
        """对整个网格应用轻度平滑"""
        self.apply_laplacian_smoothing(iterations, factor, vertex_subset=None)
    
    def reset_to_original(self):
        """重置到原始形状"""
        self._vertices = self._original_vertices.copy()
        self._rebuild_kdtree()
        self._deform_history.clear()
        print("[DeformableMesh] 已重置到原始形状")
    
    def undo(self) -> bool:
        """撤销上一次形变"""
        if len(self._deform_history) == 0:
            return False
        
        self._vertices = self._deform_history.pop()
        self._rebuild_kdtree()
        return True
    
    def update_mesh(self):
        """将顶点变化同步到网格对象"""
        self._mesh.vertices = o3d.utility.Vector3dVector(self._vertices)
        self._mesh.compute_vertex_normals()
    
    def get_mesh(self) -> o3d.geometry.TriangleMesh:
        """获取更新后的网格"""
        self.update_mesh()
        return self._mesh
    
    def export(self, filepath: str) -> bool:
        """导出网格"""
        try:
            self.update_mesh()
            o3d.io.write_triangle_mesh(filepath, self._mesh)
            print(f"[DeformableMesh] 已导出: {filepath}")
            return True
        except Exception as e:
            print(f"[DeformableMesh] 导出失败: {e}")
            return False
    
    # ==================== 属性 ====================
    
    @property
    def vertex_count(self) -> int:
        """顶点数量"""
        return len(self._vertices)
    
    @property
    def face_count(self) -> int:
        """面数量"""
        return len(self._triangles)
    
    @property
    def is_deforming(self) -> bool:
        """是否正在形变"""
        return self._state.is_active
    
    @property
    def deform_count(self) -> int:
        """形变操作次数"""
        return self._deform_count
    
    @property
    def center(self) -> np.ndarray:
        """网格中心"""
        return np.mean(self._vertices, axis=0)
    
    @property
    def bounds(self) -> Tuple[np.ndarray, np.ndarray]:
        """包围盒"""
        return np.min(self._vertices, axis=0), np.max(self._vertices, axis=0)


class DeformController:
    """
    形变控制器
    
    管理形变交互的高级逻辑，包括：
    - 手势状态管理
    - 形变模式切换
    - 平滑约束调度
    
    使用示例:
        controller = DeformController(deformable_mesh)
        
        while running:
            controller.update(finger_pos, is_pinching)
            mesh = controller.get_updated_mesh()
    """
    
    # 配置
    PROXIMITY_THRESHOLD = 0.08    # 接近阈值（开始形变的距离）
    DEFORM_RADIUS = 0.06          # 形变影响半径
    SMOOTH_INTERVAL = 5           # 每 N 帧执行一次全局平滑
    
    def __init__(
        self,
        mesh: DeformableMesh,
        proximity_threshold: float = PROXIMITY_THRESHOLD,
        deform_radius: float = DEFORM_RADIUS,
    ):
        """
        初始化形变控制器
        
        Args:
            mesh: 可变形网格
            proximity_threshold: 接近阈值
            deform_radius: 形变影响半径
        """
        self.mesh = mesh
        self.proximity_threshold = proximity_threshold
        self.deform_radius = deform_radius
        
        # 状态
        self._was_pinching = False
        self._was_near_surface = False
        self._frame_count = 0
        
        # 形变模式
        self._current_mode = DeformMode.PULL
    
    def set_mode(self, mode: DeformMode):
        """设置形变模式"""
        self._current_mode = mode
        print(f"[DeformController] 模式: {mode.name}")
    
    def update(
        self,
        finger_pos: np.ndarray,
        is_pinching: bool,
        thumb_pos: Optional[np.ndarray] = None,
    ) -> bool:
        """
        更新形变状态
        
        Args:
            finger_pos: 食指位置
            is_pinching: 是否捏合
            thumb_pos: 拇指位置（可选，用于计算捏合点）
            
        Returns:
            是否发生了形变
        """
        self._frame_count += 1
        
        # 计算操作点（捏合时使用中点）
        if thumb_pos is not None and is_pinching:
            action_point = (finger_pos + thumb_pos) / 2
        else:
            action_point = finger_pos
        
        # 检查距离
        distance, nearest_idx = self.mesh.get_distance_to_surface(action_point)
        is_near_surface = distance < self.proximity_threshold
        
        # 状态转换逻辑
        deformed = False
        
        if is_pinching and is_near_surface:
            if not self.mesh.is_deforming:
                # 开始新的形变
                self.mesh.start_deform(
                    action_point,
                    radius=self.deform_radius,
                    mode=self._current_mode,
                )
            
            # 持续形变
            self.mesh.apply_deform(action_point)
            deformed = True
            
        elif self.mesh.is_deforming:
            # 结束形变（松开或离开表面）
            self.mesh.end_deform()
        
        # 定期全局平滑（防止累积变形导致网格质量下降）
        if self._frame_count % self.SMOOTH_INTERVAL == 0:
            if not self.mesh.is_deforming:
                self.mesh.apply_global_smoothing(iterations=1, factor=0.1)
        
        # 更新状态
        self._was_pinching = is_pinching
        self._was_near_surface = is_near_surface
        
        return deformed
    
    def get_updated_mesh(self) -> o3d.geometry.TriangleMesh:
        """获取更新后的网格"""
        return self.mesh.get_mesh()
    
    def reset(self):
        """重置网格到原始状态"""
        self.mesh.reset_to_original()
    
    def undo(self) -> bool:
        """撤销上一次形变"""
        return self.mesh.undo()
    
    @property
    def is_active(self) -> bool:
        """是否正在形变"""
        return self.mesh.is_deforming
    
    @property
    def mode(self) -> DeformMode:
        """当前形变模式"""
        return self._current_mode


# ============================================================
# 测试代码
# ============================================================

def test_deformable_mesh():
    """测试可变形网格"""
    print("=" * 60)
    print("可变形网格测试")
    print("按住鼠标左键拖动进行形变")
    print("R: 重置, Z: 撤销, Q: 退出")
    print("=" * 60)
    
    # 创建球形网格
    mesh = DeformableMesh.create_sphere(radius=0.15, resolution=4)
    print(f"顶点数: {mesh.vertex_count}, 面数: {mesh.face_count}")
    
    # 模拟形变
    print("\n模拟拉伸形变...")
    
    # 开始形变
    start_point = np.array([0.15, 0.0, 0.0])
    mesh.start_deform(start_point, radius=0.06)
    
    # 逐步拉伸
    for i in range(10):
        current = start_point + np.array([i * 0.01, 0, 0])
        mesh.apply_deform(current)
    
    # 结束形变
    mesh.end_deform()
    
    print(f"形变后中心: {mesh.center}")
    print(f"包围盒: {mesh.bounds}")
    
    # 可视化
    print("\n显示结果...")
    coord_frame = o3d.geometry.TriangleMesh.create_coordinate_frame(size=0.1)
    o3d.visualization.draw_geometries(
        [mesh.get_mesh(), coord_frame],
        window_name="DeformableMesh Test",
        width=800,
        height=600,
    )
    
    print("\n✓ 测试完成")


if __name__ == "__main__":
    test_deformable_mesh()
