# -*- coding: utf-8 -*-
"""
几何生成模块
包含点云、线集和网格的生成与处理

功能特性:
1. 点云构建与管理
2. 法向量估计
3. 泊松表面重建
4. 导出为 OBJ 文件
"""

import numpy as np
import open3d as o3d
from typing import Optional, Tuple, List
from dataclasses import dataclass
from pathlib import Path
import time


@dataclass
class ReconstructionResult:
    """重建结果"""
    mesh: o3d.geometry.TriangleMesh     # 生成的网格
    densities: np.ndarray                # 密度值（用于过滤）
    success: bool                        # 是否成功
    message: str                         # 描述信息
    vertex_count: int = 0                # 顶点数
    face_count: int = 0                  # 面数
    processing_time: float = 0.0         # 处理时间（秒）


class GeometryBuilder:
    """
    几何构建器
    
    管理点云数据并提供网格重建功能。
    
    使用示例:
        builder = GeometryBuilder()
        
        # 添加点
        while drawing:
            builder.add_point(position)
        
        # 重建网格
        result = builder.reconstruct_mesh()
        
        if result.success:
            # 导出
            builder.export_mesh("model.obj")
    """
    
    # 默认参数
    DEFAULT_POISSON_DEPTH = 8            # 泊松重建深度
    DEFAULT_DENSITY_THRESHOLD = 0.01     # 密度过滤阈值
    MIN_POINTS_FOR_RECONSTRUCTION = 50   # 重建所需最小点数
    
    def __init__(self):
        """初始化几何构建器"""
        # 点数据
        self._points: List[np.ndarray] = []
        self._colors: List[np.ndarray] = []
        self._normals: List[np.ndarray] = []
        
        # 缓存的几何体
        self._point_cloud: Optional[o3d.geometry.PointCloud] = None
        self._mesh: Optional[o3d.geometry.TriangleMesh] = None
        self._line_set: Optional[o3d.geometry.LineSet] = None
        
        # 状态
        self._points_dirty = True
        self._mesh_dirty = True
    
    def add_point(
        self,
        point: np.ndarray,
        color: Optional[np.ndarray] = None,
        normal: Optional[np.ndarray] = None,
    ):
        """
        添加一个点
        
        Args:
            point: 3D 坐标
            color: RGB 颜色 (0-1)
            normal: 法向量
        """
        self._points.append(point.copy())
        
        if color is not None:
            self._colors.append(color.copy())
        else:
            self._colors.append(np.array([0.5, 0.5, 0.5]))
        
        if normal is not None:
            self._normals.append(normal.copy())
        
        self._points_dirty = True
        self._mesh_dirty = True
    
    def add_points(
        self,
        points: np.ndarray,
        colors: Optional[np.ndarray] = None,
    ):
        """
        批量添加点
        
        Args:
            points: 点数组 (N, 3)
            colors: 颜色数组 (N, 3)
        """
        for i, p in enumerate(points):
            c = colors[i] if colors is not None else None
            self.add_point(p, c)
    
    def clear(self):
        """清空所有数据"""
        self._points.clear()
        self._colors.clear()
        self._normals.clear()
        self._point_cloud = None
        self._mesh = None
        self._line_set = None
        self._points_dirty = True
        self._mesh_dirty = True
    
    def build_point_cloud(self) -> o3d.geometry.PointCloud:
        """
        构建点云
        
        Returns:
            Open3D 点云对象
        """
        if not self._points_dirty and self._point_cloud is not None:
            return self._point_cloud
        
        pc = o3d.geometry.PointCloud()
        
        if len(self._points) > 0:
            pc.points = o3d.utility.Vector3dVector(np.array(self._points))
            
            if len(self._colors) > 0:
                pc.colors = o3d.utility.Vector3dVector(np.array(self._colors))
            
            if len(self._normals) > 0:
                pc.normals = o3d.utility.Vector3dVector(np.array(self._normals))
        
        self._point_cloud = pc
        self._points_dirty = False
        
        return pc
    
    def build_line_set(self) -> o3d.geometry.LineSet:
        """
        构建线集（连接相邻点）
        
        Returns:
            Open3D 线集对象
        """
        ls = o3d.geometry.LineSet()
        
        if len(self._points) > 1:
            points = np.array(self._points)
            n = len(points)
            lines = np.column_stack([
                np.arange(n - 1),
                np.arange(1, n)
            ]).astype(np.int32)
            
            ls.points = o3d.utility.Vector3dVector(points)
            ls.lines = o3d.utility.Vector2iVector(lines)
            
            if len(self._colors) > 1:
                ls.colors = o3d.utility.Vector3dVector(np.array(self._colors[:-1]))
        
        self._line_set = ls
        return ls
    
    def estimate_normals(
        self,
        radius: float = 0.05,
        max_nn: int = 30,
    ) -> bool:
        """
        估计点云法向量
        
        Args:
            radius: 搜索半径
            max_nn: 最大近邻点数
            
        Returns:
            是否成功
        """
        pc = self.build_point_cloud()
        
        if len(pc.points) < 3:
            return False
        
        try:
            pc.estimate_normals(
                search_param=o3d.geometry.KDTreeSearchParamHybrid(
                    radius=radius,
                    max_nn=max_nn
                )
            )
            
            # 朝向一致性
            pc.orient_normals_consistent_tangent_plane(k=15)
            
            # 更新内部法向量列表
            self._normals = [np.array(n) for n in np.asarray(pc.normals)]
            
            return True
            
        except Exception as e:
            print(f"[GeometryBuilder] 法向量估计失败: {e}")
            return False
    
    def reconstruct_mesh(
        self,
        depth: int = DEFAULT_POISSON_DEPTH,
        density_threshold_percentile: float = 0.01,
        smooth_iterations: int = 1,
    ) -> ReconstructionResult:
        """
        使用泊松表面重建生成网格
        
        Args:
            depth: 泊松重建深度（越大越精细，但越慢）
            density_threshold_percentile: 密度过滤阈值百分位
            smooth_iterations: 平滑迭代次数
            
        Returns:
            重建结果
        """
        start_time = time.time()
        
        # 检查点数
        if len(self._points) < self.MIN_POINTS_FOR_RECONSTRUCTION:
            return ReconstructionResult(
                mesh=o3d.geometry.TriangleMesh(),
                densities=np.array([]),
                success=False,
                message=f"点数不足: {len(self._points)} < {self.MIN_POINTS_FOR_RECONSTRUCTION}",
            )
        
        # 构建点云
        pc = self.build_point_cloud()
        
        # 估计法向量（如果没有）
        if not pc.has_normals():
            if not self.estimate_normals():
                return ReconstructionResult(
                    mesh=o3d.geometry.TriangleMesh(),
                    densities=np.array([]),
                    success=False,
                    message="法向量估计失败",
                )
        
        try:
            # 泊松表面重建
            mesh, densities = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(
                pc,
                depth=depth,
                width=0,
                scale=1.1,
                linear_fit=False,
            )
            
            densities = np.asarray(densities)
            
            # 根据密度过滤低密度顶点
            if len(densities) > 0:
                density_threshold = np.quantile(densities, density_threshold_percentile)
                vertices_to_remove = densities < density_threshold
                mesh.remove_vertices_by_mask(vertices_to_remove)
            
            # 清理网格
            mesh.remove_degenerate_triangles()
            mesh.remove_duplicated_triangles()
            mesh.remove_duplicated_vertices()
            mesh.remove_non_manifold_edges()
            
            # 平滑
            if smooth_iterations > 0:
                mesh = mesh.filter_smooth_simple(number_of_iterations=smooth_iterations)
            
            # 计算法向量（用于渲染）
            mesh.compute_vertex_normals()
            
            # 上色（使用点云颜色插值或默认颜色）
            if len(self._colors) > 0:
                # 简单方案：使用平均颜色
                avg_color = np.mean(self._colors, axis=0)
                mesh.paint_uniform_color(avg_color)
            else:
                mesh.paint_uniform_color([0.7, 0.7, 0.8])
            
            processing_time = time.time() - start_time
            
            self._mesh = mesh
            self._mesh_dirty = False
            
            return ReconstructionResult(
                mesh=mesh,
                densities=densities,
                success=True,
                message="重建成功",
                vertex_count=len(mesh.vertices),
                face_count=len(mesh.triangles),
                processing_time=processing_time,
            )
            
        except Exception as e:
            return ReconstructionResult(
                mesh=o3d.geometry.TriangleMesh(),
                densities=np.array([]),
                success=False,
                message=f"重建失败: {e}",
            )
    
    def reconstruct_ball_pivoting(
        self,
        radii: Optional[List[float]] = None,
    ) -> ReconstructionResult:
        """
        使用球旋转算法重建网格（备选方案）
        
        Args:
            radii: 球半径列表
            
        Returns:
            重建结果
        """
        start_time = time.time()
        
        if len(self._points) < self.MIN_POINTS_FOR_RECONSTRUCTION:
            return ReconstructionResult(
                mesh=o3d.geometry.TriangleMesh(),
                densities=np.array([]),
                success=False,
                message=f"点数不足: {len(self._points)}",
            )
        
        pc = self.build_point_cloud()
        
        if not pc.has_normals():
            if not self.estimate_normals():
                return ReconstructionResult(
                    mesh=o3d.geometry.TriangleMesh(),
                    densities=np.array([]),
                    success=False,
                    message="法向量估计失败",
                )
        
        try:
            # 计算合适的球半径
            if radii is None:
                distances = pc.compute_nearest_neighbor_distance()
                avg_dist = np.mean(distances)
                radii = [avg_dist * 0.5, avg_dist, avg_dist * 2]
            
            mesh = o3d.geometry.TriangleMesh.create_from_point_cloud_ball_pivoting(
                pc,
                o3d.utility.DoubleVector(radii)
            )
            
            mesh.compute_vertex_normals()
            
            if len(self._colors) > 0:
                avg_color = np.mean(self._colors, axis=0)
                mesh.paint_uniform_color(avg_color)
            
            processing_time = time.time() - start_time
            
            self._mesh = mesh
            
            return ReconstructionResult(
                mesh=mesh,
                densities=np.array([]),
                success=True,
                message="球旋转重建成功",
                vertex_count=len(mesh.vertices),
                face_count=len(mesh.triangles),
                processing_time=processing_time,
            )
            
        except Exception as e:
            return ReconstructionResult(
                mesh=o3d.geometry.TriangleMesh(),
                densities=np.array([]),
                success=False,
                message=f"球旋转重建失败: {e}",
            )
    
    def create_tube_mesh(
        self,
        radius: float = 0.005,
        resolution: int = 8,
    ) -> ReconstructionResult:
        """
        创建管状网格（沿轨迹生成圆管）
        
        Args:
            radius: 管道半径
            resolution: 圆周分辨率
            
        Returns:
            重建结果
        """
        start_time = time.time()
        
        if len(self._points) < 2:
            return ReconstructionResult(
                mesh=o3d.geometry.TriangleMesh(),
                densities=np.array([]),
                success=False,
                message="至少需要 2 个点",
            )
        
        try:
            points = np.array(self._points)
            n_points = len(points)
            
            # 生成管道顶点
            all_vertices = []
            all_triangles = []
            
            for i in range(n_points):
                # 计算切线方向
                if i == 0:
                    tangent = points[1] - points[0]
                elif i == n_points - 1:
                    tangent = points[-1] - points[-2]
                else:
                    tangent = points[i + 1] - points[i - 1]
                
                tangent = tangent / (np.linalg.norm(tangent) + 1e-10)
                
                # 构建正交基
                if abs(tangent[0]) < 0.9:
                    up = np.array([1, 0, 0])
                else:
                    up = np.array([0, 1, 0])
                
                right = np.cross(tangent, up)
                right = right / (np.linalg.norm(right) + 1e-10)
                up = np.cross(right, tangent)
                
                # 生成圆周顶点
                for j in range(resolution):
                    angle = 2 * np.pi * j / resolution
                    offset = radius * (np.cos(angle) * right + np.sin(angle) * up)
                    vertex = points[i] + offset
                    all_vertices.append(vertex)
                
                # 生成三角形（连接相邻圆环）
                if i > 0:
                    base_curr = i * resolution
                    base_prev = (i - 1) * resolution
                    
                    for j in range(resolution):
                        j_next = (j + 1) % resolution
                        
                        # 两个三角形组成一个四边形
                        all_triangles.append([
                            base_prev + j,
                            base_curr + j,
                            base_curr + j_next
                        ])
                        all_triangles.append([
                            base_prev + j,
                            base_curr + j_next,
                            base_prev + j_next
                        ])
            
            # 创建网格
            mesh = o3d.geometry.TriangleMesh()
            mesh.vertices = o3d.utility.Vector3dVector(np.array(all_vertices))
            mesh.triangles = o3d.utility.Vector3iVector(np.array(all_triangles))
            
            mesh.compute_vertex_normals()
            
            if len(self._colors) > 0:
                avg_color = np.mean(self._colors, axis=0)
                mesh.paint_uniform_color(avg_color)
            else:
                mesh.paint_uniform_color([0.7, 0.7, 0.8])
            
            processing_time = time.time() - start_time
            
            self._mesh = mesh
            
            return ReconstructionResult(
                mesh=mesh,
                densities=np.array([]),
                success=True,
                message="管状网格创建成功",
                vertex_count=len(mesh.vertices),
                face_count=len(mesh.triangles),
                processing_time=processing_time,
            )
            
        except Exception as e:
            return ReconstructionResult(
                mesh=o3d.geometry.TriangleMesh(),
                densities=np.array([]),
                success=False,
                message=f"管状网格创建失败: {e}",
            )
    
    def export_point_cloud(
        self,
        filepath: str,
        format: str = "ply",
    ) -> bool:
        """
        导出点云
        
        Args:
            filepath: 文件路径
            format: 格式 (ply, pcd, xyz)
            
        Returns:
            是否成功
        """
        pc = self.build_point_cloud()
        
        if len(pc.points) == 0:
            print("[GeometryBuilder] 点云为空，无法导出")
            return False
        
        try:
            path = Path(filepath)
            if not path.suffix:
                path = path.with_suffix(f".{format}")
            
            o3d.io.write_point_cloud(str(path), pc)
            print(f"[GeometryBuilder] 点云已导出: {path}")
            return True
            
        except Exception as e:
            print(f"[GeometryBuilder] 导出失败: {e}")
            return False
    
    def export_mesh(
        self,
        filepath: str,
        format: str = "obj",
    ) -> bool:
        """
        导出网格
        
        Args:
            filepath: 文件路径
            format: 格式 (obj, ply, stl, off)
            
        Returns:
            是否成功
        """
        if self._mesh is None:
            print("[GeometryBuilder] 没有可导出的网格")
            return False
        
        try:
            path = Path(filepath)
            if not path.suffix:
                path = path.with_suffix(f".{format}")
            
            # 确保目录存在
            path.parent.mkdir(parents=True, exist_ok=True)
            
            o3d.io.write_triangle_mesh(str(path), self._mesh)
            print(f"[GeometryBuilder] 网格已导出: {path}")
            return True
            
        except Exception as e:
            print(f"[GeometryBuilder] 导出失败: {e}")
            return False
    
    # ==================== 属性 ====================
    
    @property
    def point_count(self) -> int:
        """点数量"""
        return len(self._points)
    
    @property
    def has_mesh(self) -> bool:
        """是否有网格"""
        return self._mesh is not None
    
    @property
    def mesh(self) -> Optional[o3d.geometry.TriangleMesh]:
        """当前网格"""
        return self._mesh
    
    @property
    def points(self) -> np.ndarray:
        """所有点"""
        if len(self._points) == 0:
            return np.array([]).reshape(-1, 3)
        return np.array(self._points)
    
    @property
    def colors(self) -> np.ndarray:
        """所有颜色"""
        if len(self._colors) == 0:
            return np.array([]).reshape(-1, 3)
        return np.array(self._colors)


# ============================================================
# 测试代码
# ============================================================

def test_geometry_builder():
    """测试几何构建器"""
    print("=" * 60)
    print("几何构建器测试")
    print("=" * 60)
    
    builder = GeometryBuilder()
    
    # 生成测试点（球形）
    print("\n1. 生成球形点云...")
    n_points = 500
    phi = np.random.uniform(0, 2 * np.pi, n_points)
    theta = np.random.uniform(0, np.pi, n_points)
    r = 0.1
    
    points = np.column_stack([
        r * np.sin(theta) * np.cos(phi),
        r * np.sin(theta) * np.sin(phi),
        r * np.cos(theta)
    ])
    
    # 添加噪声
    points += np.random.randn(n_points, 3) * 0.005
    
    # 颜色：根据高度
    colors = np.zeros((n_points, 3))
    heights = points[:, 2]
    normalized_heights = (heights - heights.min()) / (heights.max() - heights.min() + 1e-10)
    colors[:, 0] = normalized_heights        # R
    colors[:, 2] = 1 - normalized_heights    # B
    colors[:, 1] = 0.3                        # G
    
    builder.add_points(points, colors)
    print(f"  点数: {builder.point_count}")
    
    # 测试泊松重建
    print("\n2. 泊松表面重建...")
    result = builder.reconstruct_mesh(depth=6)
    
    if result.success:
        print(f"  ✓ 重建成功")
        print(f"    顶点数: {result.vertex_count}")
        print(f"    面数: {result.face_count}")
        print(f"    耗时: {result.processing_time:.3f} 秒")
    else:
        print(f"  ✗ 重建失败: {result.message}")
    
    # 测试管状网格
    print("\n3. 测试管状网格...")
    builder2 = GeometryBuilder()
    
    # 螺旋线
    t = np.linspace(0, 4 * np.pi, 100)
    spiral = np.column_stack([
        np.sin(t) * 0.1,
        t * 0.02,
        np.cos(t) * 0.1
    ])
    
    builder2.add_points(spiral)
    tube_result = builder2.create_tube_mesh(radius=0.01)
    
    if tube_result.success:
        print(f"  ✓ 管状网格创建成功")
        print(f"    顶点数: {tube_result.vertex_count}")
        print(f"    面数: {tube_result.face_count}")
    else:
        print(f"  ✗ 失败: {tube_result.message}")
    
    # 可视化
    print("\n4. 可视化测试...")
    print("  (按 Q 关闭窗口)")
    
    geometries = []
    
    if result.success:
        geometries.append(result.mesh)
    
    if tube_result.success:
        # 移动管状网格以便区分
        tube_mesh = tube_result.mesh
        tube_mesh.translate([0.3, 0, 0])
        geometries.append(tube_mesh)
    
    # 添加坐标轴
    coord_frame = o3d.geometry.TriangleMesh.create_coordinate_frame(size=0.1)
    geometries.append(coord_frame)
    
    if len(geometries) > 1:
        o3d.visualization.draw_geometries(
            geometries,
            window_name="GeometryBuilder Test",
            width=800,
            height=600,
        )
    
    print("\n✓ 几何构建器测试完成")


if __name__ == "__main__":
    test_geometry_builder()
