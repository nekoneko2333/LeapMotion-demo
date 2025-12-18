# -*- coding: utf-8 -*-
"""
Open3D 场景管理器
封装 3D 渲染窗口和动态几何体管理

功能特性:
1. 实时更新点云和线集
2. 坐标轴显示
3. 相机视角控制
4. 键盘交互支持
"""

import numpy as np
import open3d as o3d
from typing import Optional, List, Dict, Callable, Tuple
from dataclasses import dataclass, field
from enum import Enum, auto
import time


class GeometryType(Enum):
    """几何体类型"""
    POINT_CLOUD = auto()
    LINE_SET = auto()
    TRIANGLE_MESH = auto()
    COORDINATE_FRAME = auto()


@dataclass
class GeometryHandle:
    """几何体句柄"""
    name: str
    geometry: o3d.geometry.Geometry3D
    geometry_type: GeometryType
    visible: bool = True
    added_to_scene: bool = False


@dataclass
class CameraSettings:
    """相机设置"""
    lookat: np.ndarray = field(default_factory=lambda: np.array([0.0, 0.0, 0.0]))
    front: np.ndarray = field(default_factory=lambda: np.array([0.0, 0.0, 1.0]))
    up: np.ndarray = field(default_factory=lambda: np.array([0.0, 1.0, 0.0]))
    zoom: float = 0.5


class SceneManager:
    """
    Open3D 场景管理器
    
    封装 Open3D 可视化器，提供：
    - 动态几何体管理（添加、更新、删除）
    - 实时点云和线集更新
    - 键盘回调注册
    - 相机视角控制
    
    使用示例:
        scene = SceneManager(window_name="3D Drawing")
        scene.initialize()
        
        # 创建点云
        pc_handle = scene.create_point_cloud("drawing")
        
        while scene.is_running:
            # 更新点云
            scene.update_point_cloud("drawing", new_points, colors)
            
            # 渲染一帧
            scene.render_frame()
        
        scene.destroy()
    """
    
    # 默认窗口设置
    DEFAULT_WINDOW_WIDTH = 1280
    DEFAULT_WINDOW_HEIGHT = 720
    DEFAULT_WINDOW_NAME = "Air Sculpting - 3D 空中建模"
    
    # 默认颜色
    DEFAULT_POINT_COLOR = np.array([0.2, 0.6, 1.0])      # 蓝色
    DEFAULT_LINE_COLOR = np.array([1.0, 0.5, 0.0])       # 橙色
    DEFAULT_MESH_COLOR = np.array([0.8, 0.8, 0.8])       # 灰色
    BACKGROUND_COLOR = np.array([0.1, 0.1, 0.15])        # 深灰蓝
    
    def __init__(
        self,
        window_name: str = DEFAULT_WINDOW_NAME,
        width: int = DEFAULT_WINDOW_WIDTH,
        height: int = DEFAULT_WINDOW_HEIGHT,
        show_coordinate_frame: bool = True,
        coordinate_frame_size: float = 0.1,
    ):
        """
        初始化场景管理器
        
        Args:
            window_name: 窗口标题
            width: 窗口宽度
            height: 窗口高度
            show_coordinate_frame: 是否显示坐标轴
            coordinate_frame_size: 坐标轴大小
        """
        self.window_name = window_name
        self.width = width
        self.height = height
        self.show_coordinate_frame = show_coordinate_frame
        self.coordinate_frame_size = coordinate_frame_size
        
        # Open3D 可视化器
        self._vis: Optional[o3d.visualization.VisualizerWithKeyCallback] = None
        self._initialized = False
        self._running = False
        
        # 几何体管理
        self._geometries: Dict[str, GeometryHandle] = {}
        
        # 键盘回调
        self._key_callbacks: Dict[int, Callable[[], bool]] = {}
        
        # 渲染统计
        self._frame_count = 0
        self._last_fps_time = time.time()
        self._fps = 0.0
    
    def initialize(self) -> bool:
        """
        初始化场景
        
        Returns:
            是否初始化成功
        """
        if self._initialized:
            return True
        
        try:
            # 创建带键盘回调的可视化器
            self._vis = o3d.visualization.VisualizerWithKeyCallback()
            self._vis.create_window(
                window_name=self.window_name,
                width=self.width,
                height=self.height,
            )
            
            # 设置渲染选项
            render_opt = self._vis.get_render_option()
            render_opt.background_color = self.BACKGROUND_COLOR
            render_opt.point_size = 5.0
            render_opt.line_width = 2.0
            render_opt.show_coordinate_frame = False  # 我们自己添加
            
            # 添加坐标轴
            if self.show_coordinate_frame:
                self._add_coordinate_frame()
            
            # 设置默认相机
            self._setup_default_camera()
            
            self._initialized = True
            self._running = True
            
            print(f"[SceneManager] 窗口已创建: {self.window_name}")
            return True
            
        except Exception as e:
            print(f"[SceneManager] 初始化失败: {e}")
            return False
    
    def _add_coordinate_frame(self):
        """添加坐标轴"""
        coord_frame = o3d.geometry.TriangleMesh.create_coordinate_frame(
            size=self.coordinate_frame_size,
            origin=[0, 0, 0]
        )
        
        handle = GeometryHandle(
            name="_coordinate_frame",
            geometry=coord_frame,
            geometry_type=GeometryType.COORDINATE_FRAME,
            visible=True,
        )
        
        self._vis.add_geometry(coord_frame)
        handle.added_to_scene = True
        self._geometries["_coordinate_frame"] = handle
    
    def _setup_default_camera(self):
        """设置默认相机视角"""
        # 获取视图控制
        view_ctrl = self._vis.get_view_control()
        
        # 设置初始视角（从斜上方观察）
        view_ctrl.set_front([0.5, -0.3, -0.8])
        view_ctrl.set_lookat([0.0, 0.0, 0.0])
        view_ctrl.set_up([0.0, 1.0, 0.0])
        view_ctrl.set_zoom(0.5)
    
    def set_camera(self, settings: CameraSettings):
        """
        设置相机参数
        
        Args:
            settings: 相机设置
        """
        if not self._initialized:
            return
        
        view_ctrl = self._vis.get_view_control()
        view_ctrl.set_front(settings.front)
        view_ctrl.set_lookat(settings.lookat)
        view_ctrl.set_up(settings.up)
        view_ctrl.set_zoom(settings.zoom)
    
    def reset_camera(self):
        """重置相机到默认视角"""
        if not self._initialized:
            return
        
        self._vis.reset_view_point(True)
    
    # ==================== 几何体管理 ====================
    
    def create_point_cloud(
        self,
        name: str,
        points: Optional[np.ndarray] = None,
        colors: Optional[np.ndarray] = None,
    ) -> bool:
        """
        创建点云
        
        Args:
            name: 点云名称（唯一标识）
            points: 初始点坐标 (N, 3)
            colors: 初始颜色 (N, 3)，范围 [0, 1]
            
        Returns:
            是否创建成功
        """
        if name in self._geometries:
            print(f"[SceneManager] 点云 '{name}' 已存在")
            return False
        
        pc = o3d.geometry.PointCloud()
        
        if points is not None and len(points) > 0:
            pc.points = o3d.utility.Vector3dVector(points)
            
            if colors is not None and len(colors) > 0:
                pc.colors = o3d.utility.Vector3dVector(colors)
            else:
                # 使用默认颜色
                default_colors = np.tile(self.DEFAULT_POINT_COLOR, (len(points), 1))
                pc.colors = o3d.utility.Vector3dVector(default_colors)
        
        handle = GeometryHandle(
            name=name,
            geometry=pc,
            geometry_type=GeometryType.POINT_CLOUD,
            visible=True,
        )
        
        self._geometries[name] = handle
        return True
    
    def create_line_set(
        self,
        name: str,
        points: Optional[np.ndarray] = None,
        lines: Optional[np.ndarray] = None,
        colors: Optional[np.ndarray] = None,
    ) -> bool:
        """
        创建线集
        
        Args:
            name: 线集名称
            points: 顶点坐标 (N, 3)
            lines: 线段索引 (M, 2)
            colors: 线段颜色 (M, 3)
            
        Returns:
            是否创建成功
        """
        if name in self._geometries:
            print(f"[SceneManager] 线集 '{name}' 已存在")
            return False
        
        ls = o3d.geometry.LineSet()
        
        if points is not None and len(points) > 0:
            ls.points = o3d.utility.Vector3dVector(points)
            
            if lines is not None and len(lines) > 0:
                ls.lines = o3d.utility.Vector2iVector(lines)
                
                if colors is not None and len(colors) > 0:
                    ls.colors = o3d.utility.Vector3dVector(colors)
                else:
                    default_colors = np.tile(self.DEFAULT_LINE_COLOR, (len(lines), 1))
                    ls.colors = o3d.utility.Vector3dVector(default_colors)
        
        handle = GeometryHandle(
            name=name,
            geometry=ls,
            geometry_type=GeometryType.LINE_SET,
            visible=True,
        )
        
        self._geometries[name] = handle
        return True
    
    def update_point_cloud(
        self,
        name: str,
        points: np.ndarray,
        colors: Optional[np.ndarray] = None,
    ) -> bool:
        """
        更新点云数据
        
        Args:
            name: 点云名称
            points: 新的点坐标
            colors: 新的颜色（可选）
            
        Returns:
            是否更新成功
        """
        if name not in self._geometries:
            return False
        
        handle = self._geometries[name]
        if handle.geometry_type != GeometryType.POINT_CLOUD:
            return False
        
        pc = handle.geometry
        
        if len(points) > 0:
            pc.points = o3d.utility.Vector3dVector(points)
            
            if colors is not None and len(colors) > 0:
                pc.colors = o3d.utility.Vector3dVector(colors)
            elif len(pc.colors) != len(points):
                # 重新生成默认颜色
                default_colors = np.tile(self.DEFAULT_POINT_COLOR, (len(points), 1))
                pc.colors = o3d.utility.Vector3dVector(default_colors)
        else:
            pc.points = o3d.utility.Vector3dVector([])
            pc.colors = o3d.utility.Vector3dVector([])
        
        # 确保几何体已添加到场景
        if not handle.added_to_scene and len(points) > 0:
            self._vis.add_geometry(pc)
            handle.added_to_scene = True
            self._vis.reset_view_point(True)
        elif handle.added_to_scene:
            self._vis.update_geometry(pc)
        
        return True
    
    def update_line_set(
        self,
        name: str,
        points: np.ndarray,
        lines: np.ndarray,
        colors: Optional[np.ndarray] = None,
    ) -> bool:
        """
        更新线集数据
        
        Args:
            name: 线集名称
            points: 新的顶点坐标
            lines: 新的线段索引
            colors: 新的颜色（可选）
            
        Returns:
            是否更新成功
        """
        if name not in self._geometries:
            return False
        
        handle = self._geometries[name]
        if handle.geometry_type != GeometryType.LINE_SET:
            return False
        
        ls = handle.geometry
        
        if len(points) > 0:
            ls.points = o3d.utility.Vector3dVector(points)
            
            if len(lines) > 0:
                ls.lines = o3d.utility.Vector2iVector(lines)
                
                if colors is not None and len(colors) > 0:
                    ls.colors = o3d.utility.Vector3dVector(colors)
                elif len(ls.colors) != len(lines):
                    default_colors = np.tile(self.DEFAULT_LINE_COLOR, (len(lines), 1))
                    ls.colors = o3d.utility.Vector3dVector(default_colors)
        else:
            ls.points = o3d.utility.Vector3dVector([])
            ls.lines = o3d.utility.Vector2iVector([])
            ls.colors = o3d.utility.Vector3dVector([])
        
        # 确保几何体已添加到场景
        if not handle.added_to_scene and len(points) > 1:
            self._vis.add_geometry(ls)
            handle.added_to_scene = True
            self._vis.reset_view_point(True)
        elif handle.added_to_scene:
            self._vis.update_geometry(ls)
        
        return True
    
    def add_mesh(
        self,
        name: str,
        mesh: o3d.geometry.TriangleMesh,
    ) -> bool:
        """
        添加三角网格
        
        Args:
            name: 网格名称
            mesh: Open3D 三角网格
            
        Returns:
            是否添加成功
        """
        if name in self._geometries:
            # 移除旧的
            self.remove_geometry(name)
        
        handle = GeometryHandle(
            name=name,
            geometry=mesh,
            geometry_type=GeometryType.TRIANGLE_MESH,
            visible=True,
        )
        
        self._vis.add_geometry(mesh)
        handle.added_to_scene = True
        self._geometries[name] = handle
        
        return True
    
    def remove_geometry(self, name: str) -> bool:
        """
        移除几何体
        
        Args:
            name: 几何体名称
            
        Returns:
            是否移除成功
        """
        if name not in self._geometries:
            return False
        
        handle = self._geometries[name]
        
        if handle.added_to_scene:
            self._vis.remove_geometry(handle.geometry)
        
        del self._geometries[name]
        return True
    
    def clear_all(self, keep_coordinate_frame: bool = True):
        """
        清空所有几何体
        
        Args:
            keep_coordinate_frame: 是否保留坐标轴
        """
        names_to_remove = []
        
        for name in self._geometries:
            if keep_coordinate_frame and name == "_coordinate_frame":
                continue
            names_to_remove.append(name)
        
        for name in names_to_remove:
            self.remove_geometry(name)
    
    def get_geometry(self, name: str) -> Optional[o3d.geometry.Geometry3D]:
        """获取几何体"""
        if name in self._geometries:
            return self._geometries[name].geometry
        return None
    
    # ==================== 键盘回调 ====================
    
    def register_key_callback(self, key: int, callback: Callable[[], bool]):
        """
        注册键盘回调
        
        Args:
            key: 键码（使用 ord('A') 获取）
            callback: 回调函数，返回 True 表示继续运行
        """
        self._key_callbacks[key] = callback
        
        if self._initialized:
            self._vis.register_key_callback(key, lambda vis: callback())
    
    def register_key_callbacks_batch(self, callbacks: Dict[int, Callable[[], bool]]):
        """批量注册键盘回调"""
        for key, callback in callbacks.items():
            self.register_key_callback(key, callback)
    
    def _setup_registered_callbacks(self):
        """设置已注册的回调"""
        for key, callback in self._key_callbacks.items():
            self._vis.register_key_callback(key, lambda vis, cb=callback: cb())
    
    # ==================== 渲染循环 ====================
    
    def render_frame(self) -> bool:
        """
        渲染一帧
        
        Returns:
            窗口是否仍然打开
        """
        if not self._initialized or not self._running:
            return False
        
        # 处理事件
        self._running = self._vis.poll_events()
        
        if self._running:
            self._vis.update_renderer()
        
        # 更新 FPS
        self._frame_count += 1
        current_time = time.time()
        if current_time - self._last_fps_time >= 1.0:
            self._fps = self._frame_count / (current_time - self._last_fps_time)
            self._frame_count = 0
            self._last_fps_time = current_time
        
        return self._running
    
    def run_blocking(self):
        """阻塞运行（用于简单场景）"""
        if not self._initialized:
            self.initialize()
        
        self._vis.run()
        self._running = False
    
    def destroy(self):
        """销毁窗口"""
        if self._vis is not None:
            self._vis.destroy_window()
            self._vis = None
        
        self._initialized = False
        self._running = False
        self._geometries.clear()
        
        print("[SceneManager] 窗口已销毁")
    
    # ==================== 属性 ====================
    
    @property
    def is_running(self) -> bool:
        """窗口是否仍在运行"""
        return self._running
    
    @property
    def is_initialized(self) -> bool:
        """是否已初始化"""
        return self._initialized
    
    @property
    def fps(self) -> float:
        """当前帧率"""
        return self._fps
    
    @property
    def geometry_count(self) -> int:
        """几何体数量"""
        return len(self._geometries)


class DrawingCanvas:
    """
    绘图画布
    
    高级封装，专门用于实时绘制轨迹。
    管理点云和线集的同步更新。
    
    使用示例:
        scene = SceneManager()
        scene.initialize()
        
        canvas = DrawingCanvas(scene)
        
        while scene.is_running:
            if is_drawing:
                canvas.add_point(position)
            
            canvas.update()
            scene.render_frame()
    """
    
    def __init__(
        self,
        scene: SceneManager,
        point_cloud_name: str = "drawing_points",
        line_set_name: str = "drawing_lines",
        show_points: bool = True,
        show_lines: bool = True,
        point_color: Optional[np.ndarray] = None,
        line_color: Optional[np.ndarray] = None,
    ):
        """
        初始化绘图画布
        
        Args:
            scene: 场景管理器
            point_cloud_name: 点云名称
            line_set_name: 线集名称
            show_points: 是否显示点
            show_lines: 是否显示线
            point_color: 点颜色
            line_color: 线颜色
        """
        self.scene = scene
        self.point_cloud_name = point_cloud_name
        self.line_set_name = line_set_name
        self.show_points = show_points
        self.show_lines = show_lines
        
        self.point_color = point_color if point_color is not None else np.array([0.2, 0.7, 1.0])
        self.line_color = line_color if line_color is not None else np.array([1.0, 0.5, 0.2])
        
        # 数据存储
        self._points: List[np.ndarray] = []
        self._colors: List[np.ndarray] = []
        self._needs_update = False
        
        # 创建几何体
        if show_points:
            scene.create_point_cloud(point_cloud_name)
        if show_lines:
            scene.create_line_set(line_set_name)
    
    def add_point(
        self,
        point: np.ndarray,
        color: Optional[np.ndarray] = None,
    ):
        """
        添加一个点
        
        Args:
            point: 3D 坐标
            color: 可选颜色
        """
        self._points.append(point.copy())
        
        if color is not None:
            self._colors.append(color.copy())
        else:
            self._colors.append(self.point_color.copy())
        
        self._needs_update = True
    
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
    
    def update(self):
        """更新场景中的几何体"""
        if not self._needs_update:
            return
        
        if len(self._points) == 0:
            return
        
        points_array = np.array(self._points)
        colors_array = np.array(self._colors)
        
        # 更新点云
        if self.show_points:
            self.scene.update_point_cloud(
                self.point_cloud_name,
                points_array,
                colors_array,
            )
        
        # 更新线集
        if self.show_lines and len(self._points) > 1:
            n = len(self._points)
            lines = np.column_stack([
                np.arange(n - 1),
                np.arange(1, n)
            ]).astype(np.int32)
            
            # 线的颜色使用起点的颜色
            line_colors = colors_array[:-1]
            
            self.scene.update_line_set(
                self.line_set_name,
                points_array,
                lines,
                line_colors,
            )
        
        self._needs_update = False
    
    def clear(self):
        """清空画布"""
        self._points.clear()
        self._colors.clear()
        
        if self.show_points:
            self.scene.update_point_cloud(self.point_cloud_name, np.array([]))
        if self.show_lines:
            self.scene.update_line_set(
                self.line_set_name,
                np.array([]),
                np.array([]).reshape(-1, 2)
            )
        
        self._needs_update = False
    
    def get_points(self) -> np.ndarray:
        """获取所有点"""
        if len(self._points) == 0:
            return np.array([]).reshape(-1, 3)
        return np.array(self._points)
    
    def get_colors(self) -> np.ndarray:
        """获取所有颜色"""
        if len(self._colors) == 0:
            return np.array([]).reshape(-1, 3)
        return np.array(self._colors)
    
    @property
    def point_count(self) -> int:
        """点数量"""
        return len(self._points)
    
    @property
    def is_empty(self) -> bool:
        """是否为空"""
        return len(self._points) == 0


# ============================================================
# 测试代码
# ============================================================

def test_scene_manager():
    """测试场景管理器"""
    print("=" * 60)
    print("场景管理器测试")
    print("按 Q 键退出，按 C 键清空")
    print("=" * 60)
    
    # 创建场景
    scene = SceneManager(
        window_name="SceneManager Test",
        width=800,
        height=600,
    )
    
    if not scene.initialize():
        print("初始化失败")
        return
    
    # 创建绘图画布
    canvas = DrawingCanvas(scene, show_points=True, show_lines=True)
    
    # 注册键盘回调
    def on_quit():
        print("退出")
        return False
    
    def on_clear():
        canvas.clear()
        print("已清空")
        return True
    
    scene.register_key_callback(ord('Q'), on_quit)
    scene.register_key_callback(ord('C'), on_clear)
    
    # 生成测试轨迹（螺旋线）
    t = np.linspace(0, 4 * np.pi, 200)
    test_points = np.column_stack([
        np.sin(t) * 0.1,
        t * 0.02,
        np.cos(t) * 0.1,
    ])
    
    # 生成渐变颜色
    colors = np.zeros((len(test_points), 3))
    colors[:, 0] = np.linspace(0.2, 1.0, len(test_points))  # R
    colors[:, 1] = np.linspace(0.5, 0.2, len(test_points))  # G
    colors[:, 2] = np.linspace(1.0, 0.2, len(test_points))  # B
    
    # 动态添加点
    point_idx = 0
    
    print("\n动态绘制螺旋线...")
    
    while scene.is_running:
        # 每帧添加几个点
        for _ in range(3):
            if point_idx < len(test_points):
                canvas.add_point(test_points[point_idx], colors[point_idx])
                point_idx += 1
        
        # 更新几何体
        canvas.update()
        
        # 渲染
        if not scene.render_frame():
            break
        
        # 控制速度
        time.sleep(0.016)  # ~60 FPS
    
    scene.destroy()
    print("\n测试完成")


if __name__ == "__main__":
    test_scene_manager()
