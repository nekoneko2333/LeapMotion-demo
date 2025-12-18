# -*- coding: utf-8 -*-
"""
Step 6: 高级手势控制版本 (Air Sculpting Pro)

参考 HoloLens 2 与 Apple Vision Pro 的交互设计

=== 核心特性 ===

【视觉预选 (Visual Highlighting)】
  - 指尖靠近网格时显示高亮光圈
  - 使用 KD-Tree 快速查找最近点
  - 模拟 Apple Vision Pro 的视觉聚焦效果

【锚点模式旋转 (Anchor-based Rotation)】
  - 学习 HoloLens 2 的抓取逻辑
  - 捏合瞬间锁定起始点
  - 旋转基于相对位移，非绝对位置
  - 松开后视角稳定保持

【1欧元滤波器 (One Euro Filter)】
  - 自适应低通滤波
  - 低速时强平滑减少抖动
  - 高速时弱平滑减少延迟

【空间UI (Spatial UI)】
  - 类似 HL2 Hand Menu
  - 模式球在掌心上方倾斜显示
  - 具备接近感应高亮

【坐标解耦 (Coordinate Decoupling)】
  - 使用逆视图矩阵
  - "所见即所拉"
  - 消除相机旋转对手势的影响

=== 手势控制 ===

📷 视角控制:
   左手捏合 + 移动 = 旋转视角（松开锁定）
   双手捏合 + 拉开/合拢 = 缩放（松开锁定）
   左手向下挥 = 重置视角

🔧 模式选择:
   左手掌心向上 = 显示模式球菜单
   右手食指触碰 = 选择模式（有接近高亮）

🎯 形变操作:
   右手捏合 + 靠近网格 = 雕刻
   靠近时显示预选高亮光圈

✨ 特殊操作:
   左手画圈(逆时针) = 撤销
   右手握拳静止2秒 = 保存
   双手合十 = 重建网格
   Q/ESC = 退出
"""

import time
import numpy as np
import open3d as o3d
import leapc_cffi as leap
from collections import deque
from dataclasses import dataclass, field
from typing import Optional, List, Tuple
from enum import Enum, auto
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.processing.deformation import (
    DeformableMesh,
    DeformController,
    DeformMode,
)
from src.processing.filters import (
    OneEuroFilter3D,
    DualAxisAnchorController,
    ZoomAnchorController,
    ViewTransform,
)


# ============================================================
# 配置参数
# ============================================================

class Config:
    """配置参数"""
    # 球形网格
    SPHERE_RADIUS = 0.06
    SPHERE_RESOLUTION = 4
    SPHERE_COLOR = [0.85, 0.65, 0.45]
    SPHERE_CENTER_Z = -0.08
    
    # 形变参数
    PINCH_THRESHOLD = 0.035
    PROXIMITY_THRESHOLD = 0.12
    DEFORM_RADIUS = 0.05
    DEFORM_STRENGTH = 1.0
    
    # 坐标
    LEAP_SCALE = 1.0 / 1000.0
    
    # 显示
    WINDOW_WIDTH = 1400
    WINDOW_HEIGHT = 900
    WINDOW_TITLE = "Air Sculpting Pro - 高级手势控制"
    
    # 手部模型
    HAND_JOINT_RADIUS = 0.005
    LEFT_HAND_COLOR = [0.3, 0.8, 0.4]
    RIGHT_HAND_COLOR = [0.3, 0.6, 0.9]
    PINCH_COLOR = [0.95, 0.3, 0.3]
    
    # 相机
    CAMERA_DISTANCE = 0.35
    CAMERA_HEIGHT = 0.10
    CAMERA_PITCH = -15.0
    
    # 手势阈值
    SWIPE_DOWN_THRESHOLD = -0.3
    HOLD_STILL_TIME = 2.0
    HOLD_STILL_THRESHOLD = 0.015
    CLAP_DISTANCE = 0.05
    
    # 视觉预选 (Highlighting)
    HIGHLIGHT_DISTANCE = 0.08    # 高亮触发距离
    HIGHLIGHT_COLOR = [1.0, 0.8, 0.2]  # 金黄色高亮
    HIGHLIGHT_RING_RADIUS = 0.015
    
    # 模式球
    MODE_BALL_RADIUS = 0.016
    MODE_BALL_OFFSET_Y = 0.08
    MODE_BALL_SPACING = 0.045
    MODE_TOUCH_DISTANCE = 0.03
    MODE_HOVER_DISTANCE = 0.05   # 接近感应距离
    
    MODE_COLORS = [
        [0.9, 0.3, 0.3],   # 红 - 拉伸
        [0.3, 0.5, 0.9],   # 蓝 - 推压
        [0.3, 0.9, 0.4],   # 绿 - 平滑
        [0.95, 0.8, 0.2],  # 黄 - 膨胀
    ]
    
    # 1欧元滤波器参数
    FILTER_MIN_CUTOFF = 1.5    # 最小截止频率
    FILTER_BETA = 0.01         # 速度系数
    
    # 锚点控制器灵敏度
    ROTATE_SENSITIVITY_X = 250.0
    ROTATE_SENSITIVITY_Y = 200.0
    ZOOM_SENSITIVITY = 2.5


# ============================================================
# 视觉预选高亮器
# ============================================================

class VisualHighlighter:
    """
    视觉预选高亮器
    
    当指尖靠近网格时，显示高亮光圈
    模拟 Apple Vision Pro 的视觉聚焦效果
    """
    
    def __init__(self, mesh: DeformableMesh):
        self.mesh = mesh
        self.is_active = False
        self.highlight_pos = np.zeros(3)
        self.highlight_normal = np.array([0, 1, 0])
        
        # 创建高亮光圈几何体
        self.ring = self._create_ring(Config.HIGHLIGHT_RING_RADIUS, 24)
        self.ring.paint_uniform_color(Config.HIGHLIGHT_COLOR)
        
        # 隐藏位置
        self._hide()
    
    def _create_ring(self, radius: float, segments: int) -> o3d.geometry.LineSet:
        """创建圆环线条"""
        points = []
        lines = []
        
        for i in range(segments):
            angle = 2 * np.pi * i / segments
            x = radius * np.cos(angle)
            z = radius * np.sin(angle)
            points.append([x, 0, z])
            lines.append([i, (i + 1) % segments])
        
        ring = o3d.geometry.LineSet()
        ring.points = o3d.utility.Vector3dVector(points)
        ring.lines = o3d.utility.Vector2iVector(lines)
        
        return ring
    
    def _hide(self):
        """隐藏光圈"""
        self.is_active = False
        # 移到远处
        points = np.asarray(self.ring.points)
        center = np.mean(points, axis=0)
        self.ring.translate([0, -10, 0] - center)
    
    def update(self, finger_pos: np.ndarray, is_pinching: bool) -> bool:
        """
        更新高亮状态
        
        Args:
            finger_pos: 指尖位置
            is_pinching: 是否正在捏合
            
        Returns:
            是否在高亮范围内
        """
        # 捏合时不显示预选（已经在操作了）
        if is_pinching:
            self._hide()
            return False
        
        # 查询最近点
        distance, nearest_idx = self.mesh.get_distance_to_surface(finger_pos)
        
        if distance < Config.HIGHLIGHT_DISTANCE and nearest_idx >= 0:
            # 获取最近点位置和法向量
            mesh_geom = self.mesh.get_mesh()
            vertices = np.asarray(mesh_geom.vertices)
            normals = np.asarray(mesh_geom.vertex_normals)
            
            if nearest_idx < len(vertices):
                self.highlight_pos = vertices[nearest_idx].copy()
                self.highlight_normal = normals[nearest_idx].copy() if nearest_idx < len(normals) else np.array([0, 1, 0])
                
                # 更新光圈位置和朝向
                self._update_ring_transform()
                self.is_active = True
                
                # 根据距离调整透明度/亮度
                intensity = 1.0 - (distance / Config.HIGHLIGHT_DISTANCE)
                color = np.array(Config.HIGHLIGHT_COLOR) * (0.5 + 0.5 * intensity)
                self.ring.paint_uniform_color(color.tolist())
                
                return True
        
        self._hide()
        return False
    
    def _update_ring_transform(self):
        """更新光圈的位置和朝向"""
        # 计算旋转矩阵使光圈朝向法向量方向
        normal = self.highlight_normal / (np.linalg.norm(self.highlight_normal) + 1e-6)
        
        # 默认光圈在XZ平面，法向量为Y
        up = np.array([0, 1, 0])
        
        # 计算旋转
        if abs(np.dot(normal, up)) < 0.99:
            right = np.cross(up, normal)
            right = right / (np.linalg.norm(right) + 1e-6)
            new_up = np.cross(normal, right)
            
            rotation_matrix = np.column_stack([right, normal, new_up])
        else:
            rotation_matrix = np.eye(3)
        
        # 重置光圈位置
        ring_points = []
        segments = 24
        for i in range(segments):
            angle = 2 * np.pi * i / segments
            local_point = np.array([
                Config.HIGHLIGHT_RING_RADIUS * np.cos(angle),
                0,
                Config.HIGHLIGHT_RING_RADIUS * np.sin(angle)
            ])
            # 旋转并平移
            world_point = rotation_matrix @ local_point + self.highlight_pos + normal * 0.002
            ring_points.append(world_point)
        
        self.ring.points = o3d.utility.Vector3dVector(ring_points)
    
    def get_geometry(self) -> o3d.geometry.LineSet:
        """获取几何体"""
        return self.ring


# ============================================================
# 空间UI模式选择器
# ============================================================

class SpatialModeSelector:
    """
    空间UI模式选择器
    
    类似 HoloLens 2 Hand Menu:
    - 在左手掌心上方倾斜显示
    - 具备接近感应高亮
    """
    
    def __init__(self):
        self.is_visible = False
        self.current_mode = 0
        self.hovered_mode = -1  # 悬停的模式 (-1 = 无)
        self.ball_positions: List[np.ndarray] = []
        self.last_touch_time = 0.0
        self.touch_cooldown = 0.5
        
        # 创建球体
        self.balls: List[o3d.geometry.TriangleMesh] = []
        self.ball_base_colors = []
        
        for i, color in enumerate(Config.MODE_COLORS):
            ball = o3d.geometry.TriangleMesh.create_sphere(
                radius=Config.MODE_BALL_RADIUS
            )
            ball.paint_uniform_color(color)
            ball.compute_vertex_normals()
            ball.translate([0, -10, 0])  # 初始隐藏
            self.balls.append(ball)
            self.ball_base_colors.append(color)
        
        # 选中指示器
        self.selector = o3d.geometry.TriangleMesh.create_sphere(
            radius=Config.MODE_BALL_RADIUS * 1.4
        )
        self.selector.paint_uniform_color([1, 1, 1])
        self.selector.compute_vertex_normals()
        self.selector.translate([0, -10, 0])
        
        # 模式名称
        self.mode_names = ["拉伸", "推压", "平滑", "膨胀"]
    
    def update(self, left_palm_pos: np.ndarray, left_palm_normal: np.ndarray,
               right_index_tip: Optional[np.ndarray] = None) -> Optional[int]:
        """
        更新模式选择器
        
        Returns:
            新选择的模式索引，或 None
        """
        current_time = time.time()
        
        # 检测掌心向上（法向量Y分量）
        self.is_visible = left_palm_normal[1] > 0.55
        
        if not self.is_visible:
            self._hide_all()
            return None
        
        # 计算倾斜的菜单平面
        # 菜单应该稍微面向用户（向前倾斜）
        menu_tilt = 0.3  # 倾斜角度
        
        n_modes = len(Config.MODE_COLORS)
        self.ball_positions = []
        
        total_width = (n_modes - 1) * Config.MODE_BALL_SPACING
        start_x = -total_width / 2
        
        for i in range(n_modes):
            pos = left_palm_pos.copy()
            pos[0] += start_x + i * Config.MODE_BALL_SPACING
            pos[1] += Config.MODE_BALL_OFFSET_Y
            pos[2] += 0.015 + i * 0.005  # 轻微弧形
            
            self.ball_positions.append(pos)
            
            # 更新球体位置
            center = self.balls[i].get_center()
            self.balls[i].translate(pos - center)
        
        # 更新选中指示器
        if self.ball_positions and self.current_mode < len(self.ball_positions):
            selector_pos = self.ball_positions[self.current_mode]
            selector_center = self.selector.get_center()
            self.selector.translate(selector_pos - selector_center)
        
        # 接近感应和触碰检测
        self.hovered_mode = -1
        selected_mode = None
        
        if right_index_tip is not None:
            for i, ball_pos in enumerate(self.ball_positions):
                dist = np.linalg.norm(right_index_tip - ball_pos)
                
                # 接近高亮
                if dist < Config.MODE_HOVER_DISTANCE:
                    self.hovered_mode = i
                    # 高亮效果：增亮颜色
                    highlight_color = np.array(self.ball_base_colors[i]) * 1.3
                    highlight_color = np.clip(highlight_color, 0, 1)
                    self.balls[i].paint_uniform_color(highlight_color.tolist())
                else:
                    # 恢复原色
                    self.balls[i].paint_uniform_color(self.ball_base_colors[i])
                
                # 触碰选择
                if dist < Config.MODE_TOUCH_DISTANCE:
                    if current_time - self.last_touch_time > self.touch_cooldown:
                        if i != self.current_mode:
                            self.current_mode = i
                            self.last_touch_time = current_time
                            selected_mode = i
        else:
            # 恢复所有球的颜色
            for i in range(len(self.balls)):
                self.balls[i].paint_uniform_color(self.ball_base_colors[i])
        
        return selected_mode
    
    def _hide_all(self):
        """隐藏所有球体"""
        for ball in self.balls:
            center = ball.get_center()
            ball.translate([0, -10, 0] - center)
        
        selector_center = self.selector.get_center()
        self.selector.translate([0, -10, 0] - selector_center)
        
        self.hovered_mode = -1
    
    def get_geometries(self) -> List[o3d.geometry.TriangleMesh]:
        """获取所有几何体"""
        return self.balls + [self.selector]


# ============================================================
# 手部模型
# ============================================================

class HandModel:
    """实时手部骨架模型"""
    
    def __init__(self, is_left: bool = False):
        self.is_left = is_left
        self.base_color = Config.LEFT_HAND_COLOR if is_left else Config.RIGHT_HAND_COLOR
        
        self.joints_pcd = o3d.geometry.PointCloud()
        self.bones_lineset = o3d.geometry.LineSet()
        
        self.fingertip_spheres = []
        for i in range(5):
            sphere = o3d.geometry.TriangleMesh.create_sphere(
                radius=Config.HAND_JOINT_RADIUS
            )
            sphere.paint_uniform_color(self.base_color)
            sphere.compute_vertex_normals()
            self.fingertip_spheres.append(sphere)
        
        self.pinch_sphere = o3d.geometry.TriangleMesh.create_sphere(radius=0.007)
        self.pinch_sphere.paint_uniform_color(Config.PINCH_COLOR)
        self.pinch_sphere.compute_vertex_normals()
        
        self.is_visible = True
        self.is_pinching = False
        self._init_empty()
    
    def _init_empty(self):
        n_joints = 27
        empty_points = np.zeros((n_joints, 3))
        
        self.joints_pcd.points = o3d.utility.Vector3dVector(empty_points)
        self.joints_pcd.paint_uniform_color(self.base_color)
        
        lines = [[0, 1]]
        for finger in range(5):
            base = 2 + finger * 5
            lines.append([1, base])
            for j in range(4):
                lines.append([base + j, base + j + 1])
        
        self.bones_lineset.points = o3d.utility.Vector3dVector(empty_points)
        self.bones_lineset.lines = o3d.utility.Vector2iVector(lines)
        self.bones_lineset.paint_uniform_color(self.base_color)
    
    def update_from_leap(self, hand, transform_func):
        if not self.is_visible:
            return
        
        joints = []
        
        wrist = hand.arm.next_joint
        joints.append(transform_func(wrist))
        
        palm = hand.palm.position
        joints.append(transform_func(palm))
        
        fingertip_positions = []
        for digit in hand.digits:
            bones = [digit.metacarpal, digit.proximal, digit.intermediate, digit.distal]
            for bone in bones:
                joints.append(transform_func(bone.prev_joint))
            
            tip_pos = transform_func(digit.distal.next_joint)
            joints.append(tip_pos)
            fingertip_positions.append(tip_pos)
        
        color = Config.PINCH_COLOR if self.is_pinching else self.base_color
        
        self.joints_pcd.points = o3d.utility.Vector3dVector(joints)
        self.joints_pcd.paint_uniform_color(color)
        
        self.bones_lineset.points = o3d.utility.Vector3dVector(joints)
        self.bones_lineset.paint_uniform_color(color)
        
        for i, pos in enumerate(fingertip_positions):
            center = self.fingertip_spheres[i].get_center()
            self.fingertip_spheres[i].translate(pos - center)
            self.fingertip_spheres[i].paint_uniform_color(color)
        
        if self.is_pinching and len(fingertip_positions) >= 2:
            pinch_pos = (fingertip_positions[0] + fingertip_positions[1]) / 2
            center = self.pinch_sphere.get_center()
            self.pinch_sphere.translate(pinch_pos - center)
    
    def get_geometries(self) -> List:
        geoms = [self.joints_pcd, self.bones_lineset]
        geoms.extend(self.fingertip_spheres)
        geoms.append(self.pinch_sphere)
        return geoms


# ============================================================
# 静止保持检测器
# ============================================================

class HoldStillDetector:
    """检测手部静止保持（用于保存）"""
    
    def __init__(self):
        self.start_pos: Optional[np.ndarray] = None
        self.start_time: float = 0.0
        self.is_holding = False
        self.progress = 0.0
    
    def update(self, pos: np.ndarray, is_fist: bool) -> Tuple[bool, float]:
        if not is_fist:
            self.reset()
            return False, 0.0
        
        current_time = time.time()
        
        if self.start_pos is None:
            self.start_pos = pos.copy()
            self.start_time = current_time
            self.is_holding = True
            return False, 0.0
        
        distance = np.linalg.norm(pos - self.start_pos)
        
        if distance > Config.HOLD_STILL_THRESHOLD:
            self.start_pos = pos.copy()
            self.start_time = current_time
            return False, 0.0
        
        elapsed = current_time - self.start_time
        self.progress = min(1.0, elapsed / Config.HOLD_STILL_TIME)
        
        if elapsed >= Config.HOLD_STILL_TIME:
            self.reset()
            return True, 1.0
        
        return False, self.progress
    
    def reset(self):
        self.start_pos = None
        self.start_time = 0.0
        self.is_holding = False
        self.progress = 0.0


# ============================================================
# 画圈检测器
# ============================================================

class CircleDetector:
    """检测逆时针画圈手势（用于撤销）"""
    
    def __init__(self):
        self.points: deque = deque(maxlen=60)
        self.last_trigger_time = 0.0
        self.cooldown = 1.0
    
    def add_point(self, pos: np.ndarray):
        self.points.append({
            'pos': pos.copy(),
            'time': time.time()
        })
        
        current_time = time.time()
        while self.points and current_time - self.points[0]['time'] > 1.5:
            self.points.popleft()
    
    def detect(self) -> bool:
        current_time = time.time()
        
        if current_time - self.last_trigger_time < self.cooldown:
            return False
        
        if len(self.points) < 15:
            return False
        
        positions = np.array([p['pos'] for p in self.points])
        center = np.mean(positions, axis=0)
        relative = positions - center
        
        x = relative[:, 0]
        z = relative[:, 2]
        
        total_angle = 0.0
        for i in range(1, len(x)):
            angle1 = np.arctan2(z[i-1], x[i-1])
            angle2 = np.arctan2(z[i], x[i])
            
            delta = angle2 - angle1
            if delta > np.pi:
                delta -= 2 * np.pi
            elif delta < -np.pi:
                delta += 2 * np.pi
            
            total_angle += delta
        
        if total_angle > 1.8 * np.pi:
            self.last_trigger_time = current_time
            self.points.clear()
            return True
        
        return False


# ============================================================
# 手部状态
# ============================================================

@dataclass
class HandState:
    """单手状态"""
    palm_position: np.ndarray = field(default_factory=lambda: np.zeros(3))
    palm_normal: np.ndarray = field(default_factory=lambda: np.array([0, -1, 0]))
    palm_velocity: np.ndarray = field(default_factory=lambda: np.zeros(3))
    wrist_position: np.ndarray = field(default_factory=lambda: np.zeros(3))
    
    index_tip: np.ndarray = field(default_factory=lambda: np.zeros(3))
    thumb_tip: np.ndarray = field(default_factory=lambda: np.zeros(3))
    
    is_pinching: bool = False
    pinch_distance: float = 0.0
    is_fist: bool = False
    
    is_valid: bool = False
    is_left: bool = False


# ============================================================
# Leap Motion
# ============================================================

lib = leap.libleapc
ffi = leap.ffi

connection_ptr = ffi.new("LEAP_CONNECTION*")
lib.LeapCreateConnection(ffi.NULL, connection_ptr)
connection = connection_ptr[0]
lib.LeapOpenConnection(connection)


# ============================================================
# 主程序
# ============================================================

def main():
    print("=" * 60)
    print("Air Sculpting Pro - 高级手势控制")
    print("=" * 60)
    
    # 创建可变形网格
    print("创建粘土球...")
    deformable_mesh = DeformableMesh.create_sphere(
        radius=Config.SPHERE_RADIUS,
        resolution=Config.SPHERE_RESOLUTION,
        center=np.array([0.0, 0.0, Config.SPHERE_CENTER_Z]),
        color=np.array(Config.SPHERE_COLOR),
        influence_radius=Config.DEFORM_RADIUS,
        deform_strength=Config.DEFORM_STRENGTH,
    )
    print(f"顶点: {deformable_mesh.vertex_count}, 面: {deformable_mesh.face_count}")
    
    # 形变控制器
    controller = DeformController(
        mesh=deformable_mesh,
        proximity_threshold=Config.PROXIMITY_THRESHOLD,
        deform_radius=Config.DEFORM_RADIUS,
    )
    
    # 双手模型
    left_hand_model = HandModel(is_left=True)
    right_hand_model = HandModel(is_left=False)
    
    # 视觉高亮器
    highlighter = VisualHighlighter(deformable_mesh)
    
    # 空间UI模式选择器
    mode_selector = SpatialModeSelector()
    
    # 1欧元滤波器（分别用于左右手）
    left_filter = OneEuroFilter3D(
        min_cutoff=Config.FILTER_MIN_CUTOFF,
        beta=Config.FILTER_BETA
    )
    right_filter = OneEuroFilter3D(
        min_cutoff=Config.FILTER_MIN_CUTOFF,
        beta=Config.FILTER_BETA
    )
    
    # 锚点控制器
    rotation_anchor = DualAxisAnchorController(
        sensitivity_x=Config.ROTATE_SENSITIVITY_X,
        sensitivity_y=Config.ROTATE_SENSITIVITY_Y
    )
    zoom_anchor = ZoomAnchorController(sensitivity=Config.ZOOM_SENSITIVITY)
    
    # 视图变换（用于坐标解耦）
    view_transform = ViewTransform()
    
    # 手势检测器
    circle_detector = CircleDetector()
    hold_detector = HoldStillDetector()
    
    # 全局状态
    origin = None
    running = True
    swipe_cooldown = 0.0
    
    # ============================================================
    # Open3D 可视化
    # ============================================================
    
    vis = o3d.visualization.VisualizerWithKeyCallback()
    vis.create_window(
        Config.WINDOW_TITLE,
        Config.WINDOW_WIDTH,
        Config.WINDOW_HEIGHT,
    )
    
    # 坐标轴
    axis = o3d.geometry.TriangleMesh.create_coordinate_frame(size=0.04)
    vis.add_geometry(axis)
    
    # 网格
    mesh_geometry = deformable_mesh.get_mesh()
    vis.add_geometry(mesh_geometry)
    
    # 地面网格
    ground_size = 0.2
    ground_grid = o3d.geometry.LineSet()
    grid_points = []
    grid_lines = []
    idx = 0
    for i in range(-5, 6):
        y = -0.08
        z_off = Config.SPHERE_CENTER_Z
        grid_points.append([i * ground_size / 5, y, -ground_size + z_off])
        grid_points.append([i * ground_size / 5, y, ground_size + z_off])
        grid_lines.append([idx, idx + 1])
        idx += 2
        grid_points.append([-ground_size, y, i * ground_size / 5 + z_off])
        grid_points.append([ground_size, y, i * ground_size / 5 + z_off])
        grid_lines.append([idx, idx + 1])
        idx += 2
    ground_grid.points = o3d.utility.Vector3dVector(grid_points)
    ground_grid.lines = o3d.utility.Vector2iVector(grid_lines)
    ground_grid.paint_uniform_color([0.25, 0.25, 0.3])
    vis.add_geometry(ground_grid)
    
    # 手部模型
    left_geoms = left_hand_model.get_geometries()
    right_geoms = right_hand_model.get_geometries()
    for g in left_geoms + right_geoms:
        vis.add_geometry(g)
    
    # 高亮光圈
    highlight_ring = highlighter.get_geometry()
    vis.add_geometry(highlight_ring)
    
    # 模式选择球
    mode_geoms = mode_selector.get_geometries()
    for g in mode_geoms:
        vis.add_geometry(g)
    
    # 渲染选项
    opt = vis.get_render_option()
    opt.background_color = np.array([0.06, 0.06, 0.1])
    opt.mesh_show_back_face = True
    opt.point_size = 5.0
    opt.line_width = 3.0
    
    # 初始相机
    vis.poll_events()
    vis.update_renderer()
    
    ctr = vis.get_view_control()
    ctr.set_lookat([0, 0, Config.SPHERE_CENTER_Z])
    ctr.set_front([0, -0.2, 1])
    ctr.set_up([0, 1, 0])
    ctr.set_zoom(0.8)
    
    # 退出回调
    def key_quit(vis):
        nonlocal running
        running = False
        return True
    
    vis.register_key_callback(ord('Q'), key_quit)
    vis.register_key_callback(256, key_quit)
    
    # ============================================================
    # 辅助函数
    # ============================================================
    
    def leap_to_world(leap_pos) -> np.ndarray:
        pos = np.array([
            leap_pos.x * Config.LEAP_SCALE,
            leap_pos.y * Config.LEAP_SCALE,
            leap_pos.z * Config.LEAP_SCALE,
        ])
        if origin is not None:
            pos = pos - origin
        return pos
    
    def get_hand_state(hand) -> HandState:
        state = HandState()
        state.is_valid = True
        state.is_left = (hand.type == 0)
        
        palm = hand.palm
        state.palm_position = leap_to_world(palm.position)
        state.palm_normal = np.array([palm.normal.x, palm.normal.y, palm.normal.z])
        state.palm_velocity = np.array([
            palm.velocity.x * Config.LEAP_SCALE,
            palm.velocity.y * Config.LEAP_SCALE,
            palm.velocity.z * Config.LEAP_SCALE,
        ])
        
        wrist = hand.arm.next_joint
        state.wrist_position = leap_to_world(wrist)
        
        state.thumb_tip = leap_to_world(hand.digits[0].distal.next_joint)
        state.index_tip = leap_to_world(hand.digits[1].distal.next_joint)
        
        state.pinch_distance = np.linalg.norm(state.thumb_tip - state.index_tip)
        state.is_pinching = state.pinch_distance < Config.PINCH_THRESHOLD
        
        # 握拳检测
        total_extension = 0
        for digit in hand.digits:
            tip = digit.distal.next_joint
            base = digit.metacarpal.prev_joint
            tip_pos = np.array([tip.x, tip.y, tip.z])
            base_pos = np.array([base.x, base.y, base.z])
            extension = np.linalg.norm(tip_pos - base_pos)
            total_extension += extension
        state.is_fist = total_extension < 350
        
        return state
    
    # ============================================================
    # 打印操作说明
    # ============================================================
    
    print("\n" + "=" * 60)
    print("【高级手势控制说明】")
    print("-" * 60)
    print("🎯 形变操作:")
    print("   右手捏合 + 靠近网格 = 雕刻")
    print("   靠近时显示金色高亮预选圈")
    print()
    print("📷 视角控制 (锚点模式):")
    print("   左手捏合 + 移动 = 旋转视角")
    print("   双手捏合 + 拉开/合拢 = 缩放")
    print("   松开即锁定，不会\"转回去\"")
    print("   左手向下挥 = 重置视角")
    print()
    print("🔧 模式选择 (空间UI):")
    print("   左手掌心向上 = 显示菜单")
    print("   右手靠近 = 接近高亮")
    print("   触碰选择: 🔴拉伸 🔵推压 🟢平滑 🟡膨胀")
    print()
    print("✨ 特殊操作:")
    print("   左手画圈(逆时针) = 撤销")
    print("   右手握拳静止2秒 = 保存")
    print("   双手合十 = 重建网格")
    print("   Q/ESC = 退出")
    print("=" * 60)
    print("\n等待手部...")
    
    # ============================================================
    # 主循环
    # ============================================================
    
    frame_count = 0
    start_time = time.time()
    
    # 上一帧的捏合状态（用于检测状态变化）
    prev_left_pinching = False
    prev_both_pinching = False
    
    try:
        while running:
            msg = ffi.new("LEAP_CONNECTION_MESSAGE*")
            
            if lib.LeapPollConnection(connection, 16, msg) == lib.eLeapRS_Success:
                if msg.type == lib.eLeapEventType_Tracking:
                    frame = msg.tracking_event
                    
                    left_state: Optional[HandState] = None
                    right_state: Optional[HandState] = None
                    
                    for i in range(frame.nHands):
                        hand = frame.pHands[i]
                        state = get_hand_state(hand)
                        
                        if state.is_left:
                            left_state = state
                        else:
                            right_state = state
                    
                    # 设置原点
                    if origin is None and (left_state or right_state):
                        ref_state = right_state or left_state
                        origin = ref_state.palm_position.copy()
                        origin[1] = 0.15
                        print(f"[原点设置] 开始追踪")
                    
                    if origin is not None:
                        current_time = time.time()
                        
                        # ========================================
                        # 左手处理
                        # ========================================
                        
                        if left_state and left_state.is_valid:
                            # 1欧元滤波
                            filtered_palm = left_filter.filter(left_state.palm_position)
                            
                            # 更新手部模型
                            left_hand_model.is_pinching = left_state.is_pinching
                            for hand in [frame.pHands[j] for j in range(frame.nHands)]:
                                if hand.type == 0:
                                    left_hand_model.update_from_leap(hand, leap_to_world)
                                    break
                            
                            # 锚点模式视角控制
                            if not mode_selector.is_visible:
                                if left_state.is_pinching:
                                    if not prev_left_pinching:
                                        # 刚开始捏合，锚定
                                        rotation_anchor.start_anchor(
                                            filtered_palm,
                                            rotation_anchor.current_yaw,
                                            rotation_anchor.current_pitch
                                        )
                                    else:
                                        # 持续捏合，更新旋转
                                        rotation_anchor.update(filtered_palm)
                                else:
                                    if prev_left_pinching:
                                        # 刚松开，结束锚定
                                        rotation_anchor.end_anchor()
                            
                            prev_left_pinching = left_state.is_pinching
                            
                            # 向下挥动检测
                            if left_state.palm_velocity[1] < Config.SWIPE_DOWN_THRESHOLD:
                                if current_time > swipe_cooldown:
                                    rotation_anchor.reset()
                                    zoom_anchor.reset()
                                    swipe_cooldown = current_time + 1.0
                                    print("\n[视角重置]")
                            
                            # 画圈检测
                            if not mode_selector.is_visible and not left_state.is_pinching:
                                circle_detector.add_point(left_state.index_tip)
                                if circle_detector.detect():
                                    if controller.undo():
                                        print("\n[撤销] ↶")
                        else:
                            if prev_left_pinching:
                                rotation_anchor.end_anchor()
                            prev_left_pinching = False
                        
                        # ========================================
                        # 右手处理
                        # ========================================
                        
                        if right_state and right_state.is_valid:
                            # 1欧元滤波
                            filtered_index = right_filter.filter(right_state.index_tip)
                            
                            # 更新手部模型
                            right_hand_model.is_pinching = right_state.is_pinching
                            for hand in [frame.pHands[j] for j in range(frame.nHands)]:
                                if hand.type == 1:
                                    right_hand_model.update_from_leap(hand, leap_to_world)
                                    break
                            
                            # 视觉预选高亮
                            highlighter.update(filtered_index, right_state.is_pinching)
                            
                            # 坐标解耦的形变方向
                            view_transform.set_angles(
                                rotation_anchor.current_yaw,
                                rotation_anchor.current_pitch
                            )
                            
                            # 形变操作
                            controller.update(
                                finger_pos=filtered_index,
                                is_pinching=right_state.is_pinching,
                                thumb_pos=right_state.thumb_tip,
                            )
                            
                            # 握拳保存检测
                            triggered, progress = hold_detector.update(
                                right_state.palm_position,
                                right_state.is_fist
                            )
                            
                            if triggered:
                                timestamp = time.strftime("%Y%m%d_%H%M%S")
                                filename = f"sculpted_{timestamp}.obj"
                                deformable_mesh.export(filename)
                                print(f"\n[保存] {filename}")
                        
                        # ========================================
                        # 双手处理
                        # ========================================
                        
                        both_pinching = False
                        if left_state and right_state:
                            if left_state.is_valid and right_state.is_valid:
                                both_pinching = left_state.is_pinching and right_state.is_pinching
                                
                                # 锚点模式缩放
                                palm_dist = np.linalg.norm(
                                    left_state.palm_position - right_state.palm_position
                                )
                                
                                if both_pinching:
                                    if not prev_both_pinching:
                                        # 刚开始双手捏合，锚定
                                        zoom_anchor.start_anchor(palm_dist, zoom_anchor.current_zoom)
                                    else:
                                        # 持续双手捏合，更新缩放
                                        zoom_anchor.update(palm_dist)
                                else:
                                    if prev_both_pinching:
                                        # 刚松开，结束锚定
                                        zoom_anchor.end_anchor()
                                
                                # 合十检测
                                clap_dist = np.linalg.norm(
                                    left_state.palm_position - right_state.palm_position
                                )
                                normal_dot = np.dot(left_state.palm_normal, right_state.palm_normal)
                                if clap_dist < Config.CLAP_DISTANCE and normal_dot < -0.5:
                                    controller.reset()
                                    print("\n[重建] 🔄")
                        
                        if prev_both_pinching and not both_pinching:
                            zoom_anchor.end_anchor()
                        prev_both_pinching = both_pinching
                        
                        # ========================================
                        # 模式选择器
                        # ========================================
                        
                        if left_state and left_state.is_valid:
                            right_index = right_state.index_tip if right_state else None
                            new_mode = mode_selector.update(
                                left_state.palm_position,
                                left_state.palm_normal,
                                right_index
                            )
                            
                            if new_mode is not None:
                                mode_map = [DeformMode.PULL, DeformMode.PUSH,
                                           DeformMode.SMOOTH, DeformMode.INFLATE]
                                controller.set_mode(mode_map[new_mode])
                                print(f"\n[模式] {mode_selector.mode_names[new_mode]}")
                        
                        # ========================================
                        # 应用相机
                        # ========================================
                        
                        ctr = vis.get_view_control()
                        
                        yaw_rad = np.radians(rotation_anchor.current_yaw)
                        pitch_rad = np.radians(rotation_anchor.current_pitch)
                        
                        front_x = np.sin(yaw_rad) * np.cos(pitch_rad)
                        front_y = -np.sin(pitch_rad)
                        front_z = -np.cos(yaw_rad) * np.cos(pitch_rad)
                        
                        ctr.set_lookat([0, 0, Config.SPHERE_CENTER_Z])
                        ctr.set_front([front_x, front_y, front_z])
                        ctr.set_up([0, 1, 0])
                        ctr.set_zoom(0.5 + zoom_anchor.current_zoom * 0.8)
                        
                        # ========================================
                        # 更新几何体
                        # ========================================
                        
                        deformable_mesh.update_mesh()
                        vis.update_geometry(mesh_geometry)
                        
                        for g in left_geoms + right_geoms:
                            vis.update_geometry(g)
                        
                        vis.update_geometry(highlight_ring)
                        
                        for g in mode_geoms:
                            vis.update_geometry(g)
                        
                        # 状态输出
                        if frame_count % 90 == 0:
                            elapsed = time.time() - start_time
                            fps = frame_count / elapsed if elapsed > 0 else 0
                            mode_name = controller.mode.name
                            yaw = rotation_anchor.current_yaw
                            pitch = rotation_anchor.current_pitch
                            zoom = zoom_anchor.current_zoom
                            print(f"\r[FPS={fps:.0f}] 模式:{mode_name} "
                                  f"视角:({yaw:.0f}°,{pitch:.0f}°) 缩放:{zoom:.2f}    ", end="")
                    
                    frame_count += 1
            
            if not vis.poll_events():
                break
            vis.update_renderer()
            
            time.sleep(0.008)
    
    except KeyboardInterrupt:
        print("\n[Ctrl+C] 中断")
    
    finally:
        print("\n\n清理资源...")
        lib.LeapCloseConnection(connection)
        lib.LeapDestroyConnection(connection)
        vis.destroy_window()
        print("完成!")


if __name__ == "__main__":
    main()
