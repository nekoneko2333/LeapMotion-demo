# -*- coding: utf-8 -*-
"""
Step 3: 网格形变模式 (Air Sculpting)

功能：
1. 在场景中心生成球形网格（粘土原型）
2. 捏合手势进行网格形变
3. 实时显示手部模型
4. Unity 风格的视角控制

鼠标操作（Unity 风格）:
    右键拖动     - 旋转视角（第一人称）
    中键拖动     - 平移视图
    滚轮         - 缩放视图
    Alt + 左键   - 绕中心点旋转（轨道模式）

快捷键:
    1/2/3/4 - 切换形变模式 (拉伸/推压/平滑/膨胀)
    R - 重置网格  Z - 撤销  S - 保存  G - 全局平滑
    H - 显示/隐藏手部  F - 重置视角
    Q/ESC - 退出
"""

import time
import numpy as np
import open3d as o3d
import leapc_cffi as leap
from collections import deque
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.processing.deformation import (
    DeformableMesh,
    DeformController,
    DeformMode,
)


# ============================================================
# 配置参数
# ============================================================

class Config:
    """配置参数"""
    # 球形网格参数
    SPHERE_RADIUS = 0.06          # 球体半径（米）
    SPHERE_RESOLUTION = 4
    SPHERE_COLOR = [0.85, 0.65, 0.45]
    SPHERE_CENTER_Z = -0.08       # 球体位置（更近，手容易够到）
    
    # 形变参数
    PINCH_THRESHOLD = 0.035
    PROXIMITY_THRESHOLD = 0.12    # 稍微放大触发范围
    DEFORM_RADIUS = 0.05
    DEFORM_STRENGTH = 1.0
    
    # 坐标变换
    LEAP_SCALE = 1.0 / 1000.0
    COORDINATE_SCALE = 1.0
    
    # 平滑参数
    SMOOTH_BUFFER_SIZE = 3
    
    # 显示
    WINDOW_WIDTH = 1280
    WINDOW_HEIGHT = 800
    WINDOW_TITLE = "Air Sculpting - 网格形变模式"
    
    # 手部模型
    HAND_JOINT_RADIUS = 0.006
    HAND_COLOR = [0.3, 0.7, 0.9]
    HAND_PINCH_COLOR = [0.9, 0.3, 0.3]
    
    # 相机参数（第一人称视角）
    CAMERA_DISTANCE = 0.4         # 相机距离
    CAMERA_HEIGHT = 0.15          # 相机高度
    CAMERA_PITCH = -20.0          # 俯仰角（度）
    CAMERA_SENSITIVITY = 0.3      # 鼠标灵敏度
    CAMERA_ZOOM_SPEED = 0.02      # 缩放速度
    CAMERA_PAN_SPEED = 0.001      # 平移速度


# ============================================================
# 自定义相机控制器（Unity 风格）
# ============================================================

class UnityStyleCamera:
    """
    Unity 风格的相机控制器
    
    - 右键拖动: 旋转视角（第一人称）
    - 中键拖动: 平移
    - 滚轮: 缩放
    - Alt+左键: 轨道旋转
    """
    
    def __init__(self):
        # 相机参数
        self.yaw = 0.0        # 水平旋转（度）
        self.pitch = Config.CAMERA_PITCH   # 垂直旋转（度）
        self.distance = Config.CAMERA_DISTANCE
        self.target = np.array([0.0, 0.0, Config.SPHERE_CENTER_Z])  # 观察目标
        
        # 鼠标状态
        self.last_mouse_x = 0
        self.last_mouse_y = 0
        self.right_button_down = False
        self.middle_button_down = False
        self.left_button_down = False
        self.alt_pressed = False
    
    def reset(self):
        """重置到初始视角（第一人称朝前看）"""
        self.yaw = 0.0
        self.pitch = Config.CAMERA_PITCH
        self.distance = Config.CAMERA_DISTANCE
        self.target = np.array([0.0, 0.0, Config.SPHERE_CENTER_Z])
    
    def get_camera_params(self):
        """计算相机位置和朝向"""
        # 将角度转为弧度
        yaw_rad = np.radians(self.yaw)
        pitch_rad = np.radians(self.pitch)
        
        # 相机位置（球坐标转笛卡尔）
        # 相机在目标点后方
        eye = np.array([
            self.target[0] - self.distance * np.sin(yaw_rad) * np.cos(pitch_rad),
            self.target[1] + self.distance * np.sin(pitch_rad) + Config.CAMERA_HEIGHT,
            self.target[2] - self.distance * np.cos(yaw_rad) * np.cos(pitch_rad),
        ])
        
        # 观察方向
        front = self.target - eye
        front = front / np.linalg.norm(front)
        
        # 上向量
        up = np.array([0.0, 1.0, 0.0])
        
        return eye, self.target, up
    
    def on_mouse_move(self, dx: float, dy: float):
        """处理鼠标移动"""
        if self.right_button_down:
            # 右键: 第一人称旋转
            self.yaw += dx * Config.CAMERA_SENSITIVITY
            self.pitch -= dy * Config.CAMERA_SENSITIVITY
            self.pitch = np.clip(self.pitch, -89.0, 89.0)
            return True
        
        elif self.middle_button_down:
            # 中键: 平移
            yaw_rad = np.radians(self.yaw)
            # 计算右向量和上向量
            right = np.array([np.cos(yaw_rad), 0, -np.sin(yaw_rad)])
            up = np.array([0, 1, 0])
            
            self.target -= right * dx * Config.CAMERA_PAN_SPEED * self.distance
            self.target += up * dy * Config.CAMERA_PAN_SPEED * self.distance
            return True
        
        elif self.left_button_down and self.alt_pressed:
            # Alt+左键: 轨道旋转（绕目标点）
            self.yaw += dx * Config.CAMERA_SENSITIVITY
            self.pitch -= dy * Config.CAMERA_SENSITIVITY
            self.pitch = np.clip(self.pitch, -89.0, 89.0)
            return True
        
        return False
    
    def on_scroll(self, delta: float):
        """处理滚轮缩放"""
        self.distance *= (1.0 - delta * Config.CAMERA_ZOOM_SPEED)
        self.distance = np.clip(self.distance, 0.1, 2.0)
        return True


# ============================================================
# 手部模型类
# ============================================================

class HandModel:
    """实时手部骨架模型"""
    
    def __init__(self):
        self.joints_pcd = o3d.geometry.PointCloud()
        self.bones_lineset = o3d.geometry.LineSet()
        
        # 指尖球体
        self.fingertip_spheres = []
        for i in range(5):
            sphere = o3d.geometry.TriangleMesh.create_sphere(radius=Config.HAND_JOINT_RADIUS)
            sphere.paint_uniform_color(Config.HAND_COLOR)
            sphere.compute_vertex_normals()
            self.fingertip_spheres.append(sphere)
        
        # 捏合点
        self.pinch_sphere = o3d.geometry.TriangleMesh.create_sphere(radius=0.008)
        self.pinch_sphere.paint_uniform_color(Config.HAND_PINCH_COLOR)
        self.pinch_sphere.compute_vertex_normals()
        
        self.is_visible = True
        self.is_pinching = False
        self._init_empty()
    
    def _init_empty(self):
        empty_points = np.zeros((27, 3))
        self.joints_pcd.points = o3d.utility.Vector3dVector(empty_points)
        self.joints_pcd.paint_uniform_color(Config.HAND_COLOR)
        
        lines = [[0, 1]]
        for finger in range(5):
            finger_base = 2 + finger * 5
            lines.append([1, finger_base])
            for j in range(4):
                lines.append([finger_base + j, finger_base + j + 1])
        
        self.bones_lineset.points = o3d.utility.Vector3dVector(empty_points)
        self.bones_lineset.lines = o3d.utility.Vector2iVector(lines)
        self.bones_lineset.paint_uniform_color(Config.HAND_COLOR)
    
    def update_from_leap(self, hand, origin: np.ndarray, scale: float = 1.0):
        if not self.is_visible:
            return
        
        joints = []
        
        # 手腕
        wrist = hand.arm.next_joint
        joints.append(self._to_world(wrist, origin, scale))
        
        # 手掌中心
        palm = hand.palm.position
        palm_pos = self._to_world(palm, origin, scale)
        joints.append(palm_pos)
        
        # 手指关节
        fingertip_positions = []
        for finger_idx in range(5):
            digit = hand.digits[finger_idx]
            bones = [digit.metacarpal, digit.proximal, digit.intermediate, digit.distal]
            
            for bone in bones:
                joints.append(self._to_world(bone.prev_joint, origin, scale))
            
            tip_pos = self._to_world(digit.distal.next_joint, origin, scale)
            joints.append(tip_pos)
            fingertip_positions.append(tip_pos)
        
        # 更新几何体
        self.joints_pcd.points = o3d.utility.Vector3dVector(joints)
        color = Config.HAND_PINCH_COLOR if self.is_pinching else Config.HAND_COLOR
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
    
    def _to_world(self, leap_pos, origin: np.ndarray, scale: float) -> np.ndarray:
        pos = np.array([
            leap_pos.x * Config.LEAP_SCALE,
            leap_pos.y * Config.LEAP_SCALE,
            leap_pos.z * Config.LEAP_SCALE,
        ])
        return (pos - origin) * scale
    
    def get_geometries(self):
        geoms = [self.joints_pcd, self.bones_lineset]
        geoms.extend(self.fingertip_spheres)
        geoms.append(self.pinch_sphere)
        return geoms
    
    def set_visible(self, visible: bool):
        self.is_visible = visible
    
    def set_pinching(self, is_pinching: bool):
        self.is_pinching = is_pinching


# ============================================================
# Leap Motion 初始化
# ============================================================

lib = leap.libleapc
ffi = leap.ffi

connection_ptr = ffi.new("LEAP_CONNECTION*")
lib.LeapCreateConnection(ffi.NULL, connection_ptr)
connection = connection_ptr[0]
lib.LeapOpenConnection(connection)


# ============================================================
# 全局状态
# ============================================================

origin = None
smooth_buffer = deque(maxlen=Config.SMOOTH_BUFFER_SIZE)
deform_count = 0
running = True
show_hand = True


# ============================================================
# 主程序
# ============================================================

def main():
    global origin, deform_count, running, show_hand
    
    print("=" * 60)
    print(f"初始化 {Config.WINDOW_TITLE}")
    print("=" * 60)
    
    # 创建可变形网格（放在前方一点）
    print(f"创建球形网格...")
    deformable_mesh = DeformableMesh.create_sphere(
        radius=Config.SPHERE_RADIUS,
        resolution=Config.SPHERE_RESOLUTION,
        center=np.array([0.0, 0.0, Config.SPHERE_CENTER_Z]),  # 放在前方
        color=np.array(Config.SPHERE_COLOR),
        influence_radius=Config.DEFORM_RADIUS,
        deform_strength=Config.DEFORM_STRENGTH,
    )
    print(f"顶点数: {deformable_mesh.vertex_count}, 面数: {deformable_mesh.face_count}")
    
    # 创建形变控制器
    controller = DeformController(
        mesh=deformable_mesh,
        proximity_threshold=Config.PROXIMITY_THRESHOLD,
        deform_radius=Config.DEFORM_RADIUS,
    )
    
    # 创建手部模型
    hand_model = HandModel()
    
    # 创建相机控制器
    camera = UnityStyleCamera()
    
    # ============================================================
    # Open3D 可视化
    # ============================================================
    
    vis = o3d.visualization.VisualizerWithKeyCallback()
    vis.create_window(
        Config.WINDOW_TITLE,
        Config.WINDOW_WIDTH,
        Config.WINDOW_HEIGHT,
    )
    
    # 添加坐标轴（小一点）
    axis = o3d.geometry.TriangleMesh.create_coordinate_frame(size=0.05)
    vis.add_geometry(axis)
    
    # 添加粘土网格
    mesh_geometry = deformable_mesh.get_mesh()
    vis.add_geometry(mesh_geometry)
    
    # 添加地面网格（在球体下方）
    ground_size = 0.2
    ground_grid = o3d.geometry.LineSet()
    grid_points = []
    grid_lines = []
    grid_idx = 0
    for i in range(-5, 6):
        y_pos = -0.08  # 地面高度
        z_offset = Config.SPHERE_CENTER_Z
        grid_points.append([i * ground_size / 5, y_pos, -ground_size + z_offset])
        grid_points.append([i * ground_size / 5, y_pos, ground_size + z_offset])
        grid_lines.append([grid_idx, grid_idx + 1])
        grid_idx += 2
        grid_points.append([-ground_size, y_pos, i * ground_size / 5 + z_offset])
        grid_points.append([ground_size, y_pos, i * ground_size / 5 + z_offset])
        grid_lines.append([grid_idx, grid_idx + 1])
        grid_idx += 2
    ground_grid.points = o3d.utility.Vector3dVector(grid_points)
    ground_grid.lines = o3d.utility.Vector2iVector(grid_lines)
    ground_grid.paint_uniform_color([0.3, 0.3, 0.35])
    vis.add_geometry(ground_grid)
    
    # 添加手部模型
    hand_geometries = hand_model.get_geometries()
    for geom in hand_geometries:
        vis.add_geometry(geom)
    
    # 渲染选项
    opt = vis.get_render_option()
    opt.background_color = np.array([0.08, 0.08, 0.12])
    opt.mesh_show_back_face = True
    opt.point_size = 6.0
    opt.line_width = 2.0
    
    # 应用初始相机视角（第一人称：从原点看向负Z方向）
    def apply_camera():
        ctr = vis.get_view_control()
        # 观察目标：球体中心
        ctr.set_lookat([0, 0, Config.SPHERE_CENTER_Z])
        # 视角方向：从正Z看向负Z（即从后往前看）
        ctr.set_front([0, -0.2, 1])  # 稍微俯视
        ctr.set_up([0, 1, 0])
        # 缩小初始视图
        ctr.set_zoom(0.8)
    
    apply_camera()
    
    # ============================================================
    # 快捷键回调
    # ============================================================
    
    def key_reset(vis):
        global deform_count
        controller.reset()
        deform_count = 0
        print("[Reset] 网格已重置")
        return False
    
    def key_undo(vis):
        if controller.undo():
            print("[Undo] 已撤销")
        return False
    
    def key_mode_pull(vis):
        controller.set_mode(DeformMode.PULL)
        print("[Mode] 拉伸模式")
        return False
    
    def key_mode_push(vis):
        controller.set_mode(DeformMode.PUSH)
        print("[Mode] 推压模式")
        return False
    
    def key_mode_smooth(vis):
        controller.set_mode(DeformMode.SMOOTH)
        print("[Mode] 平滑模式")
        return False
    
    def key_mode_inflate(vis):
        controller.set_mode(DeformMode.INFLATE)
        print("[Mode] 膨胀模式")
        return False
    
    def key_save(vis):
        timestamp = time.strftime("%Y%m%d_%H%M%S")
        filename = f"sculpted_mesh_{timestamp}.obj"
        deformable_mesh.export(filename)
        print(f"[Save] 已保存: {filename}")
        return False
    
    def key_global_smooth(vis):
        deformable_mesh.apply_global_smoothing(iterations=2, factor=0.3)
        print("[Smooth] 全局平滑")
        return False
    
    def key_toggle_hand(vis):
        global show_hand
        show_hand = not show_hand
        hand_model.set_visible(show_hand)
        print(f"[Hand] {'显示' if show_hand else '隐藏'}")
        return False
    
    def key_reset_view(vis):
        camera.reset()
        apply_camera()
        print("[View] 视角已重置")
        return False
    
    def key_quit(vis):
        global running
        running = False
        print("[Quit] 退出...")
        return True
    
    # 注册快捷键
    vis.register_key_callback(ord('R'), key_reset)
    vis.register_key_callback(ord('Z'), key_undo)
    vis.register_key_callback(ord('1'), key_mode_pull)
    vis.register_key_callback(ord('2'), key_mode_push)
    vis.register_key_callback(ord('3'), key_mode_smooth)
    vis.register_key_callback(ord('4'), key_mode_inflate)
    vis.register_key_callback(ord('S'), key_save)
    vis.register_key_callback(ord('G'), key_global_smooth)
    vis.register_key_callback(ord('H'), key_toggle_hand)
    vis.register_key_callback(ord('F'), key_reset_view)
    vis.register_key_callback(ord('Q'), key_quit)
    vis.register_key_callback(256, key_quit)  # ESC
    
    # ============================================================
    # 辅助函数
    # ============================================================
    
    def get_hand_data(hand):
        index_tip = hand.digits[1].distal.next_joint
        thumb_tip = hand.digits[0].distal.next_joint
        
        p_index = np.array([
            index_tip.x * Config.LEAP_SCALE,
            index_tip.y * Config.LEAP_SCALE,
            index_tip.z * Config.LEAP_SCALE,
        ])
        p_thumb = np.array([
            thumb_tip.x * Config.LEAP_SCALE,
            thumb_tip.y * Config.LEAP_SCALE,
            thumb_tip.z * Config.LEAP_SCALE,
        ])
        
        pinch_dist = np.linalg.norm(p_index - p_thumb)
        is_pinching = pinch_dist < Config.PINCH_THRESHOLD
        
        return {
            'index_pos': p_index,
            'thumb_pos': p_thumb,
            'pinch_dist': pinch_dist,
            'is_pinching': is_pinching,
        }
    
    def transform_to_world(pos, origin):
        return (pos - origin) * Config.COORDINATE_SCALE
    
    def apply_smoothing(pos, buffer):
        buffer.append(pos.copy())
        return np.mean(buffer, axis=0)
    
    # ============================================================
    # 主循环
    # ============================================================
    
    print("\n" + "=" * 60)
    print("操作说明:")
    print("  捏合拇指+食指 -> 靠近球体进行形变")
    print("  ─────────────────────────────────")
    print("  鼠标操作 (Open3D 默认):")
    print("    左键拖动 = 旋转  滚轮 = 缩放  Ctrl+左键 = 平移")
    print("  ─────────────────────────────────")
    print("  1/2/3/4 = 模式  R=重置 Z=撤销 S=保存")
    print("  G=平滑 H=手部 F=重置视角 Q=退出")
    print("=" * 60 + "\n")
    
    frame_count = 0
    start_time = time.time()
    
    try:
        while running:
            msg = ffi.new("LEAP_CONNECTION_MESSAGE*")
            
            if lib.LeapPollConnection(connection, 16, msg) == lib.eLeapRS_Success:
                if msg.type == lib.eLeapEventType_Tracking:
                    frame = msg.tracking_event
                    
                    if frame.nHands > 0:
                        hand = frame.pHands[0]
                        hand_data = get_hand_data(hand)
                        
                        # 首次捏合设置原点
                        if hand_data['is_pinching'] and origin is None:
                            origin = hand_data['index_pos'].copy()
                            print(f"[Origin] 原点已设置")
                        
                        if origin is not None:
                            # 更新手部模型
                            if show_hand:
                                hand_model.set_pinching(hand_data['is_pinching'])
                                hand_model.update_from_leap(hand, origin, Config.COORDINATE_SCALE)
                                for geom in hand_geometries:
                                    vis.update_geometry(geom)
                            
                            # 坐标转换
                            finger_world = transform_to_world(hand_data['index_pos'], origin)
                            thumb_world = transform_to_world(hand_data['thumb_pos'], origin)
                            finger_smooth = apply_smoothing(finger_world, smooth_buffer)
                            
                            # 形变
                            deformed = controller.update(
                                finger_pos=finger_smooth,
                                is_pinching=hand_data['is_pinching'],
                                thumb_pos=thumb_world,
                            )
                            
                            if deformed:
                                deform_count += 1
                            
                            # 更新网格
                            deformable_mesh.update_mesh()
                            vis.update_geometry(mesh_geometry)
                            
                            # 状态输出
                            if frame_count % 120 == 0:
                                elapsed = time.time() - start_time
                                fps = frame_count / elapsed if elapsed > 0 else 0
                                mode_name = controller.mode.name
                                status = "形变中" if controller.is_active else "待机"
                                dist, _ = deformable_mesh.get_distance_to_surface(finger_smooth)
                                print(f"[{elapsed:.0f}s] FPS={fps:.0f} | {mode_name} | "
                                      f"{status} | 距离={dist:.3f}m")
                    
                    frame_count += 1
            
            # 渲染
            if not vis.poll_events():
                break
            vis.update_renderer()
            
            time.sleep(0.008)
    
    except KeyboardInterrupt:
        print("\n[中断] Ctrl+C")
    
    finally:
        print("\n清理资源...")
        lib.LeapCloseConnection(connection)
        lib.LeapDestroyConnection(connection)
        vis.destroy_window()
        print("完成!")


if __name__ == "__main__":
    main()
