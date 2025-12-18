# -*- coding: utf-8 -*-
"""
Air Sculpting - 3D 空中建模系统
基于 Leap Motion 和 Open3D 的实时手势建模

主程序入口

功能:
- 捏合 (Pinch): 开始记录并实时绘制轨迹
- 空格键: 执行泊松表面重建，生成 Mesh
- S 键: 导出模型为 OBJ 文件
- R 键: 重置原点（下次捏合时重新设置）
- C 键: 清空当前绘制
- T 键: 切换显示模式（管状/泊松重建）
- Q 键 / ESC: 退出程序

运行环境:
    conda activate leap
    python main.py

作者: Air Sculpting Team
版本: 1.0.0
"""

import sys
import time
import numpy as np
from pathlib import Path
from datetime import datetime
from typing import Optional
from enum import Enum, auto

# 添加项目路径
sys.path.insert(0, str(Path(__file__).parent))

# 导入自定义模块
from src.hardware import LeapMotionClient
from src.processing import (
    OneEuroFilter3D,
    IntentProcessor,
    GeometryBuilder,
)
from src.ui import SceneManager, DrawingCanvas


class AppState(Enum):
    """应用状态"""
    IDLE = auto()           # 空闲（等待绘制）
    DRAWING = auto()        # 绘制中
    RECONSTRUCTING = auto() # 重建中
    VIEWING = auto()        # 查看模型


class AirSculptingApp:
    """
    Air Sculpting 主应用程序
    
    整合 Leap Motion 输入、信号处理、3D 渲染和模型生成。
    """
    
    # 配置参数
    WINDOW_TITLE = "Air Sculpting - 3D 空中建模系统"
    WINDOW_WIDTH = 1280
    WINDOW_HEIGHT = 720
    
    # 滤波器参数
    FILTER_MIN_CUTOFF = 1.0
    FILTER_BETA = 0.007
    
    # 捏合阈值
    PINCH_THRESHOLD = 0.03  # 3cm
    
    # 坐标缩放
    COORDINATE_SCALE = 2.0
    
    # 导出目录
    EXPORT_DIR = "exports"
    
    # 重建参数
    POISSON_DEPTH = 8
    TUBE_RADIUS = 0.008
    
    def __init__(self):
        """初始化应用"""
        print("=" * 60)
        print("  Air Sculpting - 3D 空中建模系统")
        print("=" * 60)
        
        # 状态
        self._state = AppState.IDLE
        self._running = False
        
        # 硬件客户端
        self._leap_client: Optional[LeapMotionClient] = None
        
        # 信号处理
        self._filter = OneEuroFilter3D(
            min_cutoff=self.FILTER_MIN_CUTOFF,
            beta=self.FILTER_BETA,
        )
        self._processor = IntentProcessor(
            scale=self.COORDINATE_SCALE,
            auto_origin_reset=True,
        )
        
        # 几何构建
        self._geometry_builder = GeometryBuilder()
        
        # 渲染
        self._scene: Optional[SceneManager] = None
        self._canvas: Optional[DrawingCanvas] = None
        
        # 重建模式
        self._use_tube_mesh = True  # True: 管状网格, False: 泊松重建
        
        # 统计
        self._frame_count = 0
        self._draw_point_count = 0
        self._last_status_time = time.time()
        
        # 确保导出目录存在
        Path(self.EXPORT_DIR).mkdir(parents=True, exist_ok=True)
    
    def _init_leap_motion(self) -> bool:
        """初始化 Leap Motion"""
        print("\n[初始化] Leap Motion 控制器...")
        
        self._leap_client = LeapMotionClient(
            pinch_threshold=self.PINCH_THRESHOLD,
        )
        
        if not self._leap_client.start():
            print("[错误] Leap Motion 连接失败！")
            print("       请确保：")
            print("       1. Leap Motion 服务已启动")
            print("       2. 设备已正确连接")
            return False
        
        print("[成功] Leap Motion 已连接")
        return True
    
    def _init_scene(self) -> bool:
        """初始化 3D 场景"""
        print("[初始化] 3D 渲染场景...")
        
        self._scene = SceneManager(
            window_name=self.WINDOW_TITLE,
            width=self.WINDOW_WIDTH,
            height=self.WINDOW_HEIGHT,
            show_coordinate_frame=True,
        )
        
        if not self._scene.initialize():
            print("[错误] 场景初始化失败！")
            return False
        
        # 创建绘图画布
        self._canvas = DrawingCanvas(
            self._scene,
            show_points=True,
            show_lines=True,
            point_color=np.array([0.2, 0.7, 1.0]),
            line_color=np.array([1.0, 0.5, 0.2]),
        )
        
        # 注册键盘回调
        self._register_key_callbacks()
        
        print("[成功] 场景已创建")
        return True
    
    def _register_key_callbacks(self):
        """注册键盘回调"""
        
        # 空格键：重建网格
        def on_space():
            self._reconstruct_mesh()
            return True
        
        # S 键：导出模型
        def on_save():
            self._export_model()
            return True
        
        # R 键：重置原点
        def on_reset_origin():
            print("\n[操作] 重置原点...")
            self._processor.request_origin_reset()
            self._filter.reset()
            return True
        
        # C 键：清空绘制
        def on_clear():
            self._clear_drawing()
            return True
        
        # T 键：切换重建模式
        def on_toggle_mode():
            self._use_tube_mesh = not self._use_tube_mesh
            mode = "管状网格" if self._use_tube_mesh else "泊松重建"
            print(f"\n[模式] 切换到: {mode}")
            return True
        
        # Q 键：退出
        def on_quit():
            print("\n[退出] 正在关闭...")
            self._running = False
            return False
        
        # ESC 键：退出
        def on_escape():
            return on_quit()
        
        # 注册回调
        self._scene.register_key_callback(ord(' '), on_space)    # 空格
        self._scene.register_key_callback(ord('S'), on_save)     # S
        self._scene.register_key_callback(ord('R'), on_reset_origin)  # R
        self._scene.register_key_callback(ord('C'), on_clear)    # C
        self._scene.register_key_callback(ord('T'), on_toggle_mode)   # T
        self._scene.register_key_callback(ord('Q'), on_quit)     # Q
        self._scene.register_key_callback(256, on_escape)        # ESC (Open3D key code)
    
    def _clear_drawing(self):
        """清空绘制"""
        print("\n[操作] 清空绘制...")
        
        self._canvas.clear()
        self._geometry_builder.clear()
        self._filter.reset()
        self._processor.reset()
        
        # 移除已有的网格
        self._scene.remove_geometry("reconstructed_mesh")
        
        self._state = AppState.IDLE
        self._draw_point_count = 0
        
        print("[完成] 已清空")
    
    def _reconstruct_mesh(self):
        """执行网格重建"""
        point_count = self._geometry_builder.point_count
        
        if point_count < 10:
            print(f"\n[警告] 点数太少 ({point_count})，无法重建")
            return
        
        print(f"\n[重建] 开始网格重建... (点数: {point_count})")
        self._state = AppState.RECONSTRUCTING
        
        if self._use_tube_mesh:
            # 管状网格
            result = self._geometry_builder.create_tube_mesh(
                radius=self.TUBE_RADIUS,
                resolution=12,
            )
        else:
            # 泊松重建
            result = self._geometry_builder.reconstruct_mesh(
                depth=self.POISSON_DEPTH,
            )
        
        if result.success:
            print(f"[成功] 网格重建完成!")
            print(f"       顶点: {result.vertex_count}, 面: {result.face_count}")
            print(f"       耗时: {result.processing_time:.3f} 秒")
            
            # 添加到场景
            self._scene.add_mesh("reconstructed_mesh", result.mesh)
            
            self._state = AppState.VIEWING
        else:
            print(f"[失败] {result.message}")
            self._state = AppState.IDLE
    
    def _export_model(self):
        """导出模型"""
        if not self._geometry_builder.has_mesh:
            print("\n[警告] 没有可导出的模型，请先按空格键重建")
            return
        
        # 生成文件名
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"model_{timestamp}.obj"
        filepath = Path(self.EXPORT_DIR) / filename
        
        print(f"\n[导出] 保存模型: {filepath}")
        
        if self._geometry_builder.export_mesh(str(filepath)):
            print(f"[成功] 模型已保存!")
            
            # 同时导出点云
            pc_filepath = filepath.with_suffix(".ply")
            self._geometry_builder.export_point_cloud(str(pc_filepath))
        else:
            print("[失败] 导出失败")
    
    def _process_hand_data(self):
        """处理手部数据"""
        if self._leap_client is None:
            return
        
        # 获取所有可用数据
        data_list = self._leap_client.get_all_data()
        
        for hand_data in data_list:
            # 1. 滤波
            filtered_pos = self._filter.filter(
                hand_data.index_tip,
                hand_data.timestamp,
            )
            
            # 2. 意图处理（OOD 检测 + 坐标变换）
            result = self._processor.process(
                filtered_pos,
                hand_data.is_pinching,
                hand_data.timestamp,
                hand_data.confidence,
            )
            
            # 3. 绘制
            if result.is_drawing:
                self._state = AppState.DRAWING
                
                # 生成颜色（基于高度的渐变）
                height = result.position[1]
                color = self._height_to_color(height)
                
                # 添加到画布和构建器
                self._canvas.add_point(result.position, color)
                self._geometry_builder.add_point(result.position, color)
                
                self._draw_point_count += 1
            else:
                if self._state == AppState.DRAWING:
                    # 刚刚停止绘制
                    self._state = AppState.IDLE
    
    def _height_to_color(self, height: float) -> np.ndarray:
        """根据高度生成颜色"""
        # 映射高度到 [0, 1]
        h = np.clip((height + 0.2) / 0.4, 0, 1)
        
        # 蓝色 -> 青色 -> 绿色 -> 黄色 -> 红色
        if h < 0.25:
            t = h / 0.25
            return np.array([0, t, 1])  # 蓝 -> 青
        elif h < 0.5:
            t = (h - 0.25) / 0.25
            return np.array([0, 1, 1 - t])  # 青 -> 绿
        elif h < 0.75:
            t = (h - 0.5) / 0.25
            return np.array([t, 1, 0])  # 绿 -> 黄
        else:
            t = (h - 0.75) / 0.25
            return np.array([1, 1 - t, 0])  # 黄 -> 红
    
    def _print_status(self):
        """打印状态信息"""
        current_time = time.time()
        
        if current_time - self._last_status_time < 2.0:
            return
        
        self._last_status_time = current_time
        
        # 状态信息
        state_str = {
            AppState.IDLE: "空闲",
            AppState.DRAWING: "绘制中",
            AppState.RECONSTRUCTING: "重建中",
            AppState.VIEWING: "查看模型",
        }.get(self._state, "未知")
        
        leap_fps = self._leap_client.fps if self._leap_client else 0
        scene_fps = self._scene.fps if self._scene else 0
        
        print(f"\r[状态] {state_str} | "
              f"点数: {self._draw_point_count} | "
              f"Leap: {leap_fps:.0f} Hz | "
              f"渲染: {scene_fps:.0f} FPS", end="")
    
    def _print_instructions(self):
        """打印操作说明"""
        print("\n" + "-" * 60)
        print("操作说明:")
        print("  捏合 (Pinch)  - 开始绘制轨迹")
        print("  空格键        - 重建网格 (泊松/管状)")
        print("  S 键          - 导出模型 (OBJ)")
        print("  R 键          - 重置原点")
        print("  C 键          - 清空绘制")
        print("  T 键          - 切换重建模式")
        print("  Q 键 / ESC    - 退出程序")
        print("-" * 60)
        print("\n准备就绪！请将手放在 Leap Motion 上方开始绘制...\n")
    
    def run(self):
        """运行主循环"""
        # 初始化
        if not self._init_leap_motion():
            return 1
        
        if not self._init_scene():
            self._leap_client.stop()
            return 1
        
        self._print_instructions()
        self._running = True
        
        try:
            # 主循环
            while self._running and self._scene.is_running:
                # 处理手部数据
                self._process_hand_data()
                
                # 更新画布
                self._canvas.update()
                
                # 渲染
                if not self._scene.render_frame():
                    break
                
                # 打印状态
                self._print_status()
                
                # 帧计数
                self._frame_count += 1
                
                # 控制帧率（约 60 FPS）
                time.sleep(0.008)
                
        except KeyboardInterrupt:
            print("\n\n[中断] 用户取消")
        
        finally:
            self._cleanup()
        
        return 0
    
    def _cleanup(self):
        """清理资源"""
        print("\n\n[清理] 释放资源...")
        
        if self._leap_client:
            self._leap_client.stop()
        
        if self._scene:
            self._scene.destroy()
        
        print("[完成] 程序已退出")
        print("=" * 60)


def main():
    """主函数"""
    app = AirSculptingApp()
    return app.run()


if __name__ == "__main__":
    sys.exit(main())
