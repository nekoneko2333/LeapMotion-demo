# -*- coding: utf-8 -*-
"""
AI 意图逻辑模块
包含 OOD（Out-of-Distribution）异常检测和原点管理

核心功能:
1. MotionValidator: 检测传感器跳变和不符合生理规律的运动
2. OriginManager: 实现"首触重置"功能，管理世界坐标系原点
3. IntentProcessor: 整合所有处理逻辑的高级接口
"""

import time
import numpy as np
from collections import deque
from dataclasses import dataclass, field
from typing import Optional, Tuple, List, Deque
from enum import Enum, auto


class AnomalyType(Enum):
    """异常类型枚举"""
    NONE = auto()                    # 正常
    VELOCITY_SPIKE = auto()          # 速度跳变
    ACCELERATION_SPIKE = auto()      # 加速度跳变
    POSITION_TELEPORT = auto()       # 位置瞬移
    JITTER = auto()                  # 高频抖动
    OUT_OF_RANGE = auto()            # 超出范围
    CONFIDENCE_LOW = auto()          # 置信度过低


@dataclass
class ValidationResult:
    """验证结果"""
    is_valid: bool                           # 是否有效
    anomaly_type: AnomalyType = AnomalyType.NONE  # 异常类型
    anomaly_score: float = 0.0               # 异常分数 (0-1)
    message: str = ""                        # 描述信息
    
    @property
    def is_anomaly(self) -> bool:
        """是否为异常"""
        return not self.is_valid


@dataclass 
class MotionState:
    """运动状态"""
    position: np.ndarray              # 当前位置
    velocity: np.ndarray              # 当前速度 (m/s)
    acceleration: np.ndarray          # 当前加速度 (m/s²)
    timestamp: float                  # 时间戳
    speed: float = 0.0                # 速度模长
    accel_magnitude: float = 0.0      # 加速度模长


class MotionValidator:
    """
    运动验证器 - OOD 异常检测
    
    基于人体生理学和物理规律检测传感器异常数据:
    - 人手最大移动速度约 3-5 m/s (快速挥动)
    - 人手最大加速度约 20-50 m/s² (快速启停)
    - 传感器跳变通常表现为瞬间位移 > 10cm
    
    使用示例:
        validator = MotionValidator()
        
        while True:
            position = get_hand_position()
            result = validator.validate(position)
            
            if result.is_valid:
                process(position)
            else:
                print(f"异常: {result.message}")
    """
    
    # 人体生理学极限参数
    MAX_HAND_SPEED = 5.0          # 最大手速 (m/s)
    MAX_HAND_ACCELERATION = 50.0  # 最大加速度 (m/s²)
    MAX_TELEPORT_DISTANCE = 0.1   # 最大瞬移距离 (m) = 10cm
    
    # 空间范围限制 (相对于 Leap Motion)
    WORKSPACE_MIN = np.array([-0.5, -0.1, -0.5])  # 最小边界 (m)
    WORKSPACE_MAX = np.array([0.5, 0.6, 0.3])     # 最大边界 (m)
    
    # 抖动检测参数
    JITTER_WINDOW = 5             # 抖动检测窗口大小
    JITTER_THRESHOLD = 0.002      # 抖动阈值 (m) = 2mm
    
    # 最小置信度阈值
    MIN_CONFIDENCE = 0.5
    
    def __init__(
        self,
        max_speed: float = MAX_HAND_SPEED,
        max_acceleration: float = MAX_HAND_ACCELERATION,
        max_teleport: float = MAX_TELEPORT_DISTANCE,
        min_confidence: float = MIN_CONFIDENCE,
        history_size: int = 10,
    ):
        """
        初始化运动验证器
        
        Args:
            max_speed: 最大允许速度 (m/s)
            max_acceleration: 最大允许加速度 (m/s²)
            max_teleport: 最大允许瞬移距离 (m)
            min_confidence: 最小置信度阈值
            history_size: 历史数据窗口大小
        """
        self.max_speed = max_speed
        self.max_acceleration = max_acceleration
        self.max_teleport = max_teleport
        self.min_confidence = min_confidence
        
        # 历史数据缓冲
        self._positions: Deque[np.ndarray] = deque(maxlen=history_size)
        self._velocities: Deque[np.ndarray] = deque(maxlen=history_size)
        self._timestamps: Deque[float] = deque(maxlen=history_size)
        
        # 状态
        self._prev_position: Optional[np.ndarray] = None
        self._prev_velocity: Optional[np.ndarray] = None
        self._prev_timestamp: Optional[float] = None
        
        # 统计
        self._total_frames = 0
        self._rejected_frames = 0
        self._anomaly_counts = {t: 0 for t in AnomalyType}
    
    def reset(self):
        """重置验证器状态"""
        self._positions.clear()
        self._velocities.clear()
        self._timestamps.clear()
        self._prev_position = None
        self._prev_velocity = None
        self._prev_timestamp = None
    
    def _compute_motion_state(
        self,
        position: np.ndarray,
        timestamp: float,
    ) -> MotionState:
        """
        计算运动状态（速度、加速度）
        
        Args:
            position: 当前位置
            timestamp: 当前时间戳
            
        Returns:
            运动状态
        """
        velocity = np.zeros(3)
        acceleration = np.zeros(3)
        
        if self._prev_position is not None and self._prev_timestamp is not None:
            dt = timestamp - self._prev_timestamp
            if dt > 1e-6:
                velocity = (position - self._prev_position) / dt
                
                if self._prev_velocity is not None:
                    acceleration = (velocity - self._prev_velocity) / dt
        
        return MotionState(
            position=position,
            velocity=velocity,
            acceleration=acceleration,
            timestamp=timestamp,
            speed=np.linalg.norm(velocity),
            accel_magnitude=np.linalg.norm(acceleration),
        )
    
    def _check_teleport(self, position: np.ndarray) -> Optional[ValidationResult]:
        """检测位置瞬移"""
        if self._prev_position is None:
            return None
        
        distance = np.linalg.norm(position - self._prev_position)
        
        if distance > self.max_teleport:
            return ValidationResult(
                is_valid=False,
                anomaly_type=AnomalyType.POSITION_TELEPORT,
                anomaly_score=min(1.0, distance / self.max_teleport),
                message=f"位置瞬移: {distance*100:.1f}cm > {self.max_teleport*100:.1f}cm",
            )
        return None
    
    def _check_velocity(self, state: MotionState) -> Optional[ValidationResult]:
        """检测速度异常"""
        if state.speed > self.max_speed:
            return ValidationResult(
                is_valid=False,
                anomaly_type=AnomalyType.VELOCITY_SPIKE,
                anomaly_score=min(1.0, state.speed / self.max_speed),
                message=f"速度跳变: {state.speed:.2f} m/s > {self.max_speed} m/s",
            )
        return None
    
    def _check_acceleration(self, state: MotionState) -> Optional[ValidationResult]:
        """检测加速度异常"""
        if state.accel_magnitude > self.max_acceleration:
            return ValidationResult(
                is_valid=False,
                anomaly_type=AnomalyType.ACCELERATION_SPIKE,
                anomaly_score=min(1.0, state.accel_magnitude / self.max_acceleration),
                message=f"加速度跳变: {state.accel_magnitude:.1f} m/s² > {self.max_acceleration} m/s²",
            )
        return None
    
    def _check_workspace(self, position: np.ndarray) -> Optional[ValidationResult]:
        """检测是否超出工作空间"""
        if np.any(position < self.WORKSPACE_MIN) or np.any(position > self.WORKSPACE_MAX):
            return ValidationResult(
                is_valid=False,
                anomaly_type=AnomalyType.OUT_OF_RANGE,
                anomaly_score=1.0,
                message=f"超出工作范围: {position}",
            )
        return None
    
    def _check_jitter(self) -> Optional[ValidationResult]:
        """检测高频抖动"""
        if len(self._positions) < self.JITTER_WINDOW:
            return None
        
        # 计算最近几帧的位置方差
        recent = list(self._positions)[-self.JITTER_WINDOW:]
        positions_array = np.array(recent)
        variance = np.var(positions_array, axis=0)
        max_variance = np.max(variance)
        
        # 如果方差很小但有频繁的方向变化，可能是抖动
        if len(self._velocities) >= 3:
            recent_vel = list(self._velocities)[-3:]
            # 检测速度方向的频繁变化
            for i in range(len(recent_vel) - 1):
                dot = np.dot(recent_vel[i], recent_vel[i+1])
                if dot < 0:  # 方向反转
                    norm_product = np.linalg.norm(recent_vel[i]) * np.linalg.norm(recent_vel[i+1])
                    if norm_product > 0 and max_variance < self.JITTER_THRESHOLD ** 2:
                        return ValidationResult(
                            is_valid=False,
                            anomaly_type=AnomalyType.JITTER,
                            anomaly_score=0.5,
                            message="检测到高频抖动",
                        )
        return None
    
    def validate(
        self,
        position: np.ndarray,
        timestamp: Optional[float] = None,
        confidence: float = 1.0,
    ) -> ValidationResult:
        """
        验证位置数据的有效性
        
        Args:
            position: 3D 位置坐标 (米)
            timestamp: 时间戳（秒），不提供则使用当前时间
            confidence: 追踪置信度 (0-1)
            
        Returns:
            验证结果
        """
        if timestamp is None:
            timestamp = time.time()
        
        self._total_frames += 1
        
        # 检查置信度
        if confidence < self.min_confidence:
            result = ValidationResult(
                is_valid=False,
                anomaly_type=AnomalyType.CONFIDENCE_LOW,
                anomaly_score=1.0 - confidence,
                message=f"置信度过低: {confidence:.2f} < {self.min_confidence}",
            )
            self._rejected_frames += 1
            self._anomaly_counts[result.anomaly_type] += 1
            return result
        
        # 计算运动状态
        state = self._compute_motion_state(position, timestamp)
        
        # 依次执行各项检查
        checks = [
            self._check_teleport(position),
            self._check_velocity(state),
            self._check_acceleration(state),
            # self._check_workspace(position),  # 可选：工作空间检查
            # self._check_jitter(),             # 可选：抖动检查
        ]
        
        for result in checks:
            if result is not None:
                self._rejected_frames += 1
                self._anomaly_counts[result.anomaly_type] += 1
                return result
        
        # 所有检查通过，更新历史
        self._positions.append(position.copy())
        self._velocities.append(state.velocity.copy())
        self._timestamps.append(timestamp)
        
        self._prev_position = position.copy()
        self._prev_velocity = state.velocity.copy()
        self._prev_timestamp = timestamp
        
        return ValidationResult(
            is_valid=True,
            anomaly_type=AnomalyType.NONE,
            anomaly_score=0.0,
            message="OK",
        )
    
    def get_corrected_position(
        self,
        position: np.ndarray,
        timestamp: Optional[float] = None,
    ) -> Tuple[np.ndarray, bool]:
        """
        获取修正后的位置（如果异常则返回上一个有效位置）
        
        Args:
            position: 输入位置
            timestamp: 时间戳
            
        Returns:
            (修正后的位置, 是否为原始位置)
        """
        result = self.validate(position, timestamp)
        
        if result.is_valid:
            return position.copy(), True
        elif self._prev_position is not None:
            return self._prev_position.copy(), False
        else:
            return position.copy(), True
    
    @property
    def rejection_rate(self) -> float:
        """拒绝率"""
        if self._total_frames == 0:
            return 0.0
        return self._rejected_frames / self._total_frames
    
    @property
    def statistics(self) -> dict:
        """统计信息"""
        return {
            "total_frames": self._total_frames,
            "rejected_frames": self._rejected_frames,
            "rejection_rate": self.rejection_rate,
            "anomaly_counts": {t.name: c for t, c in self._anomaly_counts.items() if c > 0},
        }


class OriginManager:
    """
    原点管理器 - 首触重置逻辑
    
    实现"首触重置（Origin Reset）"功能：
    当用户第一次捏合时，记录该位置为世界坐标系原点 (0, 0, 0)。
    后续所有坐标都相对于此原点进行映射。
    
    功能特性:
    - 自动首触重置：首次捏合自动设置原点
    - 手动重置：支持按键触发重新设置原点
    - 坐标变换：将 Leap Motion 坐标映射到世界坐标
    - 缩放调整：支持调整显示比例
    
    使用示例:
        origin_mgr = OriginManager(scale=2.0)
        
        while True:
            pos, is_pinching = get_hand_data()
            
            # 自动处理首触重置
            world_pos = origin_mgr.transform(pos, is_pinching)
            
            # 手动重置（如按下 R 键）
            if key_pressed('R'):
                origin_mgr.reset()
    """
    
    def __init__(
        self,
        scale: float = 2.0,
        auto_reset: bool = True,
        coordinate_transform: Optional[np.ndarray] = None,
    ):
        """
        初始化原点管理器
        
        Args:
            scale: 坐标缩放因子（放大显示）
            auto_reset: 是否启用首触自动重置
            coordinate_transform: 坐标变换矩阵 (3x3)，用于坐标系转换
        """
        self.scale = scale
        self.auto_reset = auto_reset
        
        # 坐标变换矩阵（Leap Motion -> Open3D）
        if coordinate_transform is None:
            # 默认变换：Z 轴取反
            self._transform = np.array([
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, 0.0, -1.0],
            ])
        else:
            self._transform = coordinate_transform
        
        # 原点状态
        self._origin: Optional[np.ndarray] = None
        self._origin_set = False
        self._origin_set_time: Optional[float] = None
        
        # 会话管理（支持多次绘制）
        self._session_count = 0
        self._current_session_origin: Optional[np.ndarray] = None
    
    def set_origin(self, position: np.ndarray):
        """
        手动设置原点
        
        Args:
            position: 原点位置（Leap Motion 坐标系）
        """
        self._origin = position.copy()
        self._origin_set = True
        self._origin_set_time = time.time()
        self._session_count += 1
        self._current_session_origin = position.copy()
        
        print(f"[OriginManager] 原点已设置: ({position[0]:.3f}, {position[1]:.3f}, {position[2]:.3f})")
    
    def reset(self):
        """
        重置原点（下次捏合时重新设置）
        """
        self._origin = None
        self._origin_set = False
        self._origin_set_time = None
        print("[OriginManager] 原点已重置，等待下次捏合...")
    
    def full_reset(self):
        """
        完全重置（包括会话计数）
        """
        self.reset()
        self._session_count = 0
        self._current_session_origin = None
        print("[OriginManager] 完全重置")
    
    def transform(
        self,
        position: np.ndarray,
        is_pinching: bool = False,
        apply_scale: bool = True,
    ) -> Tuple[np.ndarray, bool]:
        """
        将 Leap Motion 坐标转换为世界坐标
        
        Args:
            position: Leap Motion 坐标系下的位置
            is_pinching: 当前是否捏合（用于首触重置）
            apply_scale: 是否应用缩放
            
        Returns:
            (世界坐标, 是否刚刚设置了原点)
        """
        origin_just_set = False
        
        # 首触自动重置
        if self.auto_reset and is_pinching and not self._origin_set:
            self.set_origin(position)
            origin_just_set = True
        
        # 计算相对位置
        if self._origin is not None:
            relative_pos = position - self._origin
        else:
            relative_pos = position.copy()
        
        # 应用坐标变换
        world_pos = self._transform @ relative_pos
        
        # 应用缩放
        if apply_scale:
            world_pos = world_pos * self.scale
        
        return world_pos, origin_just_set
    
    def inverse_transform(self, world_position: np.ndarray) -> np.ndarray:
        """
        将世界坐标转换回 Leap Motion 坐标
        
        Args:
            world_position: 世界坐标
            
        Returns:
            Leap Motion 坐标
        """
        # 逆缩放
        pos = world_position / self.scale
        
        # 逆变换（正交矩阵的逆等于转置）
        relative_pos = self._transform.T @ pos
        
        # 加回原点
        if self._origin is not None:
            return relative_pos + self._origin
        return relative_pos
    
    @property
    def is_origin_set(self) -> bool:
        """原点是否已设置"""
        return self._origin_set
    
    @property
    def origin(self) -> Optional[np.ndarray]:
        """当前原点（Leap Motion 坐标系）"""
        return self._origin.copy() if self._origin is not None else None
    
    @property
    def origin_world(self) -> np.ndarray:
        """原点在世界坐标系中的位置（始终为零点）"""
        return np.zeros(3)
    
    @property
    def session_count(self) -> int:
        """会话计数（重置次数）"""
        return self._session_count


@dataclass
class ProcessedPoint:
    """处理后的点数据"""
    position: np.ndarray          # 世界坐标
    raw_position: np.ndarray      # 原始坐标
    is_valid: bool                # 是否有效
    is_pinching: bool             # 是否捏合
    is_drawing: bool              # 是否应该绘制
    timestamp: float              # 时间戳
    anomaly_type: AnomalyType = AnomalyType.NONE


class IntentProcessor:
    """
    意图处理器 - 整合所有处理逻辑
    
    将原始手部数据转换为可用于建模的处理后数据：
    1. OOD 异常检测：过滤传感器错误
    2. 原点管理：坐标系对齐
    3. 状态管理：追踪绘制状态
    
    使用示例:
        processor = IntentProcessor()
        
        while True:
            hand_data = leap_client.get_data()
            if hand_data:
                result = processor.process(
                    hand_data.index_tip,
                    hand_data.is_pinching,
                    hand_data.timestamp,
                )
                
                if result.is_drawing:
                    add_point(result.position)
    """
    
    def __init__(
        self,
        scale: float = 2.0,
        max_speed: float = 5.0,
        max_acceleration: float = 50.0,
        auto_origin_reset: bool = True,
    ):
        """
        初始化意图处理器
        
        Args:
            scale: 坐标缩放因子
            max_speed: 最大允许速度 (m/s)
            max_acceleration: 最大允许加速度 (m/s²)
            auto_origin_reset: 是否启用首触自动重置
        """
        # 子组件
        self.validator = MotionValidator(
            max_speed=max_speed,
            max_acceleration=max_acceleration,
        )
        self.origin_manager = OriginManager(
            scale=scale,
            auto_reset=auto_origin_reset,
        )
        
        # 状态
        self._was_pinching = False
        self._is_first_pinch_point = False
        self._drawing_started = False
        
        # 统计
        self._processed_count = 0
        self._valid_count = 0
        self._drawing_count = 0
    
    def reset(self):
        """重置处理器状态"""
        self.validator.reset()
        self.origin_manager.reset()
        self._was_pinching = False
        self._is_first_pinch_point = False
        self._drawing_started = False
    
    def full_reset(self):
        """完全重置（包括统计）"""
        self.reset()
        self.origin_manager.full_reset()
        self._processed_count = 0
        self._valid_count = 0
        self._drawing_count = 0
    
    def process(
        self,
        position: np.ndarray,
        is_pinching: bool,
        timestamp: Optional[float] = None,
        confidence: float = 1.0,
    ) -> ProcessedPoint:
        """
        处理单帧手部数据
        
        Args:
            position: 指尖位置（Leap Motion 坐标，单位：米）
            is_pinching: 是否捏合
            timestamp: 时间戳
            confidence: 追踪置信度
            
        Returns:
            处理后的点数据
        """
        if timestamp is None:
            timestamp = time.time()
        
        self._processed_count += 1
        
        # 检测捏合状态变化
        pinch_started = is_pinching and not self._was_pinching
        pinch_ended = not is_pinching and self._was_pinching
        
        # 1. OOD 验证
        validation = self.validator.validate(position, timestamp, confidence)
        is_valid = validation.is_valid
        
        if is_valid:
            self._valid_count += 1
        
        # 2. 坐标变换（包括首触重置）
        if is_valid:
            world_pos, origin_just_set = self.origin_manager.transform(
                position, is_pinching
            )
            
            # 如果刚设置了原点，这是第一个绘制点
            if origin_just_set:
                self._is_first_pinch_point = True
                self._drawing_started = True
        else:
            # 无效数据使用零点
            world_pos = np.zeros(3)
        
        # 3. 判断是否应该绘制
        # 条件：有效 + 捏合中 + 原点已设置
        is_drawing = (
            is_valid and 
            is_pinching and 
            self.origin_manager.is_origin_set
        )
        
        if is_drawing:
            self._drawing_count += 1
        
        # 4. 更新状态
        self._was_pinching = is_pinching
        
        # 如果松开手，重置首点标记
        if pinch_ended:
            self._is_first_pinch_point = False
        
        return ProcessedPoint(
            position=world_pos,
            raw_position=position.copy(),
            is_valid=is_valid,
            is_pinching=is_pinching,
            is_drawing=is_drawing,
            timestamp=timestamp,
            anomaly_type=validation.anomaly_type,
        )
    
    def request_origin_reset(self):
        """请求重置原点（下次捏合时生效）"""
        self.origin_manager.reset()
        self._drawing_started = False
    
    @property
    def is_drawing_active(self) -> bool:
        """当前是否正在绘制"""
        return self._was_pinching and self.origin_manager.is_origin_set
    
    @property
    def statistics(self) -> dict:
        """统计信息"""
        return {
            "processed_count": self._processed_count,
            "valid_count": self._valid_count,
            "drawing_count": self._drawing_count,
            "valid_rate": self._valid_count / max(1, self._processed_count),
            "validator_stats": self.validator.statistics,
            "origin_set": self.origin_manager.is_origin_set,
            "session_count": self.origin_manager.session_count,
        }


# ============================================================
# 测试代码
# ============================================================

def test_motion_validator():
    """测试运动验证器"""
    print("=" * 60)
    print("运动验证器测试")
    print("=" * 60)
    
    validator = MotionValidator(
        max_speed=5.0,
        max_acceleration=50.0,
        max_teleport=0.1,
    )
    
    # 测试正常运动
    print("\n1. 测试正常运动序列:")
    normal_positions = [
        np.array([0.0, 0.2, 0.0]),
        np.array([0.01, 0.2, 0.0]),
        np.array([0.02, 0.2, 0.0]),
        np.array([0.03, 0.2, 0.0]),
    ]
    
    for i, pos in enumerate(normal_positions):
        result = validator.validate(pos, timestamp=i * 0.01)
        status = "✓ 有效" if result.is_valid else f"✗ {result.message}"
        print(f"  帧 {i+1}: {status}")
    
    # 测试瞬移
    print("\n2. 测试位置瞬移:")
    validator.reset()
    teleport_positions = [
        np.array([0.0, 0.2, 0.0]),
        np.array([0.5, 0.2, 0.0]),  # 瞬移 50cm
    ]
    
    for i, pos in enumerate(teleport_positions):
        result = validator.validate(pos, timestamp=i * 0.01)
        status = "✓ 有效" if result.is_valid else f"✗ {result.message}"
        print(f"  帧 {i+1}: {status}")
    
    # 测试高速运动
    print("\n3. 测试速度跳变:")
    validator.reset()
    fast_positions = [
        np.array([0.0, 0.2, 0.0]),
        np.array([0.08, 0.2, 0.0]),  # 0.08m / 0.01s = 8 m/s
    ]
    
    for i, pos in enumerate(fast_positions):
        result = validator.validate(pos, timestamp=i * 0.01)
        status = "✓ 有效" if result.is_valid else f"✗ {result.message}"
        print(f"  帧 {i+1}: {status}")
    
    print(f"\n统计: {validator.statistics}")
    print("\n✓ 运动验证器测试完成")


def test_origin_manager():
    """测试原点管理器"""
    print("\n" + "=" * 60)
    print("原点管理器测试")
    print("=" * 60)
    
    origin_mgr = OriginManager(scale=2.0, auto_reset=True)
    
    # 模拟首触
    print("\n1. 首触重置测试:")
    first_pos = np.array([0.1, 0.25, -0.05])
    
    # 非捏合状态
    world_pos, origin_set = origin_mgr.transform(first_pos, is_pinching=False)
    print(f"  非捏合: 原点设置={origin_set}, 世界坐标={world_pos}")
    
    # 首次捏合
    world_pos, origin_set = origin_mgr.transform(first_pos, is_pinching=True)
    print(f"  首次捏合: 原点设置={origin_set}, 世界坐标={world_pos}")
    
    # 继续移动
    print("\n2. 相对坐标测试:")
    second_pos = np.array([0.15, 0.30, -0.03])
    world_pos, _ = origin_mgr.transform(second_pos, is_pinching=True)
    print(f"  原始坐标: {second_pos}")
    print(f"  世界坐标: {world_pos}")
    
    # 验证变换
    expected = np.array([
        (0.15 - 0.1) * 2.0,    # X: 0.1
        (0.30 - 0.25) * 2.0,   # Y: 0.1
        (-0.03 + 0.05) * -2.0, # Z: -0.04 (Z轴取反)
    ])
    print(f"  期望坐标: {expected}")
    
    # 手动重置
    print("\n3. 手动重置测试:")
    origin_mgr.reset()
    print(f"  原点已设置: {origin_mgr.is_origin_set}")
    
    print("\n✓ 原点管理器测试完成")


def test_intent_processor():
    """测试意图处理器"""
    print("\n" + "=" * 60)
    print("意图处理器测试")
    print("=" * 60)
    
    processor = IntentProcessor(scale=2.0)
    
    # 模拟一次绘制过程
    print("\n模拟绘制过程:")
    print("-" * 40)
    
    # 1. 手在空中移动（未捏合）
    for i in range(3):
        pos = np.array([0.1 + i*0.01, 0.25, -0.05])
        result = processor.process(pos, is_pinching=False, timestamp=i*0.01)
        print(f"帧 {i+1}: 未捏合 | 有效={result.is_valid} | 绘制={result.is_drawing}")
    
    # 2. 开始捏合（首触重置）
    for i in range(3, 8):
        pos = np.array([0.1 + i*0.01, 0.25, -0.05])
        result = processor.process(pos, is_pinching=True, timestamp=i*0.01)
        print(f"帧 {i+1}: 捏合中 | 有效={result.is_valid} | 绘制={result.is_drawing} | 世界坐标={result.position}")
    
    # 3. 松开手
    for i in range(8, 10):
        pos = np.array([0.1 + i*0.01, 0.25, -0.05])
        result = processor.process(pos, is_pinching=False, timestamp=i*0.01)
        print(f"帧 {i+1}: 已松开 | 有效={result.is_valid} | 绘制={result.is_drawing}")
    
    print(f"\n统计: {processor.statistics}")
    print("\n✓ 意图处理器测试完成")


if __name__ == "__main__":
    test_motion_validator()
    test_origin_manager()
    test_intent_processor()
    
    print("\n" + "=" * 60)
    print("所有测试完成！")
    print("=" * 60)
