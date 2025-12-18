# -*- coding: utf-8 -*-
"""
手势识别模块
实现各种手势的检测和识别

支持的手势：
1. Pinch (捏合) - 拇指食指捏合
2. OK手势 - 拇指食指捏合，余三指张开
3. Clap (合十) - 双手掌心相对靠近
4. Swipe Left/Right (挥动) - 手掌快速水平移动
5. Palm Up (掌心向上) - 检测掌心朝向
6. Crossed Wrists (手腕交叉) - 双手腕交叉
"""

import numpy as np
from dataclasses import dataclass, field
from typing import Optional, List, Tuple, Callable
from enum import Enum, auto
from collections import deque
import time


class GestureType(Enum):
    """手势类型"""
    NONE = auto()
    PINCH = auto()           # 捏合
    OK_SIGN = auto()         # OK手势
    CLAP = auto()            # 双手合十
    SWIPE_LEFT = auto()      # 向左挥动
    SWIPE_RIGHT = auto()     # 向右挥动
    SWIPE_DOWN = auto()      # 向下挥动（重置视角）
    PALM_UP = auto()         # 掌心向上
    CROSSED_WRISTS = auto()  # 手腕交叉
    FIST = auto()            # 握拳
    OPEN_PALM = auto()       # 张开手掌
    CIRCLE_CCW = auto()      # 逆时针画圈（撤销）
    RUBBING = auto()         # 双手揉搓（平滑）
    HOLD_STILL = auto()      # 静止保持（保存）


@dataclass
class HandState:
    """单手状态"""
    # 位置信息
    palm_position: np.ndarray = field(default_factory=lambda: np.zeros(3))
    palm_normal: np.ndarray = field(default_factory=lambda: np.array([0, -1, 0]))
    palm_velocity: np.ndarray = field(default_factory=lambda: np.zeros(3))
    wrist_position: np.ndarray = field(default_factory=lambda: np.zeros(3))
    
    # 指尖位置
    thumb_tip: np.ndarray = field(default_factory=lambda: np.zeros(3))
    index_tip: np.ndarray = field(default_factory=lambda: np.zeros(3))
    middle_tip: np.ndarray = field(default_factory=lambda: np.zeros(3))
    ring_tip: np.ndarray = field(default_factory=lambda: np.zeros(3))
    pinky_tip: np.ndarray = field(default_factory=lambda: np.zeros(3))
    
    # 手指张开程度 (0=完全弯曲, 1=完全张开)
    thumb_extended: float = 0.0
    index_extended: float = 0.0
    middle_extended: float = 0.0
    ring_extended: float = 0.0
    pinky_extended: float = 0.0
    
    # 捏合状态
    is_pinching: bool = False
    pinch_distance: float = 0.0
    
    # 是否有效
    is_valid: bool = False
    is_left: bool = False
    
    # 时间戳
    timestamp: float = 0.0


@dataclass 
class GestureEvent:
    """手势事件"""
    gesture_type: GestureType
    confidence: float = 1.0
    timestamp: float = 0.0
    data: dict = field(default_factory=dict)


class GestureDetector:
    """
    手势检测器
    
    检测各种手势并触发相应回调
    """
    
    # 阈值配置
    PINCH_THRESHOLD = 0.035          # 捏合距离阈值 (米)
    CLAP_DISTANCE = 0.05             # 合十距离阈值 (米)
    CLAP_NORMAL_DOT = -0.5           # 合十法向量点积阈值
    SWIPE_VELOCITY = 0.5             # 挥动速度阈值 (米/秒)
    SWIPE_MIN_DISTANCE = 0.08        # 挥动最小距离 (米)
    OK_HOLD_TIME = 1.5               # OK手势保持时间 (秒)
    CROSSED_WRIST_DISTANCE = 0.06    # 手腕交叉距离阈值 (米)
    PALM_UP_THRESHOLD = 0.7          # 掌心向上阈值 (Y分量)
    FINGER_EXTENDED_THRESHOLD = 0.6  # 手指张开阈值
    
    def __init__(self):
        # 手部状态历史
        self._left_hand_history: deque = deque(maxlen=30)
        self._right_hand_history: deque = deque(maxlen=30)
        
        # 当前手部状态
        self._left_hand: Optional[HandState] = None
        self._right_hand: Optional[HandState] = None
        
        # 手势状态
        self._ok_gesture_start: float = 0.0
        self._ok_gesture_active: bool = False
        self._last_swipe_time: float = 0.0
        self._swipe_cooldown: float = 0.5  # 挥动冷却时间
        
        # 双手状态
        self._last_palm_distance: float = 0.0
        
        # 回调函数
        self._callbacks: dict = {}
        
        # 当前检测到的手势
        self._current_gestures: List[GestureEvent] = []
        self._gesture_status: str = ""
    
    def register_callback(self, gesture_type: GestureType, callback: Callable):
        """注册手势回调"""
        self._callbacks[gesture_type] = callback
    
    def update_hand(self, hand, leap_scale: float = 0.001):
        """
        从 Leap Motion 手部数据更新状态
        
        Args:
            hand: Leap Motion 手部对象
            leap_scale: 坐标缩放 (毫米转米)
        """
        state = HandState()
        state.is_valid = True
        state.is_left = (hand.type == 0)  # 0=左手, 1=右手
        state.timestamp = time.time()
        
        # 手掌信息
        palm = hand.palm
        state.palm_position = np.array([
            palm.position.x * leap_scale,
            palm.position.y * leap_scale,
            palm.position.z * leap_scale,
        ])
        state.palm_normal = np.array([
            palm.normal.x,
            palm.normal.y,
            palm.normal.z,
        ])
        state.palm_velocity = np.array([
            palm.velocity.x * leap_scale,
            palm.velocity.y * leap_scale,
            palm.velocity.z * leap_scale,
        ])
        
        # 手腕位置
        wrist = hand.arm.next_joint
        state.wrist_position = np.array([
            wrist.x * leap_scale,
            wrist.y * leap_scale,
            wrist.z * leap_scale,
        ])
        
        # 指尖位置
        digits = hand.digits
        state.thumb_tip = self._get_fingertip(digits[0], leap_scale)
        state.index_tip = self._get_fingertip(digits[1], leap_scale)
        state.middle_tip = self._get_fingertip(digits[2], leap_scale)
        state.ring_tip = self._get_fingertip(digits[3], leap_scale)
        state.pinky_tip = self._get_fingertip(digits[4], leap_scale)
        
        # 手指张开程度
        state.thumb_extended = self._calc_finger_extension(digits[0], leap_scale)
        state.index_extended = self._calc_finger_extension(digits[1], leap_scale)
        state.middle_extended = self._calc_finger_extension(digits[2], leap_scale)
        state.ring_extended = self._calc_finger_extension(digits[3], leap_scale)
        state.pinky_extended = self._calc_finger_extension(digits[4], leap_scale)
        
        # 捏合检测
        state.pinch_distance = np.linalg.norm(state.thumb_tip - state.index_tip)
        state.is_pinching = state.pinch_distance < self.PINCH_THRESHOLD
        
        # 存储状态
        if state.is_left:
            self._left_hand = state
            self._left_hand_history.append(state)
        else:
            self._right_hand = state
            self._right_hand_history.append(state)
    
    def _get_fingertip(self, digit, scale: float) -> np.ndarray:
        """获取指尖位置"""
        tip = digit.distal.next_joint
        return np.array([tip.x * scale, tip.y * scale, tip.z * scale])
    
    def _calc_finger_extension(self, digit, scale: float) -> float:
        """计算手指张开程度"""
        # 使用指尖到掌心的距离与手指长度的比值
        tip = digit.distal.next_joint
        base = digit.metacarpal.prev_joint
        
        tip_pos = np.array([tip.x * scale, tip.y * scale, tip.z * scale])
        base_pos = np.array([base.x * scale, base.y * scale, base.z * scale])
        
        # 计算手指长度
        length = 0
        bones = [digit.metacarpal, digit.proximal, digit.intermediate, digit.distal]
        for bone in bones:
            bone_len = np.linalg.norm(np.array([
                bone.next_joint.x - bone.prev_joint.x,
                bone.next_joint.y - bone.prev_joint.y,
                bone.next_joint.z - bone.prev_joint.z,
            ])) * scale
            length += bone_len
        
        # 实际直线距离
        actual_dist = np.linalg.norm(tip_pos - base_pos)
        
        # 归一化
        extension = actual_dist / length if length > 0 else 0
        return np.clip(extension, 0, 1)
    
    def clear_hand(self, is_left: bool):
        """清除手部状态"""
        if is_left:
            self._left_hand = None
        else:
            self._right_hand = None
    
    def detect_gestures(self) -> List[GestureEvent]:
        """
        检测所有手势
        
        Returns:
            检测到的手势事件列表
        """
        self._current_gestures.clear()
        self._gesture_status = ""
        
        current_time = time.time()
        
        # 检测单手手势（左手）
        if self._left_hand and self._left_hand.is_valid:
            self._detect_swipe(self._left_hand, self._left_hand_history)
            self._detect_palm_up(self._left_hand)
        
        # 检测单手手势（右手）
        if self._right_hand and self._right_hand.is_valid:
            self._detect_ok_gesture(self._right_hand, current_time)
        
        # 检测双手手势
        if self._left_hand and self._right_hand:
            if self._left_hand.is_valid and self._right_hand.is_valid:
                self._detect_clap()
                self._detect_crossed_wrists()
                self._detect_zoom()
        
        # 触发回调
        for event in self._current_gestures:
            if event.gesture_type in self._callbacks:
                self._callbacks[event.gesture_type](event)
        
        return self._current_gestures
    
    def _detect_swipe(self, hand: HandState, history: deque):
        """检测挥动手势"""
        if len(history) < 10:
            return
        
        current_time = time.time()
        if current_time - self._last_swipe_time < self._swipe_cooldown:
            return
        
        # 检查是否非捏合状态
        if hand.is_pinching:
            return
        
        # 计算水平速度
        velocity_x = hand.palm_velocity[0]
        
        # 计算最近的位移
        old_state = history[0]
        displacement_x = hand.palm_position[0] - old_state.palm_position[0]
        
        # 检测向左挥动
        if velocity_x < -self.SWIPE_VELOCITY and displacement_x < -self.SWIPE_MIN_DISTANCE:
            self._current_gestures.append(GestureEvent(
                gesture_type=GestureType.SWIPE_LEFT,
                timestamp=current_time,
            ))
            self._gesture_status = "⬅️ Swipe Left - 重置原点"
            self._last_swipe_time = current_time
        
        # 检测向右挥动
        elif velocity_x > self.SWIPE_VELOCITY and displacement_x > self.SWIPE_MIN_DISTANCE:
            self._current_gestures.append(GestureEvent(
                gesture_type=GestureType.SWIPE_RIGHT,
                timestamp=current_time,
            ))
            self._gesture_status = "➡️ Swipe Right - 清空绘制"
            self._last_swipe_time = current_time
    
    def _detect_ok_gesture(self, hand: HandState, current_time: float):
        """检测OK手势（保持1.5秒触发）"""
        # OK手势：拇指食指捏合，其他三指张开
        is_ok = (
            hand.is_pinching and
            hand.middle_extended > self.FINGER_EXTENDED_THRESHOLD and
            hand.ring_extended > self.FINGER_EXTENDED_THRESHOLD and
            hand.pinky_extended > self.FINGER_EXTENDED_THRESHOLD
        )
        
        if is_ok:
            if not self._ok_gesture_active:
                self._ok_gesture_active = True
                self._ok_gesture_start = current_time
                self._gesture_status = "👌 OK手势检测中..."
            else:
                hold_time = current_time - self._ok_gesture_start
                remaining = self.OK_HOLD_TIME - hold_time
                if remaining > 0:
                    self._gesture_status = f"👌 OK手势 保持 {remaining:.1f}s 导出"
                else:
                    # 触发导出
                    self._current_gestures.append(GestureEvent(
                        gesture_type=GestureType.OK_SIGN,
                        timestamp=current_time,
                    ))
                    self._gesture_status = "💾 导出模型!"
                    self._ok_gesture_active = False
        else:
            self._ok_gesture_active = False
    
    def _detect_clap(self):
        """检测双手合十"""
        left = self._left_hand
        right = self._right_hand
        
        # 计算掌心距离
        palm_distance = np.linalg.norm(left.palm_position - right.palm_position)
        
        # 计算法向量点积（相对时应该接近-1）
        normal_dot = np.dot(left.palm_normal, right.palm_normal)
        
        if palm_distance < self.CLAP_DISTANCE and normal_dot < self.CLAP_NORMAL_DOT:
            self._current_gestures.append(GestureEvent(
                gesture_type=GestureType.CLAP,
                timestamp=time.time(),
            ))
            self._gesture_status = "🙏 双手合十 - 重建网格!"
    
    def _detect_crossed_wrists(self):
        """检测手腕交叉"""
        left = self._left_hand
        right = self._right_hand
        
        # 计算手腕距离
        wrist_distance = np.linalg.norm(left.wrist_position - right.wrist_position)
        
        # 检查手腕是否交叉（左手腕在右侧，右手腕在左侧）
        is_crossed = (
            wrist_distance < self.CROSSED_WRIST_DISTANCE and
            left.wrist_position[0] > right.wrist_position[0]  # X坐标交叉
        )
        
        if is_crossed:
            self._current_gestures.append(GestureEvent(
                gesture_type=GestureType.CROSSED_WRISTS,
                timestamp=time.time(),
            ))
            self._gesture_status = "❌ 手腕交叉 - 退出!"
    
    def _detect_palm_up(self, hand: HandState):
        """检测掌心向上"""
        # 掌心法向量Y分量大于阈值表示掌心向上
        if hand.palm_normal[1] > self.PALM_UP_THRESHOLD:
            self._current_gestures.append(GestureEvent(
                gesture_type=GestureType.PALM_UP,
                timestamp=time.time(),
                data={'palm_position': hand.palm_position.copy()}
            ))
            self._gesture_status = "🖐️ 掌心向上 - 模式选择"
    
    def _detect_zoom(self):
        """检测双掌距离变化（缩放）"""
        left = self._left_hand
        right = self._right_hand
        
        palm_distance = np.linalg.norm(left.palm_position - right.palm_position)
        
        # 计算距离变化
        if self._last_palm_distance > 0:
            delta = palm_distance - self._last_palm_distance
            if abs(delta) > 0.005:  # 超过5mm才算有效
                self._current_gestures.append(GestureEvent(
                    gesture_type=GestureType.NONE,  # 用于缩放的特殊事件
                    timestamp=time.time(),
                    data={'zoom_delta': delta, 'distance': palm_distance}
                ))
        
        self._last_palm_distance = palm_distance
    
    # ==================== 属性访问 ====================
    
    @property
    def left_hand(self) -> Optional[HandState]:
        return self._left_hand
    
    @property
    def right_hand(self) -> Optional[HandState]:
        return self._right_hand
    
    @property
    def gesture_status(self) -> str:
        return self._gesture_status
    
    @property
    def has_left_hand(self) -> bool:
        return self._left_hand is not None and self._left_hand.is_valid
    
    @property
    def has_right_hand(self) -> bool:
        return self._right_hand is not None and self._right_hand.is_valid
    
    @property
    def both_hands_visible(self) -> bool:
        return self.has_left_hand and self.has_right_hand


class ViewControlGesture:
    """
    视角控制手势
    
    - 左手非捏合时平移 -> 旋转视角
    - 双掌距离变化 -> 缩放
    """
    
    ROTATE_SENSITIVITY = 200.0   # 旋转灵敏度
    ZOOM_SENSITIVITY = 2.0       # 缩放灵敏度
    
    def __init__(self):
        self._last_left_palm: Optional[np.ndarray] = None
        self._last_distance: float = 0.0
        self._rotation_active: bool = False
    
    def update(self, detector: GestureDetector) -> Tuple[Optional[Tuple[float, float]], Optional[float]]:
        """
        更新视角控制
        
        Args:
            detector: 手势检测器
            
        Returns:
            (rotation_delta, zoom_delta) - 旋转量和缩放量
        """
        rotation_delta = None
        zoom_delta = None
        
        # 左手旋转控制
        if detector.has_left_hand:
            left = detector.left_hand
            
            # 非捏合时控制旋转
            if not left.is_pinching:
                if self._last_left_palm is not None:
                    delta = left.palm_position - self._last_left_palm
                    # X移动 -> 水平旋转, Y移动 -> 垂直旋转
                    rotation_delta = (
                        delta[0] * self.ROTATE_SENSITIVITY,
                        delta[1] * self.ROTATE_SENSITIVITY
                    )
                    self._rotation_active = True
                self._last_left_palm = left.palm_position.copy()
            else:
                self._last_left_palm = None
                self._rotation_active = False
        else:
            self._last_left_palm = None
            self._rotation_active = False
        
        # 双手缩放控制
        if detector.both_hands_visible:
            left = detector.left_hand
            right = detector.right_hand
            
            distance = np.linalg.norm(left.palm_position - right.palm_position)
            
            if self._last_distance > 0:
                delta = distance - self._last_distance
                if abs(delta) > 0.003:  # 3mm阈值
                    zoom_delta = delta * self.ZOOM_SENSITIVITY
            
            self._last_distance = distance
        else:
            self._last_distance = 0.0
        
        return rotation_delta, zoom_delta
    
    @property
    def is_rotating(self) -> bool:
        return self._rotation_active


class ModeSelector:
    """
    模式选择器
    
    当左手掌心向上时，在掌心上方显示模式球
    右手触碰球体切换模式
    """
    
    BALL_OFFSET_Y = 0.08       # 球体在掌心上方的偏移
    BALL_SPACING = 0.05        # 球体间距
    BALL_RADIUS = 0.015        # 球体半径
    TOUCH_THRESHOLD = 0.03     # 触碰阈值
    
    def __init__(self, mode_names: List[str]):
        self.mode_names = mode_names
        self.current_mode = 0
        self.is_visible = False
        self.ball_positions: List[np.ndarray] = []
        self._last_touch_time = 0.0
        self._touch_cooldown = 0.5
    
    def update(self, detector: GestureDetector) -> Optional[int]:
        """
        更新模式选择器
        
        Returns:
            新选择的模式索引，如果没有变化则返回 None
        """
        current_time = time.time()
        
        # 检查左手是否掌心向上
        if detector.has_left_hand:
            left = detector.left_hand
            self.is_visible = left.palm_normal[1] > 0.7
            
            if self.is_visible:
                # 计算球体位置
                palm_pos = left.palm_position
                self.ball_positions = []
                
                n_modes = len(self.mode_names)
                start_x = -self.BALL_SPACING * (n_modes - 1) / 2
                
                for i in range(n_modes):
                    pos = palm_pos.copy()
                    pos[0] += start_x + i * self.BALL_SPACING
                    pos[1] += self.BALL_OFFSET_Y
                    self.ball_positions.append(pos)
                
                # 检测右手触碰
                if detector.has_right_hand:
                    right = detector.right_hand
                    index_tip = right.index_tip
                    
                    for i, ball_pos in enumerate(self.ball_positions):
                        dist = np.linalg.norm(index_tip - ball_pos)
                        if dist < self.TOUCH_THRESHOLD:
                            if current_time - self._last_touch_time > self._touch_cooldown:
                                self._last_touch_time = current_time
                                if i != self.current_mode:
                                    self.current_mode = i
                                    return i
        else:
            self.is_visible = False
            self.ball_positions = []
        
        return None
    
    def get_ball_geometries(self):
        """获取模式选择球的几何体数据"""
        return self.ball_positions, self.current_mode


# ============================================================
# 测试
# ============================================================

if __name__ == "__main__":
    print("手势识别模块测试")
    print("GestureType:", [g.name for g in GestureType])
    
    detector = GestureDetector()
    print(f"Pinch阈值: {detector.PINCH_THRESHOLD}m")
    print(f"OK手势保持时间: {detector.OK_HOLD_TIME}s")
    print("模块加载成功!")
