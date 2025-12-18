# -*- coding: utf-8 -*-
"""
Leap Motion 客户端模块
使用多线程实现高频率（120Hz）手势数据采集
"""

import sys
import time
import threading
import queue
from dataclasses import dataclass
from typing import Optional, Tuple
import numpy as np

# 添加 leapc_cffi 路径
sys.path.insert(0, ".")

import leapc_cffi as leap


@dataclass
class HandData:
    """手部数据结构"""
    index_tip: np.ndarray      # 食指指尖位置 (x, y, z) 单位：米
    thumb_tip: np.ndarray      # 拇指指尖位置 (x, y, z) 单位：米
    is_pinching: bool          # 是否正在捏合
    pinch_distance: float      # 捏合距离（米）
    timestamp: float           # 时间戳
    hand_id: int               # 手部 ID
    confidence: float          # 置信度


class LeapMotionClient:
    """
    Leap Motion 多线程客户端
    
    在独立线程中以 120Hz 频率轮询设备数据，
    通过 Queue 将处理后的数据传递给主线程。
    
    使用示例:
        client = LeapMotionClient(pinch_threshold=0.03)
        client.start()
        
        while True:
            data = client.get_data()  # 非阻塞获取
            if data:
                print(data.index_tip, data.is_pinching)
        
        client.stop()
    """
    
    # Leap Motion 坐标系到 Open3D 坐标系的转换因子
    MM_TO_METERS = 1.0 / 1000.0
    
    # 默认捏合阈值（米）
    DEFAULT_PINCH_THRESHOLD = 0.030
    
    # 轮询频率（Hz）
    POLL_RATE = 120
    POLL_INTERVAL = 1.0 / POLL_RATE
    
    # 连接超时（毫秒）
    CONNECTION_TIMEOUT_MS = 1000
    
    def __init__(
        self,
        pinch_threshold: float = DEFAULT_PINCH_THRESHOLD,
        queue_maxsize: int = 100,
    ):
        """
        初始化 Leap Motion 客户端
        
        Args:
            pinch_threshold: 捏合判定阈值（米），默认 3cm
            queue_maxsize: 数据队列最大容量
        """
        self.pinch_threshold = pinch_threshold
        self._data_queue: queue.Queue[HandData] = queue.Queue(maxsize=queue_maxsize)
        
        # 线程控制
        self._running = False
        self._thread: Optional[threading.Thread] = None
        self._lock = threading.Lock()
        
        # Leap Motion 连接
        self._lib = leap.libleapc
        self._ffi = leap.ffi
        self._connection = None
        self._connected = False
        
        # 统计信息
        self._frame_count = 0
        self._last_stats_time = time.time()
        self._actual_fps = 0.0
        
    def _init_connection(self) -> bool:
        """
        初始化 Leap Motion 连接
        
        Returns:
            是否连接成功
        """
        try:
            # 创建连接指针
            connection_ptr = self._ffi.new("LEAP_CONNECTION*")
            
            # 创建连接（两个参数：配置为 NULL，连接指针）
            result = self._lib.LeapCreateConnection(self._ffi.NULL, connection_ptr)
            
            if result != self._lib.eLeapRS_Success:
                print(f"[LeapClient] 创建连接失败，错误码: {result}")
                return False
            
            self._connection = connection_ptr[0]
            
            # 打开连接
            result = self._lib.LeapOpenConnection(self._connection)
            if result != self._lib.eLeapRS_Success:
                print(f"[LeapClient] 打开连接失败，错误码: {result}")
                return False
            
            self._connected = True
            print("[LeapClient] Leap Motion 连接成功")
            return True
            
        except Exception as e:
            print(f"[LeapClient] 连接初始化异常: {e}")
            return False
    
    def _close_connection(self):
        """关闭 Leap Motion 连接"""
        if self._connection is not None:
            try:
                self._lib.LeapCloseConnection(self._connection)
                self._lib.LeapDestroyConnection(self._connection)
                print("[LeapClient] 连接已关闭")
            except Exception as e:
                print(f"[LeapClient] 关闭连接异常: {e}")
            finally:
                self._connection = None
                self._connected = False
    
    def _extract_hand_data(self, hand) -> HandData:
        """
        从 Leap Motion 手部数据中提取关键信息
        
        Args:
            hand: Leap Motion 手部结构体
            
        Returns:
            HandData 数据结构
        """
        # 提取食指指尖位置（digits[1] = 食指，distal.next_joint = 指尖）
        index_finger = hand.digits[1]
        index_tip_raw = index_finger.distal.next_joint
        index_tip = np.array([
            index_tip_raw.x,
            index_tip_raw.y,
            index_tip_raw.z
        ]) * self.MM_TO_METERS
        
        # 提取拇指指尖位置（digits[0] = 拇指）
        thumb_finger = hand.digits[0]
        thumb_tip_raw = thumb_finger.distal.next_joint
        thumb_tip = np.array([
            thumb_tip_raw.x,
            thumb_tip_raw.y,
            thumb_tip_raw.z
        ]) * self.MM_TO_METERS
        
        # 计算捏合距离
        pinch_distance = np.linalg.norm(index_tip - thumb_tip)
        
        # 判断是否捏合
        is_pinching = pinch_distance < self.pinch_threshold
        
        return HandData(
            index_tip=index_tip,
            thumb_tip=thumb_tip,
            is_pinching=is_pinching,
            pinch_distance=pinch_distance,
            timestamp=time.time(),
            hand_id=hand.id,
            confidence=hand.confidence,
        )
    
    def _poll_loop(self):
        """
        数据轮询主循环（在独立线程中运行）
        维持 120Hz 的采集频率
        """
        print("[LeapClient] 轮询线程启动")
        
        # 初始化连接
        if not self._init_connection():
            print("[LeapClient] 无法初始化连接，轮询线程退出")
            return
        
        # 创建消息缓冲区
        msg = self._ffi.new("LEAP_CONNECTION_MESSAGE*")
        
        last_poll_time = time.time()
        
        while self._running:
            try:
                # 轮询设备
                result = self._lib.LeapPollConnection(
                    self._connection,
                    self.CONNECTION_TIMEOUT_MS,
                    msg
                )
                
                if result == self._lib.eLeapRS_Success:
                    # 检查是否为跟踪事件
                    if msg.type == self._lib.eLeapEventType_Tracking:
                        frame = msg.tracking_event
                        
                        # 检查是否有手部数据
                        if frame.nHands > 0:
                            # 处理第一只手（可扩展为多手支持）
                            hand = frame.pHands[0]
                            hand_data = self._extract_hand_data(hand)
                            
                            # 尝试放入队列（非阻塞）
                            try:
                                self._data_queue.put_nowait(hand_data)
                            except queue.Full:
                                # 队列满时丢弃最旧的数据
                                try:
                                    self._data_queue.get_nowait()
                                    self._data_queue.put_nowait(hand_data)
                                except queue.Empty:
                                    pass
                            
                            # 更新帧计数
                            self._frame_count += 1
                
                # 维持目标频率
                current_time = time.time()
                elapsed = current_time - last_poll_time
                sleep_time = self.POLL_INTERVAL - elapsed
                
                if sleep_time > 0:
                    time.sleep(sleep_time)
                
                last_poll_time = time.time()
                
                # 每秒更新 FPS 统计
                if current_time - self._last_stats_time >= 1.0:
                    self._actual_fps = self._frame_count / (current_time - self._last_stats_time)
                    self._frame_count = 0
                    self._last_stats_time = current_time
                    
            except Exception as e:
                print(f"[LeapClient] 轮询异常: {e}")
                time.sleep(0.01)
        
        # 清理连接
        self._close_connection()
        print("[LeapClient] 轮询线程退出")
    
    def start(self) -> bool:
        """
        启动客户端
        
        Returns:
            是否启动成功
        """
        with self._lock:
            if self._running:
                print("[LeapClient] 客户端已在运行")
                return True
            
            self._running = True
            self._thread = threading.Thread(
                target=self._poll_loop,
                name="LeapMotionPollThread",
                daemon=True
            )
            self._thread.start()
            
            # 等待连接建立
            time.sleep(0.5)
            
            return self._connected
    
    def stop(self):
        """停止客户端"""
        with self._lock:
            if not self._running:
                return
            
            self._running = False
        
        # 等待线程结束
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None
        
        # 清空队列
        while not self._data_queue.empty():
            try:
                self._data_queue.get_nowait()
            except queue.Empty:
                break
        
        print("[LeapClient] 客户端已停止")
    
    def get_data(self) -> Optional[HandData]:
        """
        非阻塞获取手部数据
        
        Returns:
            HandData 或 None（如果队列为空）
        """
        try:
            return self._data_queue.get_nowait()
        except queue.Empty:
            return None
    
    def get_data_blocking(self, timeout: float = 1.0) -> Optional[HandData]:
        """
        阻塞获取手部数据
        
        Args:
            timeout: 超时时间（秒）
            
        Returns:
            HandData 或 None（如果超时）
        """
        try:
            return self._data_queue.get(timeout=timeout)
        except queue.Empty:
            return None
    
    def get_all_data(self) -> list[HandData]:
        """
        获取队列中所有数据
        
        Returns:
            HandData 列表
        """
        data_list = []
        while True:
            try:
                data_list.append(self._data_queue.get_nowait())
            except queue.Empty:
                break
        return data_list
    
    @property
    def is_running(self) -> bool:
        """客户端是否正在运行"""
        return self._running
    
    @property
    def is_connected(self) -> bool:
        """是否已连接到设备"""
        return self._connected
    
    @property
    def fps(self) -> float:
        """实际采集帧率"""
        return self._actual_fps
    
    @property
    def queue_size(self) -> int:
        """当前队列中的数据数量"""
        return self._data_queue.qsize()


# 测试代码
if __name__ == "__main__":
    print("=" * 50)
    print("Leap Motion 客户端测试")
    print("=" * 50)
    
    client = LeapMotionClient(pinch_threshold=0.03)
    
    if not client.start():
        print("启动失败，请检查 Leap Motion 设备连接")
        sys.exit(1)
    
    print("开始采集数据，按 Ctrl+C 退出...\n")
    
    try:
        while True:
            data = client.get_data()
            
            if data is not None:
                pinch_status = "✓ 捏合中" if data.is_pinching else "  未捏合"
                print(
                    f"[{client.fps:5.1f} FPS] "
                    f"食指: ({data.index_tip[0]:+.3f}, {data.index_tip[1]:+.3f}, {data.index_tip[2]:+.3f}) | "
                    f"距离: {data.pinch_distance*100:.1f}cm | "
                    f"{pinch_status}"
                )
            
            time.sleep(0.01)
            
    except KeyboardInterrupt:
        print("\n\n用户中断")
    finally:
        client.stop()
        print("测试结束")
