# -*- coding: utf-8 -*-
"""
数据处理模块
包含滤波算法、几何生成、异常检测、网格形变和手势识别
"""

from .filters import (
    FilterConfig,
    LowPassFilter,
    OneEuroFilter,
    OneEuroFilter3D,
    SlidingAverageFilter,
    ExponentialMovingAverage,
    DoubleExponentialFilter,
)
from .geometry import (
    GeometryBuilder,
    ReconstructionResult,
)
from .validator import (
    MotionValidator,
    ValidationResult,
    MotionState,
    AnomalyType,
)
from .intent_logic import (
    OriginManager,
    IntentProcessor,
    ProcessedPoint,
)
from .deformation import (
    DeformableMesh,
    DeformController,
    DeformMode,
    DeformState,
)
from .gestures import (
    GestureDetector,
    GestureType,
    GestureEvent,
    HandState,
    ViewControlGesture,
    ModeSelector,
)

__all__ = [
    # 滤波器
    "FilterConfig",
    "LowPassFilter",
    "OneEuroFilter",
    "OneEuroFilter3D",
    "SlidingAverageFilter",
    "ExponentialMovingAverage",
    "DoubleExponentialFilter",
    # 几何
    "GeometryBuilder",
    "ReconstructionResult",
    # 验证
    "MotionValidator",
    "ValidationResult",
    "MotionState",
    "AnomalyType",
    # 意图逻辑
    "OriginManager",
    "IntentProcessor",
    "ProcessedPoint",
    # 网格形变
    "DeformableMesh",
    "DeformController",
    "DeformMode",
    "DeformState",
]
