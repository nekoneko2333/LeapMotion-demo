# -*- coding: utf-8 -*-
"""
运动验证模块
检测异常运动数据（OOD 检测）

此模块从 intent_logic.py 导出 MotionValidator
保留此文件以保持向后兼容性
"""

from .intent_logic import (
    MotionValidator,
    ValidationResult,
    MotionState,
    AnomalyType,
)

__all__ = [
    "MotionValidator",
    "ValidationResult",
    "MotionState",
    "AnomalyType",
]
