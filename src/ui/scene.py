# -*- coding: utf-8 -*-
"""
场景管理模块
Open3D 3D 场景渲染与交互控制

此模块从 scene_manager.py 导出主要类
保留此文件以保持向后兼容性
"""

from .scene_manager import (
    SceneManager,
    DrawingCanvas,
    GeometryHandle,
    GeometryType,
    CameraSettings,
)

__all__ = [
    "SceneManager",
    "DrawingCanvas",
    "GeometryHandle",
    "GeometryType",
    "CameraSettings",
]
