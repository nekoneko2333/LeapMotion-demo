# Air Sculpting - 空气雕塑

基于 Leap Motion 手势追踪的 3D 实时雕塑系统

![Python](https://img.shields.io/badge/Python-3.12-blue)
![Open3D](https://img.shields.io/badge/Open3D-0.18-green)
![Leap Motion](https://img.shields.io/badge/Leap%20Motion-Gemini-orange)

## 📖 项目简介

Air Sculpting 是一个创新的人机交互项目，让用户可以在空中用手势"雕刻"3D 模型。系统使用 Leap Motion 控制器实时追踪手部动作，将手指捏合动作转化为对虚拟粘土球的形变操作。

### 核心特性

- 🖐️ **手势追踪**：实时捕捉 27 个手部关节点
- 🎨 **实时形变**：基于 KD-Tree 的高效网格形变
- 👁️ **视觉预选**：Apple Vision Pro 风格的高亮反馈
- 🔄 **锚点交互**：HoloLens 2 风格的稳定视角控制
- 📐 **1欧元滤波**：自适应滤波消除手部抖动
- 💾 **OBJ 导出**：保存雕塑作品

## 📁 项目结构

```
Air-Sculpting/
├── main.py                 # 主入口（调用 step3）
├── step1_read_hand.py      # 基础：手部数据读取
├── step2_draw_trajectory.py # 进阶：空间轨迹绘制
├── step3_deform_mesh.py    # 核心：网格形变（键盘控制）
├── step6_advanced.py       # 高级：全手势控制版本
│
├── src/                    # 源码模块
│   ├── processing/         # 数据处理
│   │   ├── deformation.py  # 网格形变算法
│   │   ├── filters.py      # 1欧元滤波器
│   │   ├── gestures.py     # 手势识别
│   │   └── geometry.py     # 几何计算
│   ├── hardware/           # 硬件接口
│   │   └── leap_client.py  # Leap Motion 封装
│   └── ui/                 # 可视化
│       └── scene.py        # 场景管理
│
├── leapc_cffi/             # Leap Motion C API 绑定
├── exports/                # 导出的模型文件
└── run.bat                 # Windows 快速启动
```

## 🚀 快速开始

### 环境要求

- Windows 10/11
- Python 3.10+
- Leap Motion Controller (推荐 Gemini 手势追踪服务)
- 显卡支持 OpenGL 3.3+

### 安装步骤

1. **安装 Leap Motion 驱动**
   
   从 [Ultraleap 官网](https://developer.leapmotion.com/) 下载并安装 Gemini 手势追踪服务。

2. **创建 Python 环境**
   
   ```bash
   conda create -n leap python=3.12
   conda activate leap
   ```

3. **安装依赖**
   
   ```bash
   pip install open3d numpy scipy
   ```

4. **运行程序**
   
   ```bash
   # 方式1：使用批处理
   run.bat
   
   # 方式2：命令行
   conda activate leap
   python main.py
   ```

## 🎮 操作指南

### Step 3: 网格形变模式（键盘 + 手势）

这是核心的雕塑模式，使用键盘辅助控制。

#### 手势操作

| 手势 | 功能 |
|:---|:---|
| 右手捏合（拇指 + 食指）| 激活形变 |
| 捏合 + 靠近网格 | 进行雕刻 |
| 首次捏合 | 设置原点 |

#### 键盘快捷键

| 按键 | 功能 |
|:---|:---|
| `1` | 拉伸模式 - 向外拉出网格 |
| `2` | 推压模式 - 向内推入网格 |
| `3` | 平滑模式 - 平滑局部区域 |
| `4` | 膨胀模式 - 沿法向量膨胀 |
| `R` | 重置网格到初始状态 |
| `Z` | 撤销上一步操作 |
| `S` | 保存模型为 OBJ 文件 |
| `G` | 全局平滑 |
| `H` | 显示/隐藏手部模型 |
| `F` | 重置视角 |
| `Q` / `ESC` | 退出程序 |

#### 鼠标操作

| 操作 | 功能 |
|:---|:---|
| 左键拖动 | 旋转视角 |
| 滚轮 | 缩放 |
| Ctrl + 左键 | 平移 |

---

### Step 6: 高级手势控制（全手势，无键盘）

参考 HoloLens 2 和 Apple Vision Pro 的交互设计，实现完全无键盘的操作。

#### 视角控制（锚点模式）

| 手势 | 功能 |
|:---|:---|
| 左手捏合 + 移动 | 旋转视角（松开锁定） |
| 双手同时捏合 + 拉开/合拢 | 缩放视图 |
| 左手向下挥动 | 重置视角 |

#### 模式选择（空间 UI）

| 手势 | 功能 |
|:---|:---|
| 左手掌心向上 | 显示模式菜单 |
| 右手食指靠近 | 接近高亮预览 |
| 右手食指触碰 | 选择模式 |

模式颜色：
- 🔴 红色 = 拉伸
- 🔵 蓝色 = 推压
- 🟢 绿色 = 平滑
- 🟡 黄色 = 膨胀

#### 特殊操作

| 手势 | 功能 |
|:---|:---|
| 左手逆时针画圈 | 撤销 |
| 右手握拳静止 2 秒 | 保存模型 |
| 双手合十 | 重建网格 |

#### 视觉反馈

- **高亮光圈**：当手指靠近网格时，显示金色预选光圈
- **手部模型**：实时显示手部骨架（左手绿色，右手蓝色）
- **捏合指示**：捏合时显示红色高亮

## 🔧 技术架构

### 形变算法

```
1. KD-Tree 查询最近顶点
2. 计算影响权重（距离衰减）
3. 根据模式计算位移向量
4. 应用拉普拉斯平滑防止撕裂
5. 更新法向量
```

### 1欧元滤波器

自适应低通滤波，平衡延迟和抖动：
- 低速移动：强平滑，减少抖动
- 高速移动：弱平滑，减少延迟

### 锚点交互

HoloLens 2 风格的稳定交互：
- 捏合瞬间锁定锚点
- 移动计算相对位移
- 松开保持当前状态

## 📊 性能优化

| 优化项 | 方法 |
|:---|:---|
| 顶点查询 | scipy.spatial.cKDTree, O(log n) |
| 形变计算 | NumPy 向量化 |
| 渲染更新 | 仅更新变化的几何体 |
| 手部追踪 | 1欧元滤波去噪 |

## 📝 开发日志

### 已实现

- [x] Leap Motion 手部追踪集成
- [x] 实时 3D 可视化
- [x] 网格形变（拉伸/推压/平滑/膨胀）
- [x] 撤销/重做系统
- [x] OBJ 模型导出
- [x] 1欧元滤波器
- [x] 视觉预选高亮
- [x] 锚点模式视角控制
- [x] 空间 UI 模式选择

### 未来计划

- [ ] 更多形变工具（雕刻刀、拉伸线等）
- [ ] 多材质支持
- [ ] VR 头显集成
- [ ] 网络协作模式

## 🤝 参考资料

- [Leap Motion SDK](https://developer.leapmotion.com/)
- [Open3D Documentation](http://www.open3d.org/docs/)
- [1€ Filter Paper](https://gery.casiez.net/1euro/)
- [HoloLens 2 Interaction Guidelines](https://docs.microsoft.com/hololens/)

## 📄 许可证

本项目仅供学习交流使用。

---

**人机交互技术 课程大作业**

2025 年 12 月
