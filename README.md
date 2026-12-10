# LifeAfter Mobile AI Agent (MaaFramework + OpenVINO + Local VLM)

电脑端运行的安卓真机实时视觉操控系统（以《明日之后》野外自动采集为原型场景），采用 **「外层 MaaFramework JSON Pipeline + 内层快慢双系统闭环」** 架构，所有虚拟环境、缓存、便携版 ADB 与数据集均可完全隔离在当前项目目录内。

## 核心架构

- **通信与多指执行层（MaaFramework + MinicapStream + Maatouch）**
  - 针对安卓真机显式启用 `MinicapStream` 低延迟抓帧（OPPO A96 5G 实测约 41–102 ms/帧，相比框架默认抓图提速 7 倍以上）。
  - `TouchHarness`（[src/control/touch_harness.py](src/control/touch_harness.py)）通过 `contact=0` / `contact=1` 槽位隔离实现左手三段式动态摇杆与右手阻尼转视角并发控制，并在退出或异常时自动全槽位抬起。
- **快系统 System 1（[src/brain/gather_loop.py](src/brain/gather_loop.py)）**
  - **小地图朝向解算**（[src/vision/minimap.py](src/vision/minimap.py)）：360° 旋转模板匹配 + 昼夜自适应亮度/饱和度评分，稳定识别固定北向小地图中心的白色朝向箭头。
  - **小地图资源识别**（[src/vision/yolo_openvino.py](src/vision/yolo_openvino.py)）：基于 `YOLOv8n` 训练并导出 OpenVINO IR，支持 Intel Arc GPU / CPU 推理（Arc B580 实测约 2.56 ms/帧）。
  - **双模式交互**：区分「带 `采集` 按钮的草本/果实（麻、浆果、南瓜等）」与「`等级` 横幅 + 拳头/斧头键砍伐的树木/矿石（柿子树等）」，并结合 `采集中` 读条模板智能等待。
- **慢系统 System 2（[src/brain/slow_vlm.py](src/brain/slow_vlm.py)、[src/brain/vlm_rescue.py](src/brain/vlm_rescue.py)）**
  - 快系统遇到卡死或长时间无目标时，通过 MaaFramework `context.override_next` 切往 `SlowVlmRescue`，对接本地 OpenAI 兼容小参数多模态服务（或走安全的确定性绕障兜底）并校验动作前后帧变化。

## 目录结构

```text
├── assets/
│   ├── pipeline/gather_pipeline.json  # MaaFramework 宏观状态流
│   └── templates/                     # 箭头、采集按钮、读条与资源模板
├── configs/
│   ├── agent.yaml                     # OpenVINO 模型、采集逻辑与本地 VLM 配置
│   ├── device.yaml                    # 真机通道与实测视角灵敏度 (px_per_deg)
│   └── game_roi.yaml                  # 归一化屏幕 ROI 坐标
├── src/
│   ├── probe_device.py                # 真机连接、各截图通道延迟基线与双指测试
│   ├── calibrate_roi.py               # ROI 叠框可视化校验
│   ├── calibrate_camera.py            # 视角灵敏度 (px/deg) 自动标定
│   ├── collect_data.py                # 真机后台去重采图脚本
│   ├── auto_label_minimap.py          # 小地图图标模板自动标注 YOLO 数据集
│   ├── train_yolo.py                  # 本地训练 YOLOv8n 并导出 OpenVINO IR
│   └── run_agent.py                   # MaaFramework Agent 主入口
└── env_shell.ps1                      # 项目级隔离环境变量脚本
```

## 快速开始

1. **激活隔离环境与便携版 ADB**：
   把 Google `platform-tools` 解压至 `tools/platform-tools/`，创建 `.venv` 并安装依赖：
   ```powershell
   . .\env_shell.ps1
   uv venv .venv --python 3.11
   uv pip install --python .venv\Scripts\python.exe -r requirements.txt
   ```
2. **真机探测与视角灵敏度标定**：
   ```powershell
   .\.venv\Scripts\python.exe -m src.probe_device
   .\.venv\Scripts\python.exe -m src.calibrate_camera
   ```
3. **采图、自动标注与导出 OpenVINO 模型**：
   ```powershell
   .\.venv\Scripts\python.exe -m src.collect_data --fps 2.5 --tag gather_real
   .\.venv\Scripts\python.exe -m src.auto_label_minimap
   .\.venv\Scripts\python.exe -m src.train_yolo --data datasets\yolo_minimap\data.yaml --epochs 30 --imgsz 256 --name minimap
   ```
4. **自检与运行**：
   ```powershell
   .\.venv\Scripts\python.exe -m src.run_agent --dry-run
   .\.venv\Scripts\python.exe -m src.run_agent
   ```
