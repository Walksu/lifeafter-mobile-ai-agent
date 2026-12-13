# LifeAfter Mobile AI Agent (MaaFramework + OpenVINO + Local VLM)

电脑端运行的安卓真机实时视觉操控系统（以《明日之后》野外自动采集为原型场景），采用 **「外层 MaaFramework JSON Pipeline + 内层快慢双系统闭环」** 架构，所有虚拟环境、缓存、便携版 ADB 与数据集均可完全隔离在当前项目目录内。

## 核心架构

- **通信与多指执行层（MaaFramework + MinicapStream + Maatouch）**
  - 针对安卓真机显式启用 `MinicapStream` 低延迟抓帧（OPPO A96 5G 实测约 41–102 ms/帧，相比框架默认抓图提速 7 倍以上）。
  - `TouchHarness`（[src/control/touch_harness.py](src/control/touch_harness.py)）通过 `contact=0` / `contact=1` 槽位隔离实现左手三段式动态摇杆与右手阻尼转视角并发控制，并在退出或异常时自动全槽位抬起。
- **快系统 System 1（[src/brain/gather_loop.py](src/brain/gather_loop.py) 调度层 + 3 个职责模块）**
  - **寻路与防绕圈（[src/brain/navigator.py](src/brain/navigator.py)）**：结合 `YOLOv8n` + 遮挡/残缺柿子检测、水路射线穿透与 25s 阻塞扇区记忆、宽幅脱离漫游（[src/vision/minimap.py](src/vision/minimap.py)、[src/vision/obstacle.py](src/vision/obstacle.py)）。
  - **近距对准与砍伐（[src/brain/harvester.py](src/brain/harvester.py)）**：`dist <= 14px` 细粒度 IBVS 树干对焦、横幅触发后先垫步贴近并校验 `detect_chop_ready_axe`（[src/vision/combat_and_trunk.py](src/vision/combat_and_trunk.py)），支持「草本 `采集`」与「`柿子树` 砍伐」双模式。
  - **主动战斗与血量避险（[src/brain/combat.py](src/brain/combat.py)）**：结合左上角血条骤降（[src/vision/hud.py](src/vision/hud.py)）、边缘红闪与小地图红叉威胁，自动切枪/切刀走位反击并在低血量时疾跑脱战。
- **确定性 2D 弹窗前置分流 + 慢系统 System 2（[src/brain/dialog_triage.py](src/brain/dialog_triage.py)、[src/brain/slow_vlm.py](src/brain/slow_vlm.py)、[src/brain/vlm_rescue.py](src/brain/vlm_rescue.py)）**
  - 异常退出先经过 `CheckKnownDialogs` 匹配已知 2D 弹窗模板（`assets/templates/dialogs/` 满包/复活/重连/关闭），未命中再进 `SlowVlmRescue`。
  - 支持本地 7B 量化 VLM（如 12GB Arc B580 跑 `ui-tars-1.5-7b`）原生 `Action: click/drag/press_back` 语法及 JSON 兜底，并将每次救援后的 0.55s 帧变化率与来源（VLM / 确定性绕障）记录到 `logs/rescue_metrics.jsonl`。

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
│   ├── brain/                         # 快/慢双系统决策层
│   │   ├── gather_loop.py             # System-1 状态调度主循环
│   │   ├── navigator.py               # 小地图寻路、阻塞扇区记忆与主动避障
│   │   ├── harvester.py               # 近距 IBVS 对焦、采摘与砍伐
│   │   ├── combat.py                  # 遇怪切武器反击与低血量脱战
│   │   ├── dialog_triage.py           # 确定性 2D 弹窗分流
│   │   ├── slow_vlm.py                # 本地 VLM 客户端与动作解析
│   │   └── vlm_rescue.py              # System-2 脱困与确定性绕障兜底
│   ├── control/touch_harness.py       # 双指隔离动态摇杆与 IBVS 视角控制
│   ├── vision/                        # 小地图、障碍、HUD 血条、战斗与树干感知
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
