# 手部关键点检测与手势识别

基于 MediaPipe Hands 的实时手部跟踪与手势识别 Demo。

## 功能

- 摄像头实时检测手部 21 个关键点
- 区分左右手
- 识别手势：握拳、张开手掌、比划数字 1~4，手语"好"（拇指朝上）和"坏"（仅小指伸出）
- 实时可视化显示

## 技术方案

- **MediaPipe Hands** — 手部关键点检测（21 个关键点/只手）
- **关节角度法** — 判断食指~小指是否伸直（base→mid→tip 夹角 > 160°）
- **距离归一化法** — 判断拇指是否伸出（拇指尖到小指 MCP 距离 / 手掌尺寸）
- **OpenCV** — 摄像头采集与实时画面绘制

## 运行方式

```bash
# 安装依赖
pip install mediapipe opencv-python

# 运行
python hand_tracking.py
```

按 Q 键退出。

## 文件说明

| 文件 | 说明 |
|---|---|
| `hand_tracking.py` | 手部检测主程序 |
| `hand_landmarker.task` | MediaPipe 手部检测模型 |
| `index.html` | 项目展示网页 |
| `demo.mp4` | Demo 演示视频 |

## 在线演示

访问：https://nicole314159.github.io/-hand-tracking-demo/
