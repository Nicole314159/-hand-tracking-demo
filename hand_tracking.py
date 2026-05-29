import cv2
import math
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

MODEL_PATH = "hand_landmarker.task"

options = vision.HandLandmarkerOptions(
    base_options=python.BaseOptions(model_asset_path=MODEL_PATH),
    running_mode=vision.RunningMode.VIDEO,
    num_hands=2,
    min_hand_detection_confidence=0.7,
    min_tracking_confidence=0.7,
)
detector = vision.HandLandmarker.create_from_options(options)

# Finger landmark indices
# thumb: 1(CMC) 2(MCP) 3(IP) 4(TIP)
# index: 5(MCP) 6(PIP) 7(DIP) 8(TIP)
# middle: 9(MCP) 10(PIP) 11(DIP) 12(TIP)
# ring: 13(MCP) 14(PIP) 15(DIP) 16(TIP)
# pinky: 17(MCP) 18(PIP) 19(DIP) 20(TIP)
FINGERS = [
    {"name": "thumb",  "tip": 4,  "mid": 3,  "base": 2},
    {"name": "index",   "tip": 8,  "mid": 6,  "base": 5},
    {"name": "middle",  "tip": 12, "mid": 10, "base": 9},
    {"name": "ring",    "tip": 16, "mid": 14, "base": 13},
    {"name": "pinky",   "tip": 20, "mid": 18, "base": 17},
]

HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (0, 9), (9, 10), (10, 11), (11, 12),
    (0, 13), (13, 14), (14, 15), (15, 16),
    (0, 17), (17, 18), (18, 19), (19, 20),
    (5, 9), (9, 13), (13, 17),
]


def angle_at_joint(a, b, c):
    """计算向量 ba 和 bc 在 b 点的夹角（度数）。a=base, b=mid, c=tip"""
    ba_x, ba_y = a.x - b.x, a.y - b.y
    bc_x, bc_y = c.x - b.x, c.y - b.y
    dot = ba_x * bc_x + ba_y * bc_y
    mag_ba = math.sqrt(ba_x ** 2 + ba_y ** 2)
    mag_bc = math.sqrt(bc_x ** 2 + bc_y ** 2)
    if mag_ba < 1e-6 or mag_bc < 1e-6:
        return 0
    cos_val = max(-1.0, min(1.0, dot / (mag_ba * mag_bc)))
    return math.degrees(math.acos(cos_val))


def is_thumb_extended(landmarks, handedness):
    """
    判断拇指是否伸出。
    核心指标：拇指尖到小指 MCP（landmark 17）的距离。
    张开手掌时拇指和小指在手掌两端，距离最大；
    拇指收起时离小指 MCP 很近。
    用手掌大小（手腕到中指 MCP）做归一化，适应不同手的大小和摄像头距离。
    """
    tip = landmarks[4]
    ip = landmarks[3]
    pinky_mcp = landmarks[17]
    wrist = landmarks[0]
    middle_mcp = landmarks[9]

    # 手掌参考尺寸（手腕 → 中指 MCP）
    palm_size = math.sqrt(
        (middle_mcp.x - wrist.x) ** 2 + (middle_mcp.y - wrist.y) ** 2
    )

    # 拇指尖到小指 MCP 的距离
    tip_to_pinky = math.sqrt(
        (tip.x - pinky_mcp.x) ** 2 + (tip.y - pinky_mcp.y) ** 2
    )

    # 拇指尖到手腕的距离 vs 拇指 IP 到手腕的距离（辅助）
    tip_to_wrist = math.sqrt(
        (tip.x - wrist.x) ** 2 + (tip.y - wrist.y) ** 2
    )
    ip_to_wrist = math.sqrt(
        (ip.x - wrist.x) ** 2 + (ip.y - wrist.y) ** 2
    )

    # 主要信号：拇指尖到小指 MCP 必须够远（相对于手掌大小）
    # 张开手掌时 thumb→pinky 距离接近或超过 palm_size
    primary = tip_to_pinky > palm_size * 0.85

    # 辅助信号：拇指尖比 IP 离手腕更远
    secondary = tip_to_wrist > ip_to_wrist

    return primary and secondary


def is_finger_extended(landmarks, tip_idx, mid_idx, base_idx, wrist):
    """判断非拇指的手指是否伸直（角度法）"""
    angle = angle_at_joint(landmarks[base_idx], landmarks[mid_idx], landmarks[tip_idx])
    return angle > 160


def count_fingers(landmarks, handedness):
    """返回每根手指是否伸直的列表"""
    result = []
    for i, f in enumerate(FINGERS):
        if i == 0:  # 拇指
            extended = is_thumb_extended(landmarks, handedness)
        else:
            extended = is_finger_extended(landmarks, f["tip"], f["mid"], f["base"], landmarks[0])
        result.append(extended)
    return result


def draw_hand(image, landmarks, fingers):
    """绘制手部骨架。伸直的指尖用绿色，弯曲的用红色。"""
    h, w = image.shape[:2]

    for s, e in HAND_CONNECTIONS:
        p1 = (int(landmarks[s].x * w), int(landmarks[s].y * h))
        p2 = (int(landmarks[e].x * w), int(landmarks[e].y * h))
        cv2.line(image, p1, p2, (0, 255, 0), 2)

    for idx, lm in enumerate(landmarks):
        cv2.circle(image, (int(lm.x * w), int(lm.y * h)), 3, (0, 0, 255), -1)

    # 指尖：伸直=绿，弯曲=红
    for i, f in enumerate(FINGERS):
        lm = landmarks[f["tip"]]
        px, py = int(lm.x * w), int(lm.y * h)
        color = (0, 255, 0) if fingers[i] else (0, 0, 255)
        cv2.circle(image, (px, py), 7, color, -1)
        cv2.circle(image, (px, py), 9, color, 2)


cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("Error: Cannot open camera")
    exit(1)

# 设置录像：MP4 格式，帧率 20fps
fourcc = cv2.VideoWriter_fourcc(*"mp4v")
fps = 20
frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
writer = cv2.VideoWriter("demo.mp4", fourcc, fps, (frame_width, frame_height))

print("Hand Tracking - Press Q to quit (auto-recording to demo.mp4)")
frame_count = 0

while True:
    ok, frame = cap.read()
    if not ok:
        break

    frame = cv2.flip(frame, 1)
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    result = detector.detect_for_video(mp_img, frame_count)
    frame_count += 1

    if result.hand_landmarks:
        for i, landmarks in enumerate(result.hand_landmarks):
            anatomical = result.handedness[i][0].category_name
            display_label = "R" if anatomical == "Left" else "L"

            fingers = count_fingers(landmarks, anatomical)
            cnt = sum(fingers)

            # 手语：拇指朝上 = 好，仅小指伸出 = 坏
            if cnt == 1 and fingers[0]:
                thumb_tip = landmarks[4]
                thumb_ip = landmarks[3]
                if thumb_tip.y < thumb_ip.y - 0.03:
                    gesture = "Good"
                else:
                    gesture = "1"
            elif cnt == 1 and fingers[4]:
                gesture = "Bad"
            elif cnt == 0:
                gesture = "Fist"
            elif cnt == 5:
                gesture = "Open"
            else:
                gesture = str(cnt)

            draw_hand(rgb, landmarks, fingers)

            h, w = rgb.shape[:2]
            wrist = landmarks[0]
            x, y = int(wrist.x * w), int(wrist.y * h)

            text = f"{display_label} | {gesture}"
            (tw, th), baseline = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 1.0, 2)
            cv2.rectangle(rgb, (x - tw // 2 - 12, y - 50),
                          (x + tw // 2 + 12, y - 5), (0, 0, 0), -1)
            cv2.putText(rgb, text, (x - tw // 2, y - 15),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 255), 2)

    cv2.putText(rgb, "Q: quit | REC", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 1)

    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    writer.write(bgr)  # 写入录像
    cv2.imshow("Hand Tracking", bgr)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
writer.release()
cv2.destroyAllWindows()
detector.close()

# 自动转码为浏览器兼容的 H.264 格式
import subprocess, os, time
time.sleep(0.5)  # 等系统释放文件
try:
    import imageio_ffmpeg
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    temp = "demo_raw.mp4"
    os.rename("demo.mp4", temp)
    result = subprocess.run([
        ffmpeg, "-y", "-i", temp,
        "-c:v", "libx264", "-preset", "fast", "-crf", "23",
        "-pix_fmt", "yuv420p", "-movflags", "+faststart",
        "demo.mp4"
    ], capture_output=True, text=True)
    if result.returncode == 0:
        os.remove(temp)
        print("Video saved to demo.mp4 (H.264, browser-compatible)")
    else:
        print("Video saved to demo.mp4")
except Exception as e:
    print(f"Video saved to demo.mp4")
