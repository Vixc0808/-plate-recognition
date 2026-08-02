# -*- coding: utf-8 -*-
"""
摄像头实时车牌检测+识别
======================
打开摄像头，实时检测画面中的车牌并识别车牌号。

用法：
  python camera_realtime.py                 # 默认摄像头 (ID=0)
  python camera_realtime.py  --camera 1     # 指定摄像头 ID
  python camera_realtime.py  --width 1280 --height 720

控制键：
  Q / ESC  →  退出程序
  S        →  截图保存到 camera_results/
  P / 空格 →  暂停 / 继续

依赖：
  - 项目已有的 YOLO 检测模型 (runs/detect/train-3/weights/best.pt)
  - 项目已有的 CRNN 识别模型 (plate_ocr_best.pth)
"""

import os
import sys

# ==== 必须在 import torch 之前设置，解决 Windows 下 torch + opencv 的 OpenMP 冲突 ====
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'

import cv2
import torch
import numpy as np
import time
from collections import deque

# ==== 复用现有 pipeline 的全部核心函数 ====
from plate_recognition_pipeline import (
    load_yolo_model, load_ocr_model,
    crop_plate_roi, preprocess_for_corners, find_plate_contour,
    perspective_correct, preprocess_plate, ocr_recognize,
    draw_results,
    YOLO_MODEL_PATH, OCR_MODEL_PATH, IMG_W, IMG_H,
)


# ============================================================
# 可调参数
# ============================================================
DETECT_EVERY_N = 3          # 每 N 帧跑一次 YOLO 检测（跳帧省算力）
CONF_THRESHOLD = 0.25       # YOLO 置信度阈值（摄像头画面噪声多，适当放宽）
PADDING = 5                 # ROI 裁剪边距（像素）
IOU_CACHE_THRESHOLD = 0.5   # IoU > 此值视为同一车牌，复用 OCR 结果
CACHE_MAX_AGE = 25          # 缓存过期帧数（约 1-2 秒）


# ============================================================
# 工具函数
# ============================================================
def compute_iou(box1, box2):
    """
    计算两个 xyxy 格式边界框的 IoU（交并比）。
    用于判断前后两帧检测到的车牌是否是同一个。
    """
    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])

    inter_w = max(0, x2 - x1)
    inter_h = max(0, y2 - y1)
    inter = inter_w * inter_h

    area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
    area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])
    union = area1 + area2 - inter

    return inter / union if union > 0 else 0.0


def update_cache(cache):
    """
    维护 OCR 结果缓存：递增每条记录的年龄，移除过期条目。
    缓存结构: [[box, text, age], ...]
    """
    for entry in cache:
        entry[2] += 1
    cache[:] = [e for e in cache if e[2] < CACHE_MAX_AGE]


class FPSCounter:
    """滑动窗口 FPS 计数器"""

    def __init__(self, window=30):
        self._times = deque(maxlen=window)

    def tick(self):
        self._times.append(time.time())

    @property
    def fps(self):
        if len(self._times) < 2:
            return 0.0
        return (len(self._times) - 1) / (self._times[-1] - self._times[0])


# ============================================================
# 单帧处理（检测 + 矫正 + OCR）
# ============================================================
def process_frame(frame, yolo_model, ocr_model, device, cache):
    """
    对一帧画面执行完整的 检测→矫正→识别 流程。

    参数
    ----
    frame      : BGR 图像 (numpy array)
    yolo_model : 已加载的 YOLO 模型
    ocr_model  : 已加载的 CRNN 模型
    device     : torch 设备
    cache      : OCR 结果缓存列表

    返回
    ----
    boxes   : [(x1, y1, x2, y2), ...]  裁剪坐标
    texts   : [str, ...]                识别出的车牌号
    confs   : [float, ...]              YOLO 置信度
    methods : [str, ...]                矫正方式
    """
    h, w = frame.shape[:2]

    # ---- YOLO 检测 ----
    results = yolo_model(frame, conf=CONF_THRESHOLD, verbose=False)
    result = results[0]

    if result.boxes is None or len(result.boxes) == 0:
        return [], [], [], []

    boxes_tensor = result.boxes.xyxy
    confs_tensor = result.boxes.conf

    boxes_out = []
    texts_out = []
    confs_out = []
    methods_out = []

    for i in range(len(boxes_tensor)):
        box = boxes_tensor[i]
        conf = float(confs_tensor[i])

        # ---- 检查缓存：同一车牌不重复跑 OCR ----
        cached_text = None
        for entry in cache:
            if compute_iou([int(v) for v in box], entry[0]) > IOU_CACHE_THRESHOLD:
                cached_text = entry[1]
                entry[2] = 0  # 重置年龄（仍在画面中）
                break

        if cached_text is not None:
            boxes_out.append([int(v) for v in box])
            texts_out.append(cached_text)
            confs_out.append(conf)
            methods_out.append("cached")
            continue

        # ---- Step 1: 裁剪 ROI ----
        roi, crop_coords = crop_plate_roi(frame, box, padding=PADDING)
        roi_h, roi_w = roi.shape[:2]

        if roi_w < 20 or roi_h < 20:
            continue

        # ---- Step 2: 角点检测 + 透视矫正 ----
        corrected = None
        method = "resize_fallback"

        try:
            edges = preprocess_for_corners(roi)
            corners = find_plate_contour(edges, roi_w * roi_h)
            if corners is not None:
                corrected = perspective_correct(roi, corners)
                method = "perspective"
        except cv2.error:
            pass

        if corrected is None:
            corrected = cv2.resize(roi, (IMG_W, IMG_H))

        # ---- Step 3: OCR 识别 ----
        plate_tensor = preprocess_plate(corrected)
        plate_text = ocr_recognize(ocr_model, plate_tensor, device)

        # ---- 写入缓存 ----
        cache.append([crop_coords, plate_text, 0])

        boxes_out.append(crop_coords)
        texts_out.append(plate_text)
        confs_out.append(conf)
        methods_out.append(method)

    return boxes_out, texts_out, confs_out, methods_out


# ============================================================
# 状态提示叠加（用 OpenCV，避免每帧调 PIL）
# ============================================================
def draw_status_overlay(frame, fps, frame_count, plate_count, flash):
    """在画面上叠加 FPS / 帧数 / 检测数量 / 截图闪光"""
    h, w = frame.shape[:2]

    # 半透明顶部信息栏
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (w, 55), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.35, frame, 0.65, 0, frame)

    # FPS
    fps_color = (0, 255, 0) if fps >= 10 else (0, 165, 255)
    cv2.putText(frame, f"FPS: {fps:.1f}", (10, 22),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, fps_color, 1, cv2.LINE_AA)

    # 帧数 & 检测数
    detect_color = (0, 255, 0) if plate_count > 0 else (150, 150, 150)
    cv2.putText(frame, f"Frame: {frame_count}  |  Plates: {plate_count}",
                (120, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.5, detect_color, 1, cv2.LINE_AA)

    # 快捷键提示（右下角）
    hints = "Q:退出 | S:截图 | 空格:暂停"
    (tw, th), _ = cv2.getTextSize(hints, cv2.FONT_HERSHEY_SIMPLEX, 0.4, 1)
    cv2.putText(frame, hints, (w - tw - 10, h - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.4, (120, 120, 120), 1, cv2.LINE_AA)

    # 截图闪光效果（白色短暂闪烁）
    if flash > 0:
        alpha = flash / 15.0 * 0.3
        white = np.ones_like(frame, dtype=np.uint8) * 255
        frame[:] = cv2.addWeighted(frame, 1 - alpha, white, alpha, 0)


# ============================================================
# 主程序
# ============================================================
def main():
    # ---- 命令行参数 ----
    camera_id = 0
    target_w = 640
    target_h = 480

    i = 1
    while i < len(sys.argv):
        arg = sys.argv[i]
        if arg == "--camera" and i + 1 < len(sys.argv):
            camera_id = int(sys.argv[i + 1])
            i += 2
        elif arg == "--width" and i + 1 < len(sys.argv):
            target_w = int(sys.argv[i + 1])
            i += 2
        elif arg == "--height" and i + 1 < len(sys.argv):
            target_h = int(sys.argv[i + 1])
            i += 2
        elif arg in ("-h", "--help"):
            print(__doc__)
            sys.exit(0)
        else:
            i += 1

    # ---- 设备 ----
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"设备: {device}")

    # ---- 加载模型 ----
    print("加载模型中...")
    yolo_model = load_yolo_model(YOLO_MODEL_PATH)
    ocr_model = load_ocr_model(OCR_MODEL_PATH, device)

    # ---- 打开摄像头 ----
    print(f"\n打开摄像头 (ID={camera_id})...")
    cap = cv2.VideoCapture(camera_id)

    if not cap.isOpened():
        print(f"\n[ERROR] 无法打开摄像头 {camera_id}")
        print("  请尝试其他 ID: python camera_realtime.py --camera 0")
        print("  或检查摄像头是否被其他程序占用。")
        sys.exit(1)

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, target_w)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, target_h)
    actual_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    actual_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(f"  分辨率: {actual_w} x {actual_h}")

    # ---- 输出目录 ----
    SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
    output_dir = os.path.join(SCRIPT_DIR, "camera_results")
    os.makedirs(output_dir, exist_ok=True)

    # ---- 状态变量 ----
    frame_count = 0
    paused = False
    cache = []                        # OCR 缓存: [[box, text, age], ...]
    last_boxes, last_texts = [], []
    last_confs, last_methods = [], []
    flash_timer = 0                   # 截图闪光倒计时
    fps_counter = FPSCounter()

    # ---- 启动提示 ----
    print("\n" + "=" * 55)
    print("  摄像头实时车牌识别")
    print("=" * 55)
    print("  Q / ESC   →  退出")
    print("  S         →  截图保存")
    print("  空格 / P  →  暂停 / 继续")
    print(f"  截图目录: {output_dir}")
    print("=" * 55 + "\n")

    # ================================================================
    #  主循环
    # ================================================================
    while True:
        # ---- 暂停状态 ----
        if paused:
            key = cv2.waitKey(100) & 0xFF
            if key == ord('q') or key == 27:
                break
            elif key == ord('p') or key == 32:
                paused = False
                print("[继续]")
            continue

        # ---- 读取帧 ----
        ret, frame = cap.read()
        if not ret:
            print("[WARNING] 读取帧失败，尝试重连...")
            cap.release()
            time.sleep(0.5)
            cap = cv2.VideoCapture(camera_id)
            continue

        frame_count += 1

        # ---- YOLO 检测（跳帧） ----
        if frame_count % DETECT_EVERY_N == 0:
            last_boxes, last_texts, last_confs, last_methods = process_frame(
                frame, yolo_model, ocr_model, device, cache
            )
            update_cache(cache)

        # ---- 绘制检测结果 ----
        if last_boxes:
            display_frame = draw_results(
                frame, last_boxes, last_texts, last_confs, last_methods
            )
        else:
            display_frame = frame

        # ---- 状态叠加 ----
        draw_status_overlay(
            display_frame,
            fps=fps_counter.fps,
            frame_count=frame_count,
            plate_count=len(last_boxes),
            flash=flash_timer
        )
        fps_counter.tick()
        if flash_timer > 0:
            flash_timer -= 1

        # ---- 显示 ----
        cv2.imshow("Camera - License Plate Recognition", display_frame)

        # ---- 键盘控制 ----
        key = cv2.waitKey(1) & 0xFF

        if key == ord('q') or key == 27:          # Q / ESC — 退出
            break
        elif key == ord('s'):                      # S — 截图
            timestamp = time.strftime("%Y%m%d_%H%M%S")
            if last_boxes:
                save_frame = draw_results(
                    frame, last_boxes, last_texts, last_confs, last_methods
                )
            else:
                save_frame = frame
            draw_status_overlay(save_frame, fps_counter.fps, frame_count, len(last_boxes), 0)
            save_path = os.path.join(output_dir, f"capture_{timestamp}.jpg")
            cv2.imencode('.jpg', save_frame)[1].tofile(save_path)
            flash_timer = 15   # 触发闪光效果
            print(f"截图已保存: {save_path}")
        elif key == ord('p') or key == 32:         # P / 空格 — 暂停
            paused = True
            print("[暂停]")

    # ---- 清理 ----
    cap.release()
    cv2.destroyAllWindows()
    print("\n程序结束")


if __name__ == "__main__":
    main()
