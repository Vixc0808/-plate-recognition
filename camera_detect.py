# -*- coding: utf-8 -*-
"""
实时摄像头车牌识别
==================
用法:
  python camera_detect.py            # 默认摄像头
  python camera_detect.py --cam 1    # 指定摄像头编号
  python camera_detect.py --detect-every 3  # 每3帧检测一次

按键:
  q / ESC  → 退出
  s       → 截图保存
"""

import os
import sys
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'

import torch
import cv2
import numpy as np
import time
from collections import deque
from PIL import Image, ImageDraw, ImageFont

# 导入 pipeline 组件
from plate_recognition_pipeline import (
    load_yolo_model, load_ocr_model,
    crop_plate_roi, preprocess_for_corners, find_plate_contour,
    perspective_correct, preprocess_plate, decode_predictions,
)
from ocr_train import PlateCRNN, IDX2CHAR, NUM_CLASSES, IMG_W, IMG_H

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
YOLO_PATH = os.path.join(SCRIPT_DIR, "runs", "detect", "plate_blue_green_v3", "weights", "best.pt")
OCR_PATH = os.path.join(SCRIPT_DIR, "plate_ocr_v2_best.pth")
OUTPUT_DIR = os.path.join(SCRIPT_DIR, "camera_captures")


@torch.no_grad()
def ocr_recognize(model, plate_tensor, device):
    plate_tensor = plate_tensor.to(device)
    output = model(plate_tensor)
    texts = decode_predictions(output, IDX2CHAR)
    return texts[0] if texts else "?"


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--cam", type=int, default=0, help="摄像头编号")
    parser.add_argument("--detect-every", type=int, default=3, help="每N帧检测一次")
    parser.add_argument("--conf", type=float, default=0.3, help="YOLO置信度阈值")
    args = parser.parse_args()

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"设备: {device}")

    # 加载模型
    print("加载模型...")
    yolo = load_yolo_model(YOLO_PATH)
    ocr = load_ocr_model(OCR_PATH, device)
    print("模型就绪！\n")

    # 打开摄像头
    cap = cv2.VideoCapture(args.cam + cv2.CAP_DSHOW)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    if not cap.isOpened():
        print(f"[ERROR] 无法打开摄像头 (id={args.cam})")
        sys.exit(1)

    print("摄像头已打开！")
    print("  按 q 或 ESC 退出")
    print("  按 s 截图保存")
    print("-" * 50)

    # 状态
    last_result = {"text": "", "box": None, "conf": 0, "method": ""}
    result_ttl = 0
    frame_count = 0
    fps_history = deque(maxlen=30)

    while True:
        t0 = time.time()
        ret, frame = cap.read()
        if not ret:
            break

        frame_count += 1
        h, w = frame.shape[:2]

        # ---- 定期运行 YOLO 检测 ----
        if frame_count % args.detect_every == 0:
            results = yolo(frame, conf=args.conf, verbose=False)
            boxes = results[0].boxes

            if boxes is not None and len(boxes) > 0:
                best_idx = boxes.conf.argmax().item()
                box = boxes.xyxy[best_idx]
                conf_val = float(boxes.conf[best_idx])

                roi, coords = crop_plate_roi(frame, box, padding=10)
                rh, rw = roi.shape[:2]

                if rw >= 20 and rh >= 20:
                    plate_text = "?"
                    method = "resize"

                    try:
                        edges = preprocess_for_corners(roi)
                        corners = find_plate_contour(edges, rw * rh)
                        if corners is not None:
                            corrected = perspective_correct(roi, corners)
                            method = "perspective"
                        else:
                            corrected = cv2.resize(roi, (IMG_W, IMG_H))
                    except Exception:
                        corrected = cv2.resize(roi, (IMG_W, IMG_H))

                    tensor = preprocess_plate(corrected)
                    plate_text = ocr_recognize(ocr, tensor, device)

                    last_result = {
                        "text": plate_text,
                        "box": [int(v) for v in coords],
                        "conf": conf_val,
                        "method": method
                    }
                    result_ttl = args.detect_every * 5

        # ---- 绘制结果 ----
        result_ttl -= 1

        if result_ttl > 0 and last_result["box"] is not None:
            b = last_result["box"]
            text = last_result["text"]
            conf = last_result["conf"]

            # 用 PIL 画中文标签
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            pil_img = Image.fromarray(frame_rgb)
            draw = ImageDraw.Draw(pil_img)

            # 找中文字体
            font = None
            for fp in ["C:/Windows/Fonts/simhei.ttf", "C:/Windows/Fonts/msyh.ttc"]:
                if os.path.exists(fp):
                    font = ImageFont.truetype(fp, 28)
                    break
            if font is None:
                font = ImageFont.load_default()

            label = f"{text} ({conf:.0%})"
            bb = draw.textbbox((0, 0), label, font=font)
            tw, th = bb[2] - bb[0], bb[3] - bb[1]

            # 绿框 + 绿底白字标签
            draw.rectangle([b[0], b[1], b[2], b[3]], outline=(0, 255, 0), width=3)

            ly = max(0, b[1] - th - 8)
            draw.rectangle([b[0], ly, b[0] + tw + 12, ly + th + 6], fill=(0, 180, 0))
            draw.text((b[0] + 6, ly + 2), label, font=font, fill=(255, 255, 255))

            frame = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)

        # FPS
        dt = time.time() - t0
        fps_history.append(1.0 / dt if dt > 0 else 0)
        avg_fps = sum(fps_history) / len(fps_history)
        cv2.putText(frame, f"FPS: {avg_fps:.0f}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

        cv2.imshow("Plate Recognition - Camera", frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q') or key == 27:
            break
        elif key == ord('s'):
            ts = time.strftime("%Y%m%d_%H%M%S")
            path = os.path.join(OUTPUT_DIR, f"capture_{ts}.jpg")
            cv2.imencode('.jpg', frame)[1].tofile(path)
            print(f"  截图已保存: {path}")

    cap.release()
    cv2.destroyAllWindows()
    print("摄像头已关闭。")


if __name__ == "__main__":
    main()
