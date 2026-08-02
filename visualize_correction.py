# -*- coding: utf-8 -*-
"""
视觉化展示车牌矫正全流程（每一步都输出图片）
用法: python visualize_correction.py <图片路径>
"""
import os, sys
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'

import torch, cv2, numpy as np
from PIL import Image, ImageDraw, ImageFont

# ── 导入 pipeline 中的函数 ──
from plate_recognition_pipeline import (
    imread_zh, crop_plate_roi, preprocess_for_corners,
    find_plate_contour, order_corners, perspective_correct,
    extract_corners_from_ccpd_filename, preprocess_plate,
    load_yolo_model, load_ocr_model, decode_predictions,
    IMG_W, IMG_H, IDX2CHAR, NUM_CLASSES
)

OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "correction_steps")
os.makedirs(OUT_DIR, exist_ok=True)

def get_font(size=18):
    for fp in ["C:/Windows/Fonts/simhei.ttf", "C:/Windows/Fonts/msyh.ttc"]:
        if os.path.exists(fp):
            return ImageFont.truetype(fp, size)
    return ImageFont.load_default()

def save_step(img, filename, title=None):
    """保存中间步骤图，可加中文标题"""
    if img is None:
        return
    if len(img.shape) == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    if title:
        h, w = img.shape[:2]
        pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        draw = ImageDraw.Draw(pil)
        font = get_font(max(14, min(22, h // 8)))
        tw, th = draw.textbbox((0, 0), title, font=font)[2:]
        overlay = Image.new('RGBA', pil.size, (0,0,0,0))
        od = ImageDraw.Draw(overlay)
        od.rectangle([0, 0, tw + 20, th + 12], fill=(0, 0, 0, 180))
        pil = Image.alpha_composite(pil.convert('RGBA'), overlay).convert('RGB')
        draw = ImageDraw.Draw(pil)
        draw.text((10, 6), title, font=font, fill=(0, 255, 136))
        img = cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)
    cv2.imencode('.jpg', img)[1].tofile(os.path.join(OUT_DIR, filename))
    print(f"  保存: {filename}")

# ── 主流程 ──
if len(sys.argv) < 2:
    print("用法: python visualize_correction.py <图片路径>")
    sys.exit(1)

img_path = sys.argv[1]
print(f"图片: {img_path}\n")

# 清理旧图
for f in os.listdir(OUT_DIR):
    os.remove(os.path.join(OUT_DIR, f))

# Step 1: 原图
img = imread_zh(img_path)
h, w = img.shape[:2]
save_step(img, "01_原图.jpg", f"Step 1: 原图 ({w}x{h})")

# Step 2: YOLO 检测
print("[检测] YOLO 推理...")
device = torch.device("cpu")
yolo = load_yolo_model(os.path.join(os.path.dirname(__file__),
    "runs/detect/train-3/weights/best.pt"))
results = yolo(img, conf=0.2, verbose=False)
boxes = results[0].boxes

annotated = img.copy()
for box, conf in zip(boxes.xyxy, boxes.conf):
    x1, y1, x2, y2 = [int(v) for v in box]
    cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 255, 0), 2)
    cv2.putText(annotated, f"Plate {float(conf):.0%}", (x1, y1 - 8),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
save_step(annotated, "02_YOLO检测.jpg", "Step 2: YOLO检测 -> 找到车牌")

# Step 3: 裁剪 ROI
box = boxes.xyxy[0]
roi, coords = crop_plate_roi(img, box, padding=5)
save_step(roi, "03_裁剪ROI.jpg", f"Step 3: 裁剪ROI ({roi.shape[1]}x{roi.shape[0]})")

# Step 4: 边缘检测
edges = preprocess_for_corners(roi)
save_step(edges, "04_边缘检测.jpg", "Step 4: Canny边缘检测 -> 找车牌边框")

# Step 5: 轮廓 + 角点
contour_img = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
contour_img = cv2.merge([contour_img]*3)
contours, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
cv2.drawContours(contour_img, contours, -1, (0, 0, 255), 1)

corners = find_plate_contour(edges, roi.shape[0] * roi.shape[1])
if corners is not None:
    for pt in corners:
        cv2.circle(contour_img, tuple(pt.astype(int)), 5, (0, 255, 0), -1)
    for i in range(4):
        p1 = tuple(corners[i].astype(int))
        p2 = tuple(corners[(i+1) % 4].astype(int))
        cv2.line(contour_img, p1, p2, (0, 255, 255), 2)
    save_step(contour_img, "05_角点检测.jpg", "Step 5: 找到四边形角点 OK")
else:
    save_step(contour_img, "05_角点检测.jpg", "Step 5: 未找到四边形角点")

# Step 6: 透视矫正（三种策略）
print("[矫正] 运行三种策略...")

corrected = None
strategy = ""

# 6a: 轮廓角点
if corners is not None:
    try:
        corrected = perspective_correct(roi, corners)
        strategy = "策略1: 轮廓角点透视变换"
        save_step(corrected, "06a_透视变换_轮廓.jpg", f"Step 6a: {strategy}")
    except Exception:
        pass

# 6b: CCPD 角点
if corrected is None:
    ccpd_corners = extract_corners_from_ccpd_filename(img_path)
    if ccpd_corners is not None:
        try:
            corrected = perspective_correct(img, ccpd_corners)
            strategy = "策略2: CCPD文件名角点透视变换"
            save_step(corrected, "06b_透视变换_CCPD.jpg", f"Step 6b: {strategy}")
        except Exception:
            pass

# 6c: resize fallback
if corrected is None:
    corrected = cv2.resize(roi, (IMG_W, IMG_H))
    strategy = "策略3: resize缩放 (兜底)"
    save_step(corrected, "06c_缩放兜底.jpg", f"Step 6c: {strategy}")

# Step 7: OCR
print("[识别] OCR 推理...")
ocr_model = load_ocr_model(os.path.join(os.path.dirname(__file__), "plate_ocr_best.pth"), device)
tensor = preprocess_plate(corrected).to(device)
output = ocr_model(tensor)
texts = decode_predictions(output, IDX2CHAR)
plate_text = texts[0] if texts else "识别失败"

ocr_img = corrected.copy()
if len(ocr_img.shape) == 2:
    ocr_img = cv2.cvtColor(ocr_img, cv2.COLOR_GRAY2BGR)
h_c, w_c = ocr_img.shape[:2]
pil = Image.fromarray(cv2.cvtColor(ocr_img, cv2.COLOR_BGR2RGB))
draw = ImageDraw.Draw(pil)
font2 = get_font(max(20, min(36, h_c // 3)))
tw, th = draw.textbbox((0, 0), plate_text, font=font2)[2:]
tx = (w_c - tw) // 2
ty = h_c - th - 16
overlay = Image.new('RGBA', pil.size, (0,0,0,0))
od = ImageDraw.Draw(overlay)
od.rectangle([tx - 12, ty - 6, tx + tw + 12, ty + th + 6], fill=(0, 0, 0, 190))
pil = Image.alpha_composite(pil.convert('RGBA'), overlay).convert('RGB')
draw = ImageDraw.Draw(pil)
draw.text((tx, ty), plate_text, font=font2, fill=(0, 255, 136))
ocr_output = cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)
save_step(ocr_output, "07_OCR识别.jpg", f"Step 7: CRNN识别 -> {plate_text}")

# 总结
print(f"\n{'='*50}")
print(f"  矫正策略: {strategy}")
print(f"  识别结果: {plate_text}")
print(f"  步骤图保存到: {OUT_DIR}")
print(f"{'='*50}")
