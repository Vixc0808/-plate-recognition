# -*- coding: utf-8 -*-
"""
YOLOv8 车牌检测 — 逐步拆解演示
=================================
每一步打印出来，展示从输入图片到输出检测框的完整流程。
"""

import cv2
import numpy as np
import torch
import os

# ============================================================
# Step 0: 准备
# ============================================================
MODEL_PATH = "runs/detect/train/weights/best.pt"
IMG_PATH   = "images/test/0014128352490421455-90_90-212&467_271&489-271&489_212&489_212&467_271&467-0_0_3_30_30_25_31_32-79-4.jpg"

def imread_zh(path):
    with open(path, "rb") as f:
        return cv2.imdecode(np.frombuffer(f.read(), dtype=np.uint8), cv2.IMREAD_COLOR)

print("=" * 60)
print("  YOLOv8 车牌检测 — 逐步拆解")
print("=" * 60)

# ============================================================
# Step 1: 加载模型
# ============================================================
print("\n" + "=" * 60)
print("[Step 1] 加载模型")
print("=" * 60)

model_data = torch.load(MODEL_PATH, map_location='cpu', weights_only=False)
print(f"  模型类型: {type(model_data).__name__}")
if isinstance(model_data, dict):
    print(f"  键: {list(model_data.keys())}")
    print(f"  训练 epoch: {model_data.get('epoch', 'N/A')}")
    print(f"  训练日期:   {model_data.get('date', 'N/A')}")

# 用 ultralytics 加载（方便用内置预处理/后处理）
print("\n  正在加载 ultralytics 模型...")
from ultralytics import YOLO
model = YOLO(MODEL_PATH, task='detect')
model.model.eval()

# 打印模型架构概览
total_params = sum(p.numel() for p in model.model.parameters())
trainable   = sum(p.numel() for p in model.model.parameters() if p.requires_grad)
print(f"  总参数:     {total_params:,}")
print(f"  可训练参数: {trainable:,}")
print(f"  输入尺寸:   640x640")
print(f"  检测头数:   3 (P3/8, P4/16, P5/32)")

# ============================================================
# Step 2: 读图 + 显示原始信息
# ============================================================
print("\n" + "=" * 60)
print("[Step 2] 读取原始图片")
print("=" * 60)

img_bgr = imread_zh(IMG_PATH)
h_orig, w_orig = img_bgr.shape[:2]
print(f"  文件:    {os.path.basename(IMG_PATH)}")
print(f"  原始尺寸: {w_orig} x {h_orig}")
print(f"  通道数:   {img_bgr.shape[2]} (BGR)")
print(f"  数据类型: {img_bgr.dtype}")
print(f"  像素范围: [{img_bgr.min()}, {img_bgr.max()}]")

# 保存原图（后续对比用）
img_orig = img_bgr.copy()

# ============================================================
# Step 3: 预处理
# ============================================================
print("\n" + "=" * 60)
print("[Step 3] 预处理 (Preprocessing)")
print("=" * 60)

# 3.1 Letterbox resize
print("\n  3.1 Letterbox Resize (保持比例缩放到 640x640):")
print(f"      原始: {w_orig}x{h_orig}")

# 计算缩放比例和填充
ratio = min(640 / w_orig, 640 / h_orig)
new_w, new_h = int(w_orig * ratio), int(h_orig * ratio)
print(f"      缩放比: {ratio:.4f}")
print(f"      缩放后: {new_w}x{new_h}")

dw, dh = 640 - new_w, 640 - new_h
dw //= 2
dh //= 2
print(f"      填充:   上{dh} 下{dh} 左{dw} 右{dw}")

img_resized = cv2.resize(img_bgr, (new_w, new_h))
img_letterbox = np.full((640, 640, 3), 114, dtype=np.uint8)  # 灰色填充
img_letterbox[dh:dh+new_h, dw:dw+new_w] = img_resized

# 3.2 BGR -> RGB
print("\n  3.2 BGR -> RGB")
img_rgb = cv2.cvtColor(img_letterbox, cv2.COLOR_BGR2RGB)
print(f"      格式: BGR → RGB")

# 3.3 Normalize [0,255] -> [0,1]
print("\n  3.3 归一化 [0,255] -> [0,1]")
img_norm = img_rgb.astype(np.float32) / 255.0
print(f"      范围: [{img_norm.min():.2f}, {img_norm.max():.2f}]")

# 3.4 HWC -> CHW + batch
print("\n  3.4 HWC → BCHW (加 batch 维度)")
img_tensor = torch.from_numpy(img_norm).permute(2, 0, 1).unsqueeze(0)
print(f"      形状: {img_tensor.shape} (B={img_tensor.shape[0]}, C={img_tensor.shape[1]}, H={img_tensor.shape[2]}, W={img_tensor.shape[3]})")

# ============================================================
# Step 4: 前向推理
# ============================================================
print("\n" + "=" * 60)
print("[Step 4] 神经网络前向推理 (Forward Pass)")
print("=" * 60)

with torch.no_grad():
    output = model.model(img_tensor)

    # output 可能是 tuple (训练模式) 或单个 tensor (推理模式)
    if isinstance(output, (list, tuple)):
        print(f"  输出类型: tuple, 长度={len(output)}")
        preds = output[0]  # 推理输出
    else:
        print(f"  输出类型: tensor")
        preds = output

print(f"  原始输出形状: {preds.shape}")
print(f"    维度含义: (batch={preds.shape[0]}, 4+1+N_classes={preds.shape[1]}, 预测框数={preds.shape[2]})")
print(f"    共 {preds.shape[2]:,} 个候选预测框")
print(f"    每个框包含: x_center, y_center, width, height + 置信度 + 类别分数")

# 展示几个原始预测值
sample_preds = preds[0, :, :5].numpy()  # [5, 5]
print(f"\n  前 5 个候选框的原始值:")
print(f"    {'x':>8} {'y':>8} {'w':>8} {'h':>8} {'conf':>8} {'cls':>8}")
for i in range(5):
    print(f"    {sample_preds[0,i]:8.4f} {sample_preds[1,i]:8.4f} {sample_preds[2,i]:8.4f} {sample_preds[3,i]:8.4f} {sample_preds[4,i]:8.4f}")

# ============================================================
# Step 5: 后处理 (NMS)
# ============================================================
print("\n" + "=" * 60)
print("[Step 5] 后处理 (Post-processing / NMS)")
print("=" * 60)

# 使用 ultralytics 内置的后处理来展示
results = model(img_bgr, verbose=False)
result = results[0]

if result.boxes is not None:
    boxes = result.boxes
    print(f"  NMS 后保留框数: {len(boxes)}")

    for i, box in enumerate(boxes):
        conf = float(box.conf[0])
        cls_id = int(box.cls[0])
        xyxy = box.xyxy[0].tolist()

        # 将 letterbox 坐标映射回原始图片坐标
        x1 = (xyxy[0] - dw) / ratio
        y1 = (xyxy[1] - dh) / ratio
        x2 = (xyxy[2] - dw) / ratio
        y2 = (xyxy[3] - dh) / ratio

        plate_w = x2 - x1
        plate_h = y2 - y1

        print(f"\n  检测框 [{i+1}]:")
        print(f"    类别:     carPlate (class_id={cls_id})")
        print(f"    置信度:   {conf:.4f} ({conf:.1%})")
        print(f"    letterbox坐标: ({xyxy[0]:.0f}, {xyxy[1]:.0f}, {xyxy[2]:.0f}, {xyxy[3]:.0f})")
        print(f"    原图坐标:     ({x1:.0f}, {y1:.0f}, {x2:.0f}, {y2:.0f})")
        print(f"    车牌尺寸:     {plate_w:.0f} x {plate_h:.0f} 像素")

    # NMS 原理简述
    print(f"\n  NMS 过程:")
    print(f"    1. 按置信度排序所有候选框")
    print(f"    2. 取最高分框，移除与其 IoU > 0.7 的框")
    print(f"    3. 重复步骤2直到没有框剩余")
    print(f"    4. 过滤置信度 < 0.5 的框")
else:
    print("  未检测到车牌！")

# ============================================================
# Step 6: 结果可视化
# ============================================================
print("\n" + "=" * 60)
print("[Step 6] 结果可视化")
print("=" * 60)

annotated = result.plot()

# 在原图上画检测框的详细信息
if result.boxes is not None:
    box = result.boxes[0]
    xyxy = box.xyxy[0].tolist()
    conf = float(box.conf[0])

    # 用绿色画框
    pt1 = (int(xyxy[0]), int(xyxy[1]))
    pt2 = (int(xyxy[2]), int(xyxy[3]))
    cv2.rectangle(annotated, pt1, pt2, (0, 255, 0), 2)

    # 标签
    label = f"carPlate {conf:.2f}"
    cv2.putText(annotated, label, (pt1[0], pt1[1]-10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

cv2.imencode('.jpg', annotated)[1].tofile("detect_process_result.jpg")

print(f"  已保存: detect_process_result.jpg")
print(f"  标注颜色: 绿色 = carPlate")
print(f"  标注内容: 类别名 + 置信度")
print(f"  矩形框:   左上角→右下角坐标")

# ============================================================
# 总结
# ============================================================
print("\n" + "=" * 60)
print("  完整流程总结")
print("=" * 60)
print("""
  输入图片 (任意尺寸)
       │
       ▼
  [1] Letterbox Resize → 640×640 (保持比例+灰边填充)
       │
       ▼
  [2] BGR → RGB 色彩转换
       │
       ▼
  [3] 归一化 [0,255] → [0,1]
       │
       ▼
  [4] HWC → BCHW (加batch维度)
       │
       ▼
  [5] CNN 前向推理 (130层, 3M参数, 8.2 GFLOPs)
     ├── Backbone: 提取特征 (CSPDarknet)
     ├── Neck:     FPN+PAN 多尺度融合 (P3, P4, P5)
     └── Head:     预测 80×80 + 40×40 + 20×20 三个网格
                   每个单元格预测: x,y,w,h + conf + class
       │
       ▼
  [6] 后处理 NMS (去重)
     ├── 过滤 conf < 0.5 的低置信度框
     └── 合并 IoU > 0.7 的重叠框
       │
       ▼
  [7] 坐标映射回原图 → 画框 → 输出结果
""")

print("=" * 60)
print("  演示完成！查看 detect_process_result.jpg 看效果")
print("=" * 60)
