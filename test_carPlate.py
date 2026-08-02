# -*- coding: utf-8 -*-
"""
YOLOv8 车牌检测 — 推理/测试脚本
================================
加载训练好的 best.pt 模型，对测试集图片批量检测，
输出带绿色检测框和置信度的标注图片。

使用方式：
  1. 先运行 train.py 完成训练，得到 best.pt
  2. 再运行本脚本进行批量推理
"""

from ultralytics import YOLO
import torch
import os

if __name__ == '__main__':
    print("=" * 50)
    print("YOLOv8 车牌检测 — 批量推理")
    print("=" * 50)

    # ============================================================
    # 1. 加载最优模型
    # ============================================================
    model_path = "runs/detect/train/weights/best.pt"

    if not os.path.exists(model_path):
        print(f"\n[错误] 模型文件不存在: {model_path}")
        print("请先运行 train.py 完成训练。")
        exit(1)

    print(f"\n[1/3] 加载模型: {model_path}")
    model = YOLO(model_path, task='detect')

    # ============================================================
    # 2. 对测试集批量推理
    # ============================================================
    print("\n[2/3] 对测试集批量推理...")
    print("      conf=0.5 (置信度阈值 50%)")
    print("      结果保存在 runs/detect/predict/")

    results = model.predict(
        source="images/test",   # 测试集目录
        save=True,              # 保存带框图片
        conf=0.5,               # 置信度阈值（低于此值不显示）
        iou=0.7,                # NMS 的 IoU 阈值
        device=0 if torch.cuda.is_available() else 'cpu',  # 自动选择 GPU/CPU
        workers=0,              # Windows 下设为 0
    )

    # ============================================================
    # 3. 输出统计
    # ============================================================
    print(f"\n[3/3] 推理完成！")
    print(f"   检测结果保存在: runs/detect/predict/")
    print(f"   {len(results)} 批图片已处理")

    # 简单统计（统计检测到的车牌数）
    total_detections = 0
    total_images = 0
    for r in results:
        total_images += 1
        if r.boxes is not None:
            total_detections += len(r.boxes)

    print(f"\n== 检测统计 ==")
    print(f"   测试图片总数: {total_images}")
    print(f"   检测到车牌数: {total_detections}")
    if total_images > 0:
        print(f"   平均每图检测: {total_detections/total_images:.2f} 个车牌")
