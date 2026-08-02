# -*- coding: utf-8 -*-
"""车牌检测+识别一站式训练。命令行运行: python train_all.py"""
import os, sys, subprocess

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
os.chdir(SCRIPT_DIR)

# [1/3] YOLO
print("[1/3] YOLO 检测训练...")
subprocess.run([
    "yolo", "detect", "train",
    "data=D:/yolo_small/data.yaml",
    "model=yolov8n.pt", "epochs=50", "imgsz=640",
    "batch=8", "name=plate_blue_green_v3",
    "workers=0", "device=cuda", "patience=10", "exist_ok=True",
], check=True)
print("YOLO 完成!")

# [2/3] OCR 提取
print("[2/3] OCR 车牌提取...")
subprocess.run([sys.executable, "ocr_extract_all.py"], check=True)
print("OCR 完成!")

# [3/3] CRNN
print("[3/3] CRNN 训练...")
subprocess.run([
    sys.executable, "ocr_train_v2.py",
    "--data_dir", "D:/ocr_combined",
    "--epochs", "30", "--batch_size", "32",
    "--output", "plate_ocr_v2_best.pth",
], check=True)
print("CRNN 完成!")

print("\n全部完成!")
