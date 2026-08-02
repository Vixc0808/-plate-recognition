# -*- coding: utf-8 -*-
"""
从 CCPDD 文件名批量生成 YOLO 检测标签
CCPD 格式: ...-x1&y1_x2&y2-... → YOLO: class cx cy w h
图片尺寸: 720×1160 (CCPD 标准)
"""
import os

BASE = os.path.dirname(os.path.abspath(__file__))
IMG_W, IMG_H = 720, 1160

for split in ["train", "val", "test"]:
    img_dir = os.path.join(BASE, "images", split)
    label_dir = os.path.join(BASE, "labels", split)
    os.makedirs(label_dir, exist_ok=True)

    count = 0
    for fname in os.listdir(img_dir):
        if not fname.lower().endswith(".jpg"):
            continue

        stem = fname.replace(".jpg", "")
        parts = stem.split("-")

        try:
            # parts[2] = "x1&y1_x2&y2"
            bbox_str = parts[2]
            tl_br = bbox_str.split("_")
            x1, y1 = map(int, tl_br[0].split("&"))
            x2, y2 = map(int, tl_br[1].split("&"))

            # 转 YOLO 归一化格式
            cx = (x1 + x2) / 2.0 / IMG_W
            cy = (y1 + y2) / 2.0 / IMG_H
            w = (x2 - x1) / IMG_W
            h = (y2 - y1) / IMG_H

            label_path = os.path.join(label_dir, f"{stem}.txt")
            with open(label_path, "w") as f:
                f.write(f"0 {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}\n")
            count += 1
        except Exception as e:
            print(f"  [跳过] {fname}: {e}")

    print(f"{split}: {count} labels 生成完成")

print("✅ 全部 YOLO 标签生成完毕")
