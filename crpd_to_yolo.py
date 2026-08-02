# -*- coding: utf-8 -*-
"""
CRPD 标注 → YOLO 格式转换
==========================
将 CRPD 数据集的四边形角点标注转换为 YOLOv8 检测格式。

CRPD 标注格式（每行一个车牌）:
  x1,y1,x2,y2,x3,y3,x4,y4,type,content
  - 前 8 个数字: 四边形角点坐标 (顺时针)
  - type: 0=蓝牌, 1=黄牌单行, 2=黄牌双行, 3=白牌
  - content: 车牌号文本 (如 "皖A12345")

YOLO 输出格式（每图一个 .txt）:
  class_id cx cy w h
  (归一化坐标，class_id=0 统一为车牌)

用法:
  python crpd_to_yolo.py --data_dir D:/CRPD/CRPD-single --output_dir D:/CRPD/yolo_format
"""

import os
import sys
import argparse
import cv2
import numpy as np


def parse_crpd_line(line):
    """
    解析 CRPD 标注行。
    返回: (corners, plate_type, plate_text) 或 None
    """
    parts = line.strip().split(",")
    if len(parts) < 10:
        return None

    try:
        corners = [float(p) for p in parts[:8]]
        plate_type = int(parts[8])
        plate_text = parts[9].strip()
        return (corners, plate_type, plate_text)
    except (ValueError, IndexError):
        return None


def corners_to_yolo_bbox(corners, img_w, img_h):
    """
    将四边形角点转为 YOLO 格式的归一化边界框。
    取四个角点的 min/max 作为轴对齐边界框。
    """
    xs = [corners[i] for i in range(0, 8, 2)]
    ys = [corners[i] for i in range(1, 8, 2)]

    x_min, x_max = min(xs), max(xs)
    y_min, y_max = min(ys), max(ys)

    cx = ((x_min + x_max) / 2) / img_w
    cy = ((y_min + y_max) / 2) / img_h
    w = (x_max - x_min) / img_w
    h = (y_max - y_min) / img_h

    return cx, cy, w, h


def convert_split(img_dir, label_dir, out_label_dir, split_name):
    """
    转换一个数据子集（train/val/test）。
    """
    os.makedirs(out_label_dir, exist_ok=True)

    # 支持两种目录结构:
    #   1. images/ 和 labels/ 分开
    #   2. 图片和标注在同目录
    if os.path.isdir(label_dir):
        label_files = [f for f in os.listdir(label_dir) if f.endswith(".txt")]
    else:
        label_files = []

    total = 0
    skipped = 0
    skipped_no_img = 0

    # 收集所有 .jpg/.png 图片
    img_extensions = [".jpg", ".jpeg", ".png", ".JPG", ".JPEG", ".PNG"]
    all_images = {}
    for f in os.listdir(img_dir):
        name, ext = os.path.splitext(f)
        if ext in img_extensions:
            all_images[name] = f

    for label_file in sorted(label_files):
        name = os.path.splitext(label_file)[0]

        # 找对应图片
        img_filename = all_images.get(name)
        if img_filename is None:
            skipped_no_img += 1
            continue

        img_path = os.path.join(img_dir, img_filename)
        label_path = os.path.join(label_dir, label_file)

        # 获取图片尺寸
        img = cv2.imread(img_path)
        if img is None:
            skipped += 1
            continue
        img_h, img_w = img.shape[:2]

        # 读取标注
        with open(label_path, "r", encoding="utf-8") as f:
            lines = f.readlines()

        yolo_lines = []
        for line in lines:
            parsed = parse_crpd_line(line)
            if parsed is None:
                continue

            corners, plate_type, plate_text = parsed
            cx, cy, w, h = corners_to_yolo_bbox(corners, img_w, img_h)

            # 统一 class_id=0 (车牌)，如需区分类型可改为 plate_type
            class_id = 0
            yolo_lines.append(f"{class_id} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}")
            total += 1

        if yolo_lines:
            out_path = os.path.join(out_label_dir, f"{name}.txt")
            with open(out_path, "w", encoding="utf-8") as f:
                f.write("\n".join(yolo_lines))

    print(f"  [{split_name}] 生成 {total} 个 YOLO 标注"
          f" | 无对应图片: {skipped_no_img} | 图片读取失败: {skipped}")

    return total


def main():
    parser = argparse.ArgumentParser(description="CRPD → YOLO 格式转换")
    parser.add_argument("--data_dir", required=True,
                        help="CRPD 数据根目录 (包含 images/ 和 labels/ 子目录)")
    parser.add_argument("--output_dir", required=True,
                        help="YOLO 格式输出目录")
    parser.add_argument("--splits", nargs="+", default=["train", "val"],
                        help="要转换的子集名称 (默认: train val)")
    args = parser.parse_args()

    print("=" * 50)
    print("CRPD → YOLO 格式转换")
    print("=" * 50)
    print(f"数据目录: {args.data_dir}")
    print(f"输出目录: {args.output_dir}")

    total_all = 0
    for split in args.splits:
        img_dir = os.path.join(args.data_dir, "images", split)
        label_dir = os.path.join(args.data_dir, "labels", split)

        if not os.path.isdir(img_dir):
            print(f"\n[跳过] {split}: 目录不存在 ({img_dir})")
            continue

        out_label_dir = os.path.join(args.output_dir, "labels", split)
        out_img_dir = os.path.join(args.output_dir, "images", split)

        n = convert_split(img_dir, label_dir, out_label_dir, split)
        total_all += n

    print(f"\n[完成] 共转换 {total_all} 个标注")
    print(f"输出: {args.output_dir}")
    print(f"\n下一步:")
    print(f"  1. 创建 data_crpd.yaml 指向 {args.output_dir}")
    print(f"  2. 修改 train.py 中的 data 参数")
    print(f"  3. 运行: python train.py")


if __name__ == "__main__":
    main()
