# -*- coding: utf-8 -*-
"""
CRPD 车牌字符标签提取 + 透视矫正
================================
从 CRPD 标注文件中解析车牌号 + 四角点坐标，
透视矫正后输出标准化车牌图片 (220×70)，用于训练 CRNN 识别模型。

CRPD 标注格式（labels/*.txt，每行一个车牌）:
  x1,y1,x2,y2,x3,y3,x4,y4,type,content
  - 角点顺序: 左上→右上→右下→左下 (顺时针)
  - type: 0=蓝牌, 1=黄牌单行, 2=黄牌双行, 3=白牌
  - content: 车牌号 (如 "皖A12345" 或新能源 "皖AD12345")

输出目录结构:
  plate_data/
  ├── train/
  │   ├── train_00000_皖A12345.jpg
  │   ├── ...
  │   └── train_labels.json
  ├── val/
  └── test/

用法:
  python crpd_extract_plates.py --data_dir D:/CRPD/CRPD-single --output_dir D:/CRPD/plate_data
"""

import os
import sys
import json
import argparse
import cv2
import numpy as np


# ============================================================
# 字符映射（与 ocr_train.py 保持一致）
# ============================================================
provinces = [
    "皖","沪","津","渝","冀","晋","蒙","辽","吉","黑",
    "苏","浙","京","闽","赣","鲁","豫","鄂","湘","粤",
    "桂","琼","川","贵","云","藏","陕","甘","青","宁",
    "新","警","学","O"
]
alphabets = [
    'A','B','C','D','E','F','G','H','J','K',
    'L','M','N','P','Q','R','S','T','U','V',
    'W','X','Y','Z','O'
]
CHARS = provinces + alphabets + list("0123456789")
CHAR2IDX = {c: i + 1 for i, c in enumerate(CHARS)}
IDX2CHAR = {i + 1: c for i, c in enumerate(CHARS)}
IDX2CHAR[0] = '<blank>'
NUM_CLASSES = len(CHARS) + 1

PLATE_W, PLATE_H = 220, 70  # 输出标准尺寸


def imread_zh(path):
    """OpenCV 中文路径兼容读取"""
    try:
        with open(path, "rb") as f:
            data = np.frombuffer(f.read(), dtype=np.uint8)
        return cv2.imdecode(data, cv2.IMREAD_COLOR)
    except Exception:
        return None


# ============================================================
# CRPD 标注解析
# ============================================================
def parse_crpd_line(line):
    """
    解析 CRPD 标注行。
    返回: (corners_4x2, plate_type, plate_text) 或 None
    corners_4x2: [[x1,y1],[x2,y2],[x3,y3],[x4,y4]] (TL,TR,BR,BL)
    """
    parts = line.strip().split(",")
    if len(parts) < 10:
        return None

    try:
        corners = np.array([
            [float(parts[0]), float(parts[1])],   # TL
            [float(parts[2]), float(parts[3])],   # TR
            [float(parts[4]), float(parts[5])],   # BR
            [float(parts[6]), float(parts[7])],   # BL
        ], dtype=np.float32)
        plate_type = int(parts[8])
        plate_text = parts[9].strip()
        return (corners, plate_type, plate_text)
    except (ValueError, IndexError):
        return None


def is_valid_plate_text(text):
    """
    验证车牌号是否只包含合法字符。
    支持: 省份简称 + 字母 + 数字, 7位(蓝牌)或8位(新能源绿牌)
    """
    if not text or len(text) < 6 or len(text) > 8:
        return False
    for ch in text:
        if ch not in CHAR2IDX:
            return False
    return True


# ============================================================
# 透视矫正
# ============================================================
def perspective_correct(img, corners, plate_w=PLATE_W, plate_h=PLATE_H):
    """
    透视变换：将倾斜车牌矫正为正面标准视图。
    corners: [TL, TR, BR, BL] — OpenCV 标准顺序
    """
    dst = np.array([
        [0, 0],
        [plate_w - 1, 0],
        [plate_w - 1, plate_h - 1],
        [0, plate_h - 1]
    ], dtype=np.float32)

    M = cv2.getPerspectiveTransform(corners, dst)
    corrected = cv2.warpPerspective(img, M, (plate_w, plate_h))
    return corrected


# ============================================================
# 处理一个子集
# ============================================================
def process_split(img_dir, label_dir, out_dir, split_name):
    """
    处理一个数据子集（train/val/test），提取车牌图片和标签。
    """
    os.makedirs(out_dir, exist_ok=True)

    annotations = []
    total = 0
    success = 0
    skip_no_label = 0
    skip_invalid_text = 0
    skip_correct_fail = 0

    # 收集所有 .txt 标注文件
    label_files = [f for f in os.listdir(label_dir) if f.endswith(".txt")]

    # 构建图片名索引
    img_extensions = [".jpg", ".jpeg", ".png", ".JPG", ".JPEG", ".PNG"]
    all_images = set()
    for f in os.listdir(img_dir):
        _, ext = os.path.splitext(f)
        if ext in img_extensions:
            all_images.add(f)

    for label_file in sorted(label_files):
        label_path = os.path.join(label_dir, label_file)
        name = os.path.splitext(label_file)[0]

        # 找对应图片
        img_filename = None
        for f in all_images:
            if os.path.splitext(f)[0] == name:
                img_filename = f
                break

        if img_filename is None:
            skip_no_label += 1
            continue

        img_path = os.path.join(img_dir, img_filename)

        # 读取标注
        with open(label_path, "r", encoding="utf-8") as f:
            lines = f.readlines()

        if not lines:
            skip_no_label += 1
            continue

        # 读取图片
        img = imread_zh(img_path)
        if img is None:
            continue

        # 处理每个车牌（一张图可能有多个车牌）
        for line_idx, line in enumerate(lines):
            total += 1
            parsed = parse_crpd_line(line)
            if parsed is None:
                continue

            corners, plate_type, plate_text = parsed

            # 验证车牌号合法性
            if not is_valid_plate_text(plate_text):
                skip_invalid_text += 1
                continue

            # 透视矫正
            try:
                corrected = perspective_correct(img, corners)
            except Exception:
                skip_correct_fail += 1
                continue

            # 判断是否为新能源绿牌 (8位)
            is_green = len(plate_text) == 8
            suffix = "_green" if is_green else ""

            # 保存矫正后的车牌图片
            out_name = f"{split_name}_{success:05d}_{plate_text}{suffix}.jpg"
            out_path = os.path.join(out_dir, out_name)
            try:
                _, buf = cv2.imencode('.jpg', corrected)
                with open(out_path, 'wb') as f:
                    f.write(buf.tobytes())
            except Exception:
                skip_correct_fail += 1
                continue

            # 记录标注
            annotations.append({
                "image": out_name,
                "label": plate_text,
                "plate_type": plate_type,  # 0=蓝, 1=黄单, 2=黄双, 3=白
                "is_green": is_green,
            })

            success += 1
            if success % 1000 == 0:
                print(f"   >> 已处理 {success} 张...")

    print(f"  [{split_name}] "
          f"成功: {success} | 无效文本: {skip_invalid_text} | "
          f"矫正失败: {skip_correct_fail} | 无标注: {skip_no_label}")

    # 保存标注文件
    ann_path = os.path.join(out_dir, f"{split_name}_labels.json")
    with open(ann_path, "w", encoding="utf-8") as f:
        json.dump(annotations, f, ensure_ascii=False, indent=2)

    # 统计省份分布
    province_count = {}
    for ann in annotations:
        p = ann["label"][0] if ann["label"] else "?"
        province_count[p] = province_count.get(p, 0) + 1

    print(f"    省份分布: {len(province_count)} 个省")
    for p, c in sorted(province_count.items(), key=lambda x: -x[1])[:10]:
        bar = "█" * max(1, c * 30 // max(province_count.values()))
        print(f"      {p}: {c:5d}  {bar}")

    return annotations


def main():
    parser = argparse.ArgumentParser(description="CRPD → 车牌OCR训练数据提取")
    parser.add_argument("--data_dir", required=True,
                        help="CRPD 数据根目录 (包含 images/ 和 labels/ 子目录)")
    parser.add_argument("--output_dir", required=True,
                        help="输出目录")
    parser.add_argument("--splits", nargs="+", default=["train", "val"],
                        help="要处理的子集名称 (默认: train val)")
    args = parser.parse_args()

    print("=" * 60)
    print("CRPD 车牌字符识别 — 数据提取与矫正")
    print("=" * 60)
    print(f"字符集大小: {len(CHARS)} 类")
    print(f"输出目录: {args.output_dir}")
    print(f"输出尺寸: {PLATE_W}×{PLATE_H}")
    print()

    all_anns = {}
    for split in args.splits:
        img_dir = os.path.join(args.data_dir, "images", split)
        label_dir = os.path.join(args.data_dir, "labels", split)

        if not os.path.isdir(img_dir):
            print(f"[跳过] {split}: 目录不存在 ({img_dir})")
            continue
        if not os.path.isdir(label_dir):
            print(f"[跳过] {split}: labels 目录不存在 ({label_dir})")
            continue

        print(f"\n>>> 处理 {split} 集...")
        out_dir = os.path.join(args.output_dir, split)
        anns = process_split(img_dir, label_dir, out_dir, split)
        all_anns[split] = anns

    total_count = sum(len(v) for k, v in all_anns.items())
    print(f"\n[DONE] 共提取 {total_count} 张矫正车牌图片")
    print(f"输出目录: {args.output_dir}")

    # 保存字符映射表
    mapping_path = os.path.join(args.output_dir, "char_mapping.json")
    with open(mapping_path, "w", encoding="utf-8") as f:
        json.dump({"chars": CHARS, "num_classes": NUM_CLASSES}, f, ensure_ascii=False)
    print(f"字符映射: {mapping_path}")

    print(f"\n下一步:")
    print(f"  修改 ocr_train.py 中的 DATA_DIR 指向 {args.output_dir}")
    print(f"  运行: python ocr_train.py")


if __name__ == "__main__":
    main()
