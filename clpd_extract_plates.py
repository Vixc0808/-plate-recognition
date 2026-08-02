# -*- coding: utf-8 -*-
"""
CLPD → 车牌OCR训练数据提取 + 透视矫正
=======================================
CLPD: 1200 张图片，覆盖全国 31 省，含四角点坐标 + 车牌号标签。

标注格式 (CLPD.csv, GBK 编码):
  path, x1,y1, x2,y2, x3,y3, x4,y4, label
  角点顺序: 左上→右上→右下→左下

输出: 矫正后的 220×70 车牌图片 + clpd_labels.json
可直接与现有 CCPD 绿牌数据合并训练 CRNN。

用法:
  python clpd_extract_plates.py --clpd_dir D:/OneDrive/桌面/CLPD --output_dir D:/CLPD_plates
"""

import os
import sys
import json
import csv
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

PLATE_W, PLATE_H = 220, 70


def imread_zh(path):
    """OpenCV 中文路径兼容读取"""
    try:
        with open(path, "rb") as f:
            data = np.frombuffer(f.read(), dtype=np.uint8)
        return cv2.imdecode(data, cv2.IMREAD_COLOR)
    except Exception:
        return None


def is_valid_plate_text(text):
    """验证车牌号是否只含合法字符 (7位蓝牌 或 8位绿牌)"""
    if not text or len(text) < 6 or len(text) > 8:
        return False
    for ch in text:
        if ch not in CHAR2IDX:
            return False
    return True


def parse_clpd_row(row):
    """
    解析 CLPD CSV 行。
    返回: (img_path, corners_4x2, label) 或 None
    """
    try:
        path = row["path"].strip()
        corners = np.array([
            [float(row["x1"]), float(row["y1"])],  # TL
            [float(row["x2"]), float(row["y2"])],  # TR
            [float(row["x3"]), float(row["y3"])],  # BR
            [float(row["x4"]), float(row["y4"])],  # BL
        ], dtype=np.float32)
        label = row["label"].strip()
        return (path, corners, label)
    except (KeyError, ValueError):
        return None


def perspective_correct(img, corners, plate_w=PLATE_W, plate_h=PLATE_H):
    """透视变换矫正车牌"""
    dst = np.array([
        [0, 0],
        [plate_w - 1, 0],
        [plate_w - 1, plate_h - 1],
        [0, plate_h - 1]
    ], dtype=np.float32)

    M = cv2.getPerspectiveTransform(corners, dst)
    corrected = cv2.warpPerspective(img, M, (plate_w, plate_h))
    return corrected


def process_clpd(clpd_dir, output_dir):
    """
    处理 CLPD 数据集，提取矫正车牌图片。
    """
    os.makedirs(output_dir, exist_ok=True)

    csv_path = os.path.join(clpd_dir, "CLPD.csv")
    if not os.path.exists(csv_path):
        print(f"[ERROR] 找不到 CLPD.csv: {csv_path}")
        return

    annotations = []
    success = 0
    skip_invalid = 0
    skip_correct = 0
    skip_no_img = 0

    # GBK 编码读取 CSV
    with open(csv_path, "r", encoding="gbk") as f:
        reader = csv.DictReader(f)
        rows = list(reader)

    print(f"CSV 共 {len(rows)} 条记录")

    for idx, row in enumerate(rows):
        parsed = parse_clpd_row(row)
        if parsed is None:
            continue

        img_rel_path, corners, plate_text = parsed
        img_path = os.path.join(clpd_dir, img_rel_path)

        # 验证车牌号
        if not is_valid_plate_text(plate_text):
            skip_invalid += 1
            continue

        # 读取图片
        img = imread_zh(img_path)
        if img is None:
            skip_no_img += 1
            continue

        # 透视矫正
        try:
            corrected = perspective_correct(img, corners)
        except Exception:
            skip_correct += 1
            continue

        # 判断是否为新能源绿牌 (8位)
        is_green = len(plate_text) == 8
        suffix = "_green" if is_green else ""

        # 保存
        out_name = f"clpd_{success:04d}_{plate_text}{suffix}.jpg"
        out_path = os.path.join(output_dir, out_name)
        try:
            _, buf = cv2.imencode('.jpg', corrected)
            with open(out_path, 'wb') as f:
                f.write(buf.tobytes())
        except Exception:
            skip_correct += 1
            continue

        annotations.append({
            "image": out_name,
            "label": plate_text,
            "is_green": is_green,
            "source": "CLPD",
        })

        success += 1
        if success % 200 == 0:
            print(f"  >> 已处理 {success} 张...")

    # 统计省份分布
    province_count = {}
    for ann in annotations:
        p = ann["label"][0] if ann["label"] else "?"
        province_count[p] = province_count.get(p, 0) + 1

    print(f"\n[CLPD 处理结果]")
    print(f"  成功: {success} | 无效文本: {skip_invalid} | "
          f"矫正失败: {skip_correct} | 无图片: {skip_no_img}")
    print(f"  省份覆盖: {len(province_count)} 个省")
    for p, c in sorted(province_count.items(), key=lambda x: -x[1]):
        bar = "█" * max(1, c * 30 // max(province_count.values()))
        print(f"    {p}: {c:3d}  {bar}")

    # 保存标注文件
    ann_path = os.path.join(output_dir, "clpd_labels.json")
    with open(ann_path, "w", encoding="utf-8") as f:
        json.dump(annotations, f, ensure_ascii=False, indent=2)
    print(f"\n  标注文件: {ann_path}")

    return annotations


def main():
    parser = argparse.ArgumentParser(description="CLPD → 车牌OCR训练数据提取")
    parser.add_argument("--clpd_dir", required=True,
                        help="CLPD 目录 (包含 CLPD.csv 和 CLPD_1200/)")
    parser.add_argument("--output_dir", required=True,
                        help="输出目录")
    args = parser.parse_args()

    print("=" * 60)
    print("CLPD 车牌字符识别 — 数据提取与矫正")
    print("=" * 60)
    print(f"CLPD 目录: {args.clpd_dir}")
    print(f"输出目录: {args.output_dir}")

    process_clpd(args.clpd_dir, args.output_dir)

    print(f"\n下一步:")
    print(f"  将 {args.output_dir} 目录下的图片合并到 ocr_train.py 的训练目录")
    print(f"  将 clpd_labels.json 合并到 train_labels.json 中")


if __name__ == "__main__":
    main()
