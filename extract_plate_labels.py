# -*- coding: utf-8 -*-
"""
CCPD2020 车牌字符标签提取 + 透视矫正
=====================================
从 CCPD 文件名解析车牌号，使用四角点透视变换矫正车牌，
输出标准化车牌图片和对应文本标签，用于训练字符识别模型。

CCPD 文件名编码：
  0_0_22_27_27_33_16
  | | |  |  |  |  |
  | | |  |  |  |  +-- ads[16] = 'S'  (第7位)
  | | |  |  |  +----- ads[33] = '9'  (第6位)
  | | |  |  +-------- ads[27] = '3'  (第5位)
  | | |  +----------- ads[27] = '3'  (第4位)
  | | +-------------- ads[22] = 'Y'  (第3位)
  | +---------------- alphabets[0] = 'A' (城市)
  +------------------ provinces[0] = '皖' (省份)
  → 车牌号: 皖AY339S
"""

import cv2
import numpy as np
import os
import sys
import json

# ============================================================
# CCPD 字符映射字典
# ============================================================
provinces = [
    "皖", "沪", "津", "渝", "冀", "晋", "蒙", "辽", "吉", "黑",
    "苏", "浙", "京", "闽", "赣", "鲁", "豫", "鄂", "湘", "粤",
    "桂", "琼", "川", "贵", "云", "藏", "陕", "甘", "青", "宁",
    "新", "警", "学", "O"
]

alphabets = [
    'A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'J', 'K',
    'L', 'M', 'N', 'P', 'Q', 'R', 'S', 'T', 'U', 'V',
    'W', 'X', 'Y', 'Z', 'O'
]

ads = [
    'A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'J', 'K',
    'L', 'M', 'N', 'P', 'Q', 'R', 'S', 'T', 'U', 'V',
    'W', 'X', 'Y', 'Z',
    '0', '1', '2', '3', '4', '5', '6', '7', '8', '9',
    'O'
]

# 字符索引从 1 开始，0 留给 CTC blank
CHARS = provinces + alphabets + list("0123456789")
CHAR2IDX = {c: i + 1 for i, c in enumerate(CHARS)}
IDX2CHAR = {i + 1: c for i, c in enumerate(CHARS)}
IDX2CHAR[0] = '<blank>'
NUM_CLASSES = len(CHARS) + 1  # index 0 = CTC blank, 1..N = 字符

def imread_zh(path):
    """OpenCV 中文路径兼容读取"""
    try:
        with open(path, "rb") as f:
            data = np.frombuffer(f.read(), dtype=np.uint8)
        return cv2.imdecode(data, cv2.IMREAD_COLOR)
    except Exception:
        return None


def parse_plate_text(filename):
    """
    从 CCPD 文件名解析车牌号。
    文件名格式: ...-四角坐标-字符编码-亮度-模糊度.jpg
    parts[3] = '271&489_...-0_0_3_30_30_25_31_32-79-4.jpg'
    segments[1] = '0_0_3_30_30_25_31_32' (字符编码)

    返回: (plate_text, char_indices)
    """
    try:
        parts = filename.split("-", 3)
        if len(parts) < 4:
            return None, None

        # 去掉 .jpg，以 '-' 分割
        last_part = parts[3].replace(".jpg", "")
        segments = last_part.split("-")
        # segments = [四角坐标, 字符编码, 亮度, 模糊度]

        if len(segments) < 2:
            return None, None

        char_part = segments[1]  # '0_0_3_30_30_25_31_32'
        indices = [int(x) for x in char_part.split("_")]

        # 支持 7 位（蓝牌）或 8 位（新能源绿牌）
        if len(indices) not in (7, 8):
            return None, None

        # 解码车牌号
        province = provinces[indices[0]] if indices[0] < len(provinces) else "?"
        city = alphabets[indices[1]] if indices[1] < len(alphabets) else "?"
        chars = [ads[i] if i < len(ads) else "?" for i in indices[2:]]

        plate_text = province + city + "".join(chars)
        return plate_text, indices

    except Exception:
        return None, None


def extract_four_corners(filename):
    """
    从文件名解析四个角点坐标（用于透视变换）。
    CCPD 顺序: 右下, 左下, 左上, 右上
    OpenCV 需要: 左上, 右上, 右下, 左下
    """
    try:
        parts = filename.split("-", 3)
        # parts[2] = '154&383_386&473'
        # parts[3] = '386&473_177&454_154&383_363&402-...'
        coord_part = parts[3].split("-")[0]
        # coord_part = '386&473_177&454_154&383_363&402'
        coords_str = coord_part.split("_")
        corners = []
        for cs in coords_str:
            x, y = cs.split("&")
            corners.append([int(x), int(y)])

        # corners 顺序: [右下, 左下, 左上, 右上]
        # 转为 OpenCV 顺序: [左上, 右上, 右下, 左下]
        br, bl, tl, tr = corners
        return np.array([tl, tr, br, bl], dtype=np.float32)

    except Exception:
        return None


def perspective_correct(img, corners, plate_width=220, plate_height=70):
    """
    透视变换：将倾斜车牌矫正为正面视角。
    """
    dst = np.array([
        [0, 0],
        [plate_width, 0],
        [plate_width, plate_height],
        [0, plate_height]
    ], dtype=np.float32)

    M = cv2.getPerspectiveTransform(corners, dst)
    corrected = cv2.warpPerspective(img, M, (plate_width, plate_height))
    return corrected


def process_split(img_dir, out_dir, split_name):
    """
    处理一个数据子集（train/val/test），提取车牌图片和标签。
    """
    os.makedirs(out_dir, exist_ok=True)

    annotations = []
    total = 0
    success = 0

    for filename in sorted(os.listdir(img_dir)):
        if not filename.lower().endswith('.jpg'):
            continue

        total += 1
        img_path = os.path.join(img_dir, filename)

        # 解析车牌号
        plate_text, indices = parse_plate_text(filename)
        if plate_text is None:
            continue

        # 解析四角点
        corners = extract_four_corners(filename)
        if corners is None:
            continue

        # 读取图片
        img = imread_zh(img_path)
        if img is None:
            continue

        # 透视矫正
        try:
            corrected = perspective_correct(img, corners)
        except Exception:
            continue

        # 保存矫正后的车牌图片（解决 cv2.imwrite 中文路径问题）
        out_name = f"{split_name}_{success:05d}_{plate_text}.jpg"
        out_path = os.path.join(out_dir, out_name)
        _, buf = cv2.imencode('.jpg', corrected)
        with open(out_path, 'wb') as f:
            f.write(buf.tobytes())

        # 记录标注
        annotations.append({
            "image": out_name,
            "label": plate_text,
            "indices": indices
        })

        success += 1
        if success % 500 == 0:
            print(f"   >> 已处理 {success} 张...")

    print(f"   == {split_name}: {success}/{total} 成功")

    # 保存标注文件
    ann_path = os.path.join(out_dir, f"{split_name}_labels.json")
    with open(ann_path, "w", encoding="utf-8") as f:
        json.dump(annotations, f, ensure_ascii=False, indent=2)

    return annotations


if __name__ == "__main__":
    # 目录路径（相对于脚本所在目录）
    SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
    BASE_DIR = SCRIPT_DIR  # ccpd_green/
    OUT_DIR  = os.path.join(os.path.dirname(SCRIPT_DIR), "plate_recognition")  # CCPD2020/plate_recognition/

    print("=" * 50)
    print("车牌字符识别 — 数据提取与矫正")
    print("=" * 50)
    print(f"字符集大小: {len(CHARS)} 类")
    print(f"输出目录: {OUT_DIR}")
    print()

    splits = {
        "train": os.path.join(BASE_DIR, "images", "train"),
        "val":   os.path.join(BASE_DIR, "images", "val"),
        "test":  os.path.join(BASE_DIR, "images", "test"),
    }

    all_anns = {}
    for name, src in splits.items():
        if not os.path.exists(src):
            print(f"[跳过] {name}: 目录不存在")
            continue

        print(f"\n>>> 处理 {name} 集...")
        out = os.path.join(OUT_DIR, name)
        anns = process_split(src, out, name)
        all_anns[name] = anns

    # 保存总标注
    total_count = sum(len(v) for v in all_anns.values())
    print(f"\n[DONE] 共提取 {total_count} 张矫正车牌图片")
    print(f"输出目录: {OUT_DIR}")

    # 保存字符映射表（供后续模型使用）
    mapping_path = os.path.join(OUT_DIR, "char_mapping.json")
    with open(mapping_path, "w", encoding="utf-8") as f:
        json.dump({"chars": CHARS, "num_classes": NUM_CLASSES}, f, ensure_ascii=False)
    print(f"字符映射: {mapping_path}")
