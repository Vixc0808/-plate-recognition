# -*- coding: utf-8 -*-
"""
OCR 训练数据提取 — 省份均衡版
===============================
从已组织的 CCPD YOLO 数据 + CLPD 中提取矫正车牌用于 CRNN 训练。

策略:
  - CCPD2019 蓝牌: 全部提取 (~100k+, 93% 皖, 但覆盖其他省份)
  - CCPD2020 绿牌: 全部提取 (~10k, 8位车牌)
  - CLPD:           全部 1,199 张 (31 省均衡, 30-127/省)

输出: D:/ocr_combined/
  ├── *.jpg                      # 矫正车牌图片
  ├── train_labels.json          # 标注文件
  └── char_mapping.json          # 字符映射

用法:
  python ocr_extract_all.py
"""

import os
import sys
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import json
import cv2
import numpy as np
from collections import Counter
import shutil

# ============================================================
# 字符映射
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
ads = [
    'A','B','C','D','E','F','G','H','J','K',
    'L','M','N','P','Q','R','S','T','U','V',
    'W','X','Y','Z',
    '0','1','2','3','4','5','6','7','8','9','O'
]
CHARS = provinces + alphabets + list("0123456789")
PLATE_W, PLATE_H = 220, 70


def imread_zh(path):
    try:
        with open(path, "rb") as f:
            data = np.frombuffer(f.read(), dtype=np.uint8)
        return cv2.imdecode(data, cv2.IMREAD_COLOR)
    except Exception:
        return None


def parse_ccpd(filename):
    """从 CCPD 文件名解析 (corners, plate_text)"""
    stem = filename.replace(".jpg", "").replace(".JPG", "")
    parts = stem.split("-", 3)

    if len(parts) < 4:
        return None, None

    try:
        segments = parts[3].split("-")
        if len(segments) < 2:
            return None, None

        # 四角点: "406&524_313&520_311&485_402&489"
        coord_str = segments[0]
        coords = []
        for cs in coord_str.split("_"):
            x, y = cs.split("&")
            coords.append([int(x), int(y)])

        if len(coords) != 4:
            return None, None

        # CCPD 顺序: [br, bl, tl, tr] -> OpenCV: [TL, TR, BR, BL]
        br, bl, tl, tr = coords
        corners = np.array([tl, tr, br, bl], dtype=np.float32)

        # 车牌号: "0_0_3_24_28_24_31_33"
        indices = [int(x) for x in segments[1].split("_")]
        if len(indices) < 6 or len(indices) > 8:
            return corners, None

        province = provinces[indices[0]] if indices[0] < len(provinces) else "?"
        city = alphabets[indices[1]] if indices[1] < len(alphabets) else "?"
        rest = [ads[i] if i < len(ads) else "?" for i in indices[2:]]
        plate_text = province + city + "".join(rest)

        return corners, plate_text
    except Exception:
        return None, None


def perspective_correct(img, corners):
    """透视变换矫正车牌到 220x70"""
    dst = np.array([
        [0, 0], [PLATE_W - 1, 0],
        [PLATE_W - 1, PLATE_H - 1], [0, PLATE_H - 1]
    ], dtype=np.float32)
    M = cv2.getPerspectiveTransform(corners, dst)
    return cv2.warpPerspective(img, M, (PLATE_W, PLATE_H))


def process_image_dir(img_dir, annotations, prov_count, out_dir, source_name):
    """处理一个图片目录，提取矫正车牌"""
    if not os.path.isdir(img_dir):
        return 0

    files = [f for f in os.listdir(img_dir) if f.lower().endswith('.jpg')]
    total = len(files)
    success = 0

    for idx, fname in enumerate(sorted(files)):
        img_path = os.path.join(img_dir, fname)

        corners, plate_text = parse_ccpd(fname)
        if corners is None or plate_text is None:
            continue

        img = imread_zh(img_path)
        if img is None:
            continue

        try:
            corrected = perspective_correct(img, corners)
        except Exception:
            continue

        out_name = f"{source_name}_{idx:06d}_{plate_text}.jpg"
        out_path = os.path.join(out_dir, out_name)

        # 断点续传：跳过已存在的文件
        if os.path.exists(out_path):
            annotations.append({
                "image": out_name,
                "label": plate_text,
                "source": source_name,
            })
            prov_count[plate_text[0]] += 1
            success += 1
            continue

        _, buf = cv2.imencode('.jpg', corrected)
        with open(out_path, 'wb') as f:
            f.write(buf.tobytes())

        annotations.append({
            "image": out_name,
            "label": plate_text,
            "source": source_name,
        })
        prov_count[plate_text[0]] += 1
        success += 1

        if (idx + 1) % 5000 == 0:
            print(f"  [{source_name}] {idx+1}/{total} ... ({success} 成功)")

    print(f"  [{source_name}] {success}/{total} 提取成功")
    return success


def merge_clpd(clpd_dir, out_dir, annotations, prov_count):
    """合并 CLPD 矫正车牌到 OCR 目录"""
    if not os.path.isdir(clpd_dir):
        print("  [CLPD] 目录不存在")
        return 0

    files = [f for f in os.listdir(clpd_dir) if f.endswith('.jpg')]
    for fname in files:
        src = os.path.join(clpd_dir, fname)
        dst = os.path.join(out_dir, fname)
        if not os.path.exists(dst):
            shutil.copy2(src, dst)

    labels_path = os.path.join(clpd_dir, "clpd_labels.json")
    count = 0
    if os.path.exists(labels_path):
        with open(labels_path, "r", encoding="utf-8") as f:
            clpd_anns = json.load(f)
        for ann in clpd_anns:
            ann["source"] = "CLPD"
            annotations.append(ann)
            prov_count[ann["label"][0]] += 1
            count += 1

    print(f"  [CLPD] {len(files)} 图片 + {count} 标注合并")
    return len(files)


def main():
    out_dir = "D:/ocr_combined"
    yolo_dir = "D:/yolo_combined"
    clpd_dir = "D:/CLPD_plates"

    os.makedirs(out_dir, exist_ok=True)
    annotations = []
    prov_count = Counter()

    print("=" * 60)
    print("OCR 矫正车牌提取 — 省份均衡版")
    print("=" * 60)

    # --- CCPD2019 + CCPD2020 (从 YOLO 统一目录) ---
    for split in ["train", "val"]:
        img_dir = os.path.join(yolo_dir, "images", split)
        process_image_dir(img_dir, annotations, prov_count,
                          out_dir, f"ccpd_{split}")

    # --- CLPD ---
    merge_clpd(clpd_dir, out_dir, annotations, prov_count)

    # --- 统计 ---
    print(f"\n{'=' * 60}")
    print(f"OCR 数据提取完成")
    print(f"{'=' * 60}")
    print(f"总计: {len(annotations)} 条标注")
    print(f"省份: {len(prov_count)} 个\n")

    print("省份分布:")
    top = prov_count.most_common(1)[0][1] if prov_count else 1
    for p, c in prov_count.most_common(40):
        bar = "█" * max(1, c * 40 // top)
        pct = c * 100 / len(annotations)
        print(f"  {p}: {c:6d} ({pct:5.1f}%) {bar}")

    # --- 保存标注 ---
    ann_path = os.path.join(out_dir, "train_labels.json")
    with open(ann_path, "w", encoding="utf-8") as f:
        json.dump(annotations, f, ensure_ascii=False, indent=2)

    mapping = os.path.join(out_dir, "char_mapping.json")
    with open(mapping, "w", encoding="utf-8") as f:
        json.dump({"chars": CHARS, "num_classes": len(CHARS) + 1},
                  f, ensure_ascii=False)

    print(f"\n输出目录: {out_dir}")
    print(f"标注文件: {ann_path}")
    print(f"字符映射: {mapping}")
    print(f"\n下一步: 修改 ocr_train.py DATA_DIR 指向 {out_dir}")


if __name__ == "__main__":
    main()
