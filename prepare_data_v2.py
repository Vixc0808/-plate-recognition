# -*- coding: utf-8 -*-
"""
统一数据准备脚本 v2
===================
一站式完成:
  1. YOLO 检测标签生成 (CCPD2019蓝牌 + CCPD2020绿牌)
  2. OCR 矫正车牌提取 (CCPD2019 + CCPD2020 + CLPD)
  3. train/val 自动拆分 (80/20)
  4. 省份分布统计

用法:
  python prepare_data_v2.py --yolo_out D:/yolo_combined --ocr_out D:/ocr_combined --train_split 0.8
"""

import os
import sys
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import json
import argparse
import random
import shutil
import cv2
import numpy as np
from collections import Counter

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
CHAR2IDX = {c: i + 1 for i, c in enumerate(CHARS)}

PLATE_W, PLATE_H = 220, 70
IMG_W, IMG_H = 720, 1160  # CCPD 标准尺寸
random.seed(42)


def imread_zh(path):
    """OpenCV 中文路径兼容读取"""
    try:
        with open(path, "rb") as f:
            data = np.frombuffer(f.read(), dtype=np.uint8)
        return cv2.imdecode(data, cv2.IMREAD_COLOR)
    except Exception:
        return None


def parse_ccpd_filename(filename):
    """
    从 CCPD 文件名解析: (yolo_bbox, corners, plate_text)

    文件名格式:
      0036-91_265-311&485_406&524-406&524_313&520_311&485_402&489-0_0_3_24_28_24_31_33-117-16.jpg

    返回:
      yolo_bbox: (cx, cy, w, h) 归一化
      corners: np.array [TL, TR, BR, BL] 或 None
      plate_text: "皖AY12345" 或 None
    """
    stem = filename.replace(".jpg", "").replace(".JPG", "")
    # CCPD 文件名包含不确定数量的 "-"，用 split("-", 3) 限分割3次
    # 这样 parts[3] 包含: 角点-字符编码-亮度-模糊度
    parts = stem.split("-", 3)

    if len(parts) < 4:
        return None, None, None

    try:
        # --- 边界框 (parts[2]: "311&485_406&524") ---
        bbox_str = parts[2]
        tl_br = bbox_str.split("_")
        x1, y1 = map(int, tl_br[0].split("&"))
        x2, y2 = map(int, tl_br[1].split("&"))

        if x1 > x2:
            x1, x2 = x2, x1
        if y1 > y2:
            y1, y2 = y2, y1

        cx = (x1 + x2) / 2.0 / IMG_W
        cy = (y1 + y2) / 2.0 / IMG_H
        w = (x2 - x1) / IMG_W
        h = (y2 - y1) / IMG_H
        yolo_bbox = (cx, cy, w, h)

        # --- parts[3] = "角点-字符编码-亮度-模糊度" ---
        segments = parts[3].split("-")
        # segments[0] = 四角点, segments[1] = 字符编码, segments[2] = 亮度, segments[3] = 模糊度

        if len(segments) < 2:
            return yolo_bbox, None, None

        # 四角点: "406&524_313&520_311&485_402&489"
        coord_str = segments[0]
        coords = []
        for cs in coord_str.split("_"):
            x, y = cs.split("&")
            coords.append([int(x), int(y)])

        if len(coords) != 4:
            return yolo_bbox, None, None

        # CCPD 角点顺序: [br, bl, tl, tr] → OpenCV: [TL, TR, BR, BL]
        br, bl, tl, tr = coords
        corners = np.array([tl, tr, br, bl], dtype=np.float32)

        # 车牌号: "0_0_3_24_28_24_31_33"
        char_part = segments[1]
        indices = [int(x) for x in char_part.split("_")]

        if len(indices) < 6 or len(indices) > 8:
            return yolo_bbox, corners, None

        province = provinces[indices[0]] if indices[0] < len(provinces) else "?"
        city = alphabets[indices[1]] if indices[1] < len(alphabets) else "?"
        rest_chars = [ads[i] if i < len(ads) else "?" for i in indices[2:]]
        plate_text = province + city + "".join(rest_chars)

        return yolo_bbox, corners, plate_text

    except Exception:
        return None, None, None


def perspective_correct(img, corners):
    """透视变换矫正车牌"""
    dst = np.array([
        [0, 0],
        [PLATE_W - 1, 0],
        [PLATE_W - 1, PLATE_H - 1],
        [0, PLATE_H - 1]
    ], dtype=np.float32)

    M = cv2.getPerspectiveTransform(corners, dst)
    return cv2.warpPerspective(img, M, (PLATE_W, PLATE_H))


def process_ccpd_subset(subset_path, subset_name, yolo_data_dir, ocr_dir,
                         ocr_annotations, train_ratio=0.8, skip_ocr=False):
    """
    处理一个 CCPD 子集目录。

    生成 YOLO 标签文件 + 复制图片到 train/val 子目录；
    可选提取矫正车牌用于 OCR 训练。

    返回: (yolo_success, ocr_success, province_counter)
    """
    if not os.path.isdir(subset_path):
        print(f"  [跳过] 目录不存在: {subset_path}")
        return 0, 0, Counter()

    all_files = [f for f in os.listdir(subset_path)
                 if f.lower().endswith('.jpg')]
    random.shuffle(all_files)

    n_train = int(len(all_files) * train_ratio)
    train_files = set(all_files[:n_train])
    val_files = set(all_files[n_train:])

    yolo_ok = 0
    ocr_ok = 0
    prov_count = Counter()

    yolo_img_train = os.path.join(yolo_data_dir, "images", "train")
    yolo_img_val = os.path.join(yolo_data_dir, "images", "val")
    yolo_lbl_train = os.path.join(yolo_data_dir, "labels", "train")
    yolo_lbl_val = os.path.join(yolo_data_dir, "labels", "val")

    for d in [yolo_img_train, yolo_img_val, yolo_lbl_train, yolo_lbl_val]:
        os.makedirs(d, exist_ok=True)

    total = len(all_files)

    for idx, fname in enumerate(all_files):
        img_path = os.path.join(subset_path, fname)
        stem = fname.replace('.jpg', '').replace('.JPG', '')
        is_train = fname in train_files

        # 解析
        yolo_bbox, corners, plate_text = parse_ccpd_filename(fname)

        if yolo_bbox is not None:
            # --- YOLO 标签 ---
            split = "train" if is_train else "val"
            label_file = os.path.join(
                yolo_data_dir, "labels", split, f"{stem}.txt"
            )
            cx, cy, w, h = yolo_bbox
            # 有效性检查
            valid = (0.0 <= cx <= 1.0 and 0.0 <= cy <= 1.0 and
                     0.0 < w <= 1.0 and 0.0 < h <= 1.0)
            if valid:
                with open(label_file, "w", encoding="utf-8") as f:
                    f.write(f"0 {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}\n")
                yolo_ok += 1

        # --- 复制图片到 YOLO 数据目录 ---
        dst_img = os.path.join(
            yolo_data_dir, "images",
            "train" if is_train else "val", fname
        )
        if not os.path.exists(dst_img):
            try:
                shutil.copy2(img_path, dst_img)
            except Exception:
                pass

        # --- OCR 矫正车牌 ---
        if (not skip_ocr) and corners is not None and plate_text is not None:
            try:
                img = imread_zh(img_path)
                if img is not None:
                    corrected = perspective_correct(img, corners)

                    out_name = f"{subset_name}_{idx:06d}_{plate_text}.jpg"
                    out_path = os.path.join(ocr_dir, out_name)

                    _, buf = cv2.imencode('.jpg', corrected)
                    with open(out_path, 'wb') as fout:
                        fout.write(buf.tobytes())

                    ocr_annotations.append({
                        "image": out_name,
                        "label": plate_text,
                        "subset": subset_name,
                        "source": ("CCPD2020" if "green" in subset_name
                                   else "CCPD2019"),
                    })
                    prov_count[plate_text[0]] += 1
                    ocr_ok += 1
            except Exception:
                pass

        if (idx + 1) % 5000 == 0:
            print(f"    已处理 {idx+1}/{total} ({subset_name})")

    print(f"  [{subset_name}] YOLO标签: {yolo_ok} | OCR车牌: {ocr_ok}")
    return yolo_ok, ocr_ok, prov_count


def merge_clpd(clpd_dir, ocr_dir, ocr_annotations, prov_count):
    """合并 CLPD 数据到 OCR 训练目录"""
    if not os.path.isdir(clpd_dir):
        print(f"  [CLPD] 目录不存在: {clpd_dir}")
        return 0

    clpd_files = [f for f in os.listdir(clpd_dir)
                  if f.lower().endswith('.jpg') and f.startswith('clpd_')]

    for fname in clpd_files:
        src = os.path.join(clpd_dir, fname)
        dst = os.path.join(ocr_dir, fname)
        if not os.path.exists(dst):
            shutil.copy2(src, dst)

    # 读取 clpd_labels.json
    labels_path = os.path.join(clpd_dir, "clpd_labels.json")
    clpd_count = 0
    if os.path.exists(labels_path):
        with open(labels_path, "r", encoding="utf-8") as f:
            clpd_anns = json.load(f)
        for ann in clpd_anns:
            ann["source"] = "CLPD"
            ocr_annotations.append(ann)
            prov_count[ann["label"][0]] += 1
            clpd_count += 1

    print(f"  [CLPD] 合并 {len(clpd_files)} 图片 + {clpd_count} 标注")
    return len(clpd_files)


def main():
    parser = argparse.ArgumentParser(description="统一数据准备")
    parser.add_argument("--yolo_out", default="D:/yolo_combined",
                        help="YOLO 检测数据输出目录")
    parser.add_argument("--ocr_out", default="D:/ocr_combined",
                        help="OCR 识别数据输出目录")
    parser.add_argument("--train_split", type=float, default=0.8)
    parser.add_argument("--skip_ocr", action="store_true")
    parser.add_argument("--skip_yolo", action="store_true")
    parser.add_argument("--ccpd2019_dir",
                        default="D:/CCPD-Dataset/CCPD2019/CCPD2019")
    parser.add_argument("--ccpd2020_dir",
                        default="D:/CCPD-Dataset/CCPD2020/CCPD2020/ccpd_green")
    parser.add_argument("--clpd_dir", default="D:/CLPD_plates")
    args = parser.parse_args()

    print("=" * 60)
    print("统一数据准备 — YOLO + OCR")
    print("=" * 60)

    os.makedirs(args.ocr_out, exist_ok=True)

    ocr_annotations = []
    prov_count = Counter()
    total_yolo = 0
    total_ocr = 0

    # ============================================================
    # 1. CCPD2019 蓝牌
    # ============================================================
    ccpd2019_subsets = [
        "ccpd_base", "ccpd_blur", "ccpd_challenge",
        "ccpd_db", "ccpd_fn", "ccpd_rotate", "ccpd_weather"
    ]

    print("\n>>> [1/3] CCPD2019 蓝牌")
    for subset in ccpd2019_subsets:
        subset_path = os.path.join(args.ccpd2019_dir, subset)
        if not os.path.isdir(subset_path):
            continue

        n_files = len([f for f in os.listdir(subset_path)
                       if f.lower().endswith('.jpg')])
        print(f"\n  --- {subset} ({n_files} 张) ---")

        if not args.skip_yolo:
            yl, oc, pc = process_ccpd_subset(
                subset_path, subset, args.yolo_out,
                args.ocr_out, ocr_annotations,
                args.train_split, args.skip_ocr
            )
            total_yolo += yl
            total_ocr += oc
            prov_count.update(pc)

    # ============================================================
    # 2. CCPD2020 绿牌
    # ============================================================
    print("\n>>> [2/3] CCPD2020 绿牌")
    for subset in ["train", "val", "test"]:
        subset_path = os.path.join(args.ccpd2020_dir, subset)
        if not os.path.isdir(subset_path):
            continue

        n_files = len([f for f in os.listdir(subset_path)
                       if f.lower().endswith('.jpg')])
        print(f"\n  --- ccpd_green/{subset} ({n_files} 张) ---")

        if not args.skip_yolo:
            yl, oc, pc = process_ccpd_subset(
                subset_path, f"ccpd_green_{subset}", args.yolo_out,
                args.ocr_out, ocr_annotations,
                args.train_split, args.skip_ocr
            )
            total_yolo += yl
            total_ocr += oc
            prov_count.update(pc)

    # ============================================================
    # 3. CLPD
    # ============================================================
    print("\n>>> [3/3] CLPD 多省份合并")
    if not args.skip_ocr:
        merge_clpd(args.clpd_dir, args.ocr_out, ocr_annotations, prov_count)

    # ============================================================
    # 统计
    # ============================================================
    print("\n" + "=" * 60)
    print("处理完成")
    print("=" * 60)

    if not args.skip_yolo:
        train_imgs = len([f for f in os.listdir(
            os.path.join(args.yolo_out, "images", "train"))
            if f.lower().endswith('.jpg')])
        val_imgs = len([f for f in os.listdir(
            os.path.join(args.yolo_out, "images", "val"))
            if f.lower().endswith('.jpg')])
        train_lbls = len([f for f in os.listdir(
            os.path.join(args.yolo_out, "labels", "train"))
            if f.endswith('.txt')])
        val_lbls = len([f for f in os.listdir(
            os.path.join(args.yolo_out, "labels", "val"))
            if f.endswith('.txt')])
        print(f"\n[YOLO 检测数据] {args.yolo_out}")
        print(f"  train: {train_imgs} 图片, {train_lbls} 标签")
        print(f"  val:   {val_imgs} 图片, {val_lbls} 标签")

    if not args.skip_ocr:
        print(f"\n[OCR 识别数据] {args.ocr_out}")
        print(f"  总计: {len(ocr_annotations)} 条标注")
        print(f"  省份: {len(prov_count)} 个")
        print(f"\n  省份分布:")
        top = prov_count.most_common(1)[0][1] if prov_count else 1
        for p, c in prov_count.most_common(40):
            bar = "█" * max(1, c * 40 // top)
            print(f"    {p}: {c:5d}  {bar}")

        ann_path = os.path.join(args.ocr_out, "train_labels.json")
        with open(ann_path, "w", encoding="utf-8") as f:
            json.dump(ocr_annotations, f, ensure_ascii=False, indent=2)
        print(f"\n  标注: {ann_path}")

        mapping_path = os.path.join(args.ocr_out, "char_mapping.json")
        with open(mapping_path, "w", encoding="utf-8") as f:
            json.dump({
                "chars": CHARS,
                "num_classes": len(CHARS) + 1
            }, f, ensure_ascii=False)

    # ============================================================
    # data.yaml
    # ============================================================
    if not args.skip_yolo:
        yaml_path = os.path.join(args.yolo_out, "data.yaml")
        yolo_path_fwd = args.yolo_out.replace("\\", "/")
        with open(yaml_path, "w", encoding="utf-8") as f:
            f.write(f"path: {yolo_path_fwd}\n")
            f.write("train: images/train\n")
            f.write("val: images/val\n")
            f.write("nc: 1\n")
            f.write("names:\n")
            f.write("  0: license_plate\n")
        print(f"\n[YAML] {yaml_path}")

    print(f"\n下一步:")
    print(f"  pip install ultralytics")
    print(f"  yolo detect train data={os.path.join(args.yolo_out, 'data.yaml')} "
          f"model=yolov8n.pt epochs=50 imgsz=640 batch=16 workers=0")
    print(f"  python ocr_train.py  (修改 DATA_DIR 指向 {args.ocr_out})")


if __name__ == "__main__":
    main()
