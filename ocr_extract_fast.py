# -*- coding: utf-8 -*-
"""
OCR 车牌提取 — 快速版
======================
- 预扫描已有文件 → 内存集合查找（省掉 12 万次 os.path.exists）
- 多线程并行处理（8 workers）
- 预计速度: 50-100 张/秒 → 20-40 分钟完成

用法: python ocr_extract_fast.py
"""

import os
import sys
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import json
import cv2
import numpy as np
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from threading import Lock
import time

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

# 线程安全
lock = Lock()
annotations = []
prov_count = Counter()
stats = {"done": 0, "skip": 0, "fail": 0}
existing_set = set()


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

        coord_str = segments[0]
        coords = []
        for cs in coord_str.split("_"):
            x, y = cs.split("&")
            coords.append([int(x), int(y)])

        if len(coords) != 4:
            return None, None

        # CCPD: [br, bl, tl, tr] → OpenCV: [TL, TR, BR, BL]
        br, bl, tl, tr = coords
        corners = np.array([tl, tr, br, bl], dtype=np.float32)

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
    dst = np.array([
        [0, 0], [PLATE_W - 1, 0],
        [PLATE_W - 1, PLATE_H - 1], [0, PLATE_H - 1]
    ], dtype=np.float32)
    M = cv2.getPerspectiveTransform(corners, dst)
    return cv2.warpPerspective(img, M, (PLATE_W, PLATE_H))


def process_one(task):
    """处理单张图片（线程安全）"""
    img_path, out_name, plate_text, source_name, out_dir = task

    # 内存查找 — 微秒级
    if out_name in existing_set:
        with lock:
            annotations.append({
                "image": out_name, "label": plate_text, "source": source_name
            })
            prov_count[plate_text[0]] += 1
            stats["skip"] += 1
        return "skip"

    img = imread_zh(img_path)
    if img is None:
        with lock:
            stats["fail"] += 1
        return "fail"

    corners, _ = parse_ccpd(os.path.basename(img_path))
    if corners is None:
        with lock:
            stats["fail"] += 1
        return "fail"

    try:
        corrected = perspective_correct(img, corners)
    except Exception:
        with lock:
            stats["fail"] += 1
        return "fail"

    out_path = os.path.join(out_dir, out_name)
    _, buf = cv2.imencode('.jpg', corrected)
    with open(out_path, 'wb') as f:
        f.write(buf.tobytes())

    with lock:
        annotations.append({
            "image": out_name, "label": plate_text, "source": source_name
        })
        prov_count[plate_text[0]] += 1
        stats["done"] += 1

    return "done"


def process_image_dir(img_dir, out_dir, source_name, workers=8):
    """多线程处理一个图片目录"""
    if not os.path.isdir(img_dir):
        return

    t0 = time.time()
    files = [f for f in os.listdir(img_dir) if f.lower().endswith('.jpg')]
    total = len(files)

    # 预解析所有文件名，构建任务列表
    tasks = []
    for idx, fname in enumerate(files):
        corners, plate_text = parse_ccpd(fname)
        if corners is None or plate_text is None:
            continue
        img_path = os.path.join(img_dir, fname)
        out_name = f"{source_name}_{idx:06d}_{plate_text}.jpg"
        tasks.append((img_path, out_name, plate_text, source_name, out_dir))

    valid = len(tasks)
    print(f"  [{source_name}] {total} 文件 → {valid} 有效车牌 ({total - valid} 解析失败)")

    # 多线程执行
    completed = 0
    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures = {executor.submit(process_one, t): t for t in tasks}
        for _ in as_completed(futures):
            completed += 1
            if completed % 10000 == 0 or completed == valid:
                elapsed = time.time() - t0
                rate = completed / elapsed if elapsed > 0 else 0
                print(f"  [{source_name}] {completed}/{valid} "
                      f"({rate:.0f} 张/秒) "
                      f"新增={stats['done']} 跳过={stats['skip']} 失败={stats['fail']}")

    elapsed = time.time() - t0
    print(f"  [{source_name}] 完成! {elapsed:.1f}秒 ({valid/elapsed:.0f} 张/秒)")
    print(f"  新增={stats['done']} 跳过={stats['skip']} 失败={stats['fail']}")


def merge_clpd(clpd_dir, out_dir):
    """合并 CLPD 矫正车牌"""
    if not os.path.isdir(clpd_dir):
        print("  [CLPD] 目录不存在")
        return 0

    files = [f for f in os.listdir(clpd_dir) if f.endswith('.jpg')]
    for fname in files:
        src = os.path.join(clpd_dir, fname)
        dst = os.path.join(out_dir, fname)
        if not os.path.exists(dst):
            import shutil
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

    global existing_set
    existing_set = set(os.listdir(out_dir)) if os.path.isdir(out_dir) else set()
    print(f"已存在文件: {len(existing_set)}")
    print(f"字符集大小: {len(CHARS)} 类 (+ CTC blank = {len(CHARS)+1})")
    print("=" * 60)

    # --- CCPD2019 + CCPD2020 (从 YOLO 统一目录) ---
    for split in ["train", "val"]:
        img_dir = os.path.join(yolo_dir, "images", split)
        process_image_dir(img_dir, out_dir, f"ccpd_{split}", workers=8)

    # --- CLPD ---
    merge_clpd(clpd_dir, out_dir)

    # --- 统计 ---
    total_count = len(annotations)
    print(f"\n{'=' * 60}")
    print(f"OCR 数据提取完成")
    print(f"{'=' * 60}")
    print(f"总计: {total_count} 条标注")
    print(f"省份: {len(prov_count)} 个")
    print(f"新增: {stats['done']}  跳过(已有): {stats['skip']}  失败: {stats['fail']}\n")

    print("省份分布:")
    top = prov_count.most_common(1)[0][1] if prov_count else 1
    for p, c in prov_count.most_common(40):
        bar = "█" * max(1, c * 40 // top)
        pct = c * 100 / total_count
        print(f"  {p}: {c:6d} ({pct:5.1f}%) {bar}")

    # --- 保存 ---
    ann_path = os.path.join(out_dir, "train_labels.json")
    with open(ann_path, "w", encoding="utf-8") as f:
        json.dump(annotations, f, ensure_ascii=False, indent=2)
    print(f"\n标注: {ann_path}")

    mapping = os.path.join(out_dir, "char_mapping.json")
    with open(mapping, "w", encoding="utf-8") as f:
        json.dump({"chars": CHARS, "num_classes": len(CHARS) + 1},
                  f, ensure_ascii=False)
    print(f"映射: {mapping}")
    print(f"\n下一步: python ocr_train_v2.py --data_dir D:/ocr_combined --epochs 30")


if __name__ == "__main__":
    main()
