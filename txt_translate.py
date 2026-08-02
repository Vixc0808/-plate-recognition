# -*- coding: utf-8 -*-
"""
CCPD2020 车牌数据集 -> YOLO 标注格式转换脚本
------------------------------------------------
功能：解析 CCPD 文件名中的边界框坐标，转为 YOLO 归一化格式标注文件
输出：train_labels / val_labels / test_labels 三个目录，每个 .jpg 对应一个 .txt

CCPD 文件名示例：
  025-95_113-154&383_386&473-386&473_177&454_154&383_363&402-0_0_22_27_27_33_16-37-15.jpg

文件名各字段（以 - 分隔）：
  (1) 025          — 车牌区域占画面的比例
  (2) 95_113       — 水平和垂直角度
  (3) 154&383_386&473 — 左上(154,383) & 右下(386,473)
  (4) 386&473_...  — 四个角点坐标（右下、左下、左上、右上）
  (5) 0_0_22_...   — 字符编码（省份_地市_5位字母/数字）
  (6) 37           — 亮度
  (7) 15.jpg       — 模糊度

YOLO 标注格式（归一化）：
  <class> <center_x> <center_y> <width> <height>
  值域均为 [0, 1]，相对于图片宽高

重要说明：
  - 使用 imdecode 代替 imread，解决 Windows 下 OpenCV 不支持中文路径的问题
  - 不会自动删除图片，读取失败只跳过并警告
"""

import cv2
import numpy as np
import os
import sys


def imread_zh(path):
    """
    OpenCV 中文路径兼容的图片读取函数。
    cv2.imread() 在 Windows 上不支持含中文的路径，改用 imdecode。

    参数：
        path : 图片文件路径（可包含中文）
    返回：
        img  : numpy 数组 (H, W, 3)，读取失败返回 None
    """
    try:
        with open(path, "rb") as f:
            data = np.frombuffer(f.read(), dtype=np.uint8)
        img = cv2.imdecode(data, cv2.IMREAD_COLOR)
        return img
    except Exception:
        return None


def txt_translate(img_dir, label_dir):
    """
    遍历 img_dir 中所有图片，从文件名解析边界框，生成 YOLO 格式标注文件。

    参数：
        img_dir   : 图片所在目录
        label_dir : 标注文件输出目录
    """
    # 确保输出目录存在
    os.makedirs(label_dir, exist_ok=True)

    print(f"[图片目录] {img_dir}")
    print(f"[标注目录] {label_dir}")
    print("-" * 50)

    total = 0      # 总图片数
    success = 0    # 成功转换
    skipped = 0    # 读取失败跳过

    for filename in os.listdir(img_dir):
        # 只处理 jpg 图片，跳过其他文件
        if not filename.lower().endswith('.jpg'):
            continue

        total += 1
        img_path = os.path.join(img_dir, filename)

        # ========== 第一步：解析文件名 ==========
        try:
            # 以 '-' 分割 3 次，得到 4 部分
            # 示例: ['025', '95_113', '154&383_386&473', '386&473_..._37-15.jpg']
            parts = filename.split("-", 3)
            if len(parts) < 4:
                print(f"[警告] 跳过(格式不符): {filename}")
                continue

            # parts[2] = '154&383_386&473'
            # 以下划线分割，得到左上和右下坐标
            lt_str, rb_str = parts[2].split("_", 1)

            # 左上坐标: '154&383' -> lx=154, ly=383
            lx, ly = lt_str.split("&", 1)
            # 右下坐标: '386&473' -> rx=386, ry=473
            rx, ry = rb_str.split("&", 1)

            lx, ly = int(lx), int(ly)
            rx, ry = int(rx), int(ry)

        except (ValueError, IndexError) as e:
            print(f"[错误] 解析失败: {filename} -- {e}")
            continue

        # ========== 第二步：读取图片获取宽高 ==========
        # 使用 imread_zh 避免中文路径问题
        img = imread_zh(img_path)
        if img is None:
            # 只跳过，不删除！
            print(f"[跳过] 无法读取图片（不删除）: {filename}")
            skipped += 1
            continue

        img_h, img_w = img.shape[:2]

        # ========== 第三步：计算 YOLO 格式标注 ==========
        # 边界框宽高
        box_w = float(rx - lx)
        box_h = float(ry - ly)

        # 边界框中心点
        cx = float(lx) + box_w / 2.0
        cy = float(ly) + box_h / 2.0

        # 归一化（除以图片宽高）
        cx_norm = cx / img_w
        cy_norm = cy / img_h
        w_norm  = box_w / img_w
        h_norm  = box_h / img_h

        # ========== 第四步：写入 YOLO 标注文件 ==========
        # class=0（绿牌），ccpd_green 数据集中全为绿色新能源车牌
        txt_filename = os.path.splitext(filename)[0] + ".txt"
        txt_path = os.path.join(label_dir, txt_filename)

        with open(txt_path, "w") as f:
            f.write(f"0 {cx_norm:.6f} {cy_norm:.6f} {w_norm:.6f} {h_norm:.6f}")

        success += 1

        # 每 500 张打印一次进度
        if success % 500 == 0:
            print(f"   >> 已处理 {success} 张...")

    # ========== 统计输出 ==========
    print("-" * 50)
    print(f"== 完成统计:")
    print(f"   总图片数: {total}")
    print(f"   成功转换: {success}")
    if skipped > 0:
        print(f"   跳过(无法读取): {skipped}")
    print()


# ==================== 主程序入口 ====================
if __name__ == "__main__":
    # ============================================================
    # 路径配置（相对于脚本所在目录）
    # ============================================================
    SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
    BASE_DIR = os.path.join(SCRIPT_DIR, "ccpd_green")

    # 数据集三个子集（图片目录）
    data_dirs = {
        "train": os.path.join(BASE_DIR, "images", "train"),
        "val":   os.path.join(BASE_DIR, "images", "val"),
        "test":  os.path.join(BASE_DIR, "images", "test"),
    }

    # 标注输出目录（YOLOv8 约定: labels/ 与 images/ 同级）
    label_dirs = {
        "train": os.path.join(BASE_DIR, "labels", "train"),
        "val":   os.path.join(BASE_DIR, "labels", "val"),
        "test":  os.path.join(BASE_DIR, "labels", "test"),
    }

    # 检查路径是否存在
    if not os.path.exists(BASE_DIR):
        print(f"[ERROR] 数据集根目录不存在！")
        print(f"   期望路径: {BASE_DIR}")
        print(f"   请修改脚本中的 BASE_DIR 变量为你的实际路径。")
        sys.exit(1)

    # 逐个处理 train / val / test
    for subset in ["train", "val", "test"]:
        src = data_dirs[subset]
        dst = label_dirs[subset]

        if not os.path.exists(src):
            print(f"[跳过] {subset} 目录不存在 ({src})")
            continue

        print(f"\n{'='*50}")
        print(f">>> 正在处理: {subset} 集")
        print(f"{'='*50}")
        txt_translate(src, dst)

    print("\n[DONE] 全部完成！YOLO 标注文件已生成。")
    for subset in ["train", "val", "test"]:
        print(f"   {subset}: {label_dirs[subset]}")
