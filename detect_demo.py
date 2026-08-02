# -*- coding: utf-8 -*-
"""
YOLOv8 车牌检测 — 单图推理 Demo
================================
拖一张图片进来，输出带检测框的结果。

用法：
  python detect_demo.py                          # 交互输入图片路径
  python detect_demo.py  test.jpg                # 命令行指定图片
  python detect_demo.py  test.jpg  --show        # 检测完直接显示
"""

from ultralytics import YOLO
import cv2
import sys
import os
import numpy as np

# 模型路径
MODEL_PATH = r"D:\OneDrive\桌面\CCPD2020\CCPD2020\ccpd_green\runs\detect\train\weights\best.pt"


def imread_zh(path):
    """兼容中文路径"""
    with open(path, "rb") as f:
        data = np.frombuffer(f.read(), dtype=np.uint8)
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


def detect_and_show(model, img_path, show=True):
    """检测单张图片并显示结果"""
    print(f"检测: {img_path}")

    # 读取图片
    img = imread_zh(img_path)
    if img is None:
        print(">> 无法读取图片！")
        return None

    print(f"   尺寸: {img.shape[1]}x{img.shape[0]}")

    # 推理
    results = model(img, verbose=False)
    result = results[0]

    # 统计
    if result.boxes is not None:
        n = len(result.boxes)
        print(f"   检测到: {n} 个车牌")
        for i, box in enumerate(result.boxes):
            conf = float(box.conf[0])
            xyxy = box.xyxy[0].tolist()
            print(f"     [{i+1}] 置信度: {conf:.2%}, 位置: ({xyxy[0]:.0f}, {xyxy[1]:.0f})")
    else:
        print("   未检测到车牌")

    # 带标注的结果图
    annotated = result.plot()

    # 保存
    out_dir = "detect_results"
    os.makedirs(out_dir, exist_ok=True)
    out_name = os.path.join(out_dir, os.path.basename(img_path))
    cv2.imencode('.jpg', annotated)[1].tofile(out_name)
    print(f"   保存: {out_name}")

    # 显示
    if show:
        cv2.imshow("YOLOv8 Plate Detection", annotated)
        print("   按任意键关闭窗口...")
        cv2.waitKey(0)
        cv2.destroyAllWindows()

    return annotated


if __name__ == "__main__":
    # 加载模型
    if not os.path.exists(MODEL_PATH):
        print(f"[ERROR] 模型不存在: {MODEL_PATH}")
        print("请先运行 train.py 完成训练。")
        sys.exit(1)

    print(f"加载模型: {MODEL_PATH}")
    model = YOLO(MODEL_PATH, task='detect')
    print("模型就绪。\n")

    # 获取图片路径
    if len(sys.argv) >= 2:
        img_path = sys.argv[1]
    else:
        img_path = input("输入图片路径: ").strip().strip('"')

    if not os.path.exists(img_path):
        print(f"[ERROR] 图片不存在: {img_path}")
        sys.exit(1)

    show = "--show" in sys.argv
    detect_and_show(model, img_path, show=show)
