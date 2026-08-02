# -*- coding: utf-8 -*-
"""
YOLOv8 车牌检测 — 训练脚本
===========================
使用 yolov8n.pt 预训练模型，在 CCPD2020 ccpd_green 数据集上微调。

关键参数：
  - epochs=10    课上体验训练流程即可（课下可设为 100+ 获取更高精度）
  - batch=4       根据内存大小调整（8GB 建议 2-4）
  - imgsz=640     输入图片尺寸
  - device='cpu'  无 GPU 时使用 CPU（有 NVIDIA GPU 改为 device=0）
  - patience=10   早停机制，10 轮无提升则提前终止
"""

from ultralytics import YOLO
import torch

if __name__ == '__main__':
    print("=" * 50)
    print("YOLOv8 车牌检测训练")
    print("=" * 50)

    # ============================================================
    # 1. 加载 yolov8n 预训练模型
    # ============================================================
    # yolov8n.pt 是 YOLOv8 各版本中最轻量的（n=nano）
    # 首次运行会自动从网络下载（约 6MB）
    print("\n[1/3] 加载预训练模型 yolov8n.pt...")
    model = YOLO("yolov8n.pt")

    # ============================================================
    # 2. 启动训练
    # ============================================================
    print("\n[2/3] 开始训练...")
    results = model.train(
        data='data.yaml',       # 数据集配置文件
        epochs=1,               # 训练轮数（1 轮快速验证）
        batch=4,                # 批次大小（根据内存调整，最小 2）
        imgsz=640,              # 输入图片尺寸
        device=0 if torch.cuda.is_available() else 'cpu',  # 自动选择 GPU/CPU
        patience=10,            # 早停：10 轮无提升则停止
        workers=0,              # Windows 下建议设为 0 避免多进程问题
        verbose=True,           # 显示详细日志
    )

    # ============================================================
    # 3. 训练完成提示
    # ============================================================
    print("\n[3/3] 训练完成！")
    print(f"   最佳模型: runs/detect/train/weights/best.pt")
    print(f"   训练结果: runs/detect/train/")
    print(f"    - results.png          损失曲线、精度曲线")
    print(f"    - confusion_matrix.png 混淆矩阵")
    print(f"    - PR_curve.png         精确率-召回率曲线")
